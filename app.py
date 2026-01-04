"""
Flask API with EN → AR Translation Models + Redis Cache
High-quality English to Arabic transliteration only
"""

from dotenv import load_dotenv

load_dotenv()

import os
import re
import time
import warnings
from functools import lru_cache
from typing import List

from flask import Flask, jsonify, request
from flask_caching import Cache

warnings.filterwarnings("ignore")

app = Flask(__name__)

# =============================================================================
# Redis Cache Configuration
# =============================================================================

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_DEFAULT_TIMEOUT = int(os.getenv("CACHE_DEFAULT_TIMEOUT", 3600))

cache_config = {
    "CACHE_TYPE": "RedisCache",
    "CACHE_REDIS_URL": REDIS_URL,
    "CACHE_DEFAULT_TIMEOUT": CACHE_DEFAULT_TIMEOUT,
    "CACHE_KEY_PREFIX": "transliteration:",
}

try:
    cache = Cache(app, config=cache_config)
    print("✅ Redis cache initialized")
except Exception as e:
    print(f"⚠️ Redis failed ({e}) → SimpleCache")
    cache = Cache(
        app,
        config={
            "CACHE_TYPE": "SimpleCache",
            "CACHE_DEFAULT_TIMEOUT": CACHE_DEFAULT_TIMEOUT,
        },
    )

# =============================================================================
# Globals
# =============================================================================

en_ar_model = None
en_ar_tokenizer = None
device = None
USE_TRANSFORMERS = True

MODEL_CHOICE = os.getenv("MODEL_CHOICE", "opus-big")

metrics = {
    "cache_hits": 0,
    "cache_misses": 0,
    "model_requests": 0,
    "total_requests": 0,
    "avg_response_time": 0.0,
}

print("🚀 Starting EN → AR Transliteration API")

# =============================================================================
# Model Loading
# =============================================================================


def load_models():
    global en_ar_model, en_ar_tokenizer, device, USE_TRANSFORMERS

    try:
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🖥 Using device: {device}")

        if MODEL_CHOICE == "opus-big":
            model_name = "Helsinki-NLP/opus-mt-tc-big-en-ar"
            print("📥 Loading OPUS BIG EN→AR...")
        else:
            model_name = "marefa-nlp/marefa-mt-en-ar"
            print("📥 Loading Marefa EN→AR...")

        en_ar_tokenizer = MarianTokenizer.from_pretrained(model_name)
        en_ar_model = MarianMTModel.from_pretrained(model_name).to(device)
        en_ar_model.eval()

        print("✅ EN→AR model loaded")
        return True

    except Exception as e:
        print(f"❌ Model load failed: {e}")
        USE_TRANSFORMERS = False
        return False


# =============================================================================
# Utilities
# =============================================================================


def add_arabic_variants(text: str) -> List[str]:
    variants = {text}

    if text.startswith("ا"):
        variants.update({"أ" + text[1:], "إ" + text[1:]})

    if text.endswith("ي"):
        variants.add(text[:-1] + "ى")

    if text.endswith("ه"):
        variants.add(text[:-1] + "ة")

    return list(variants)


def transliterate_en_to_ar(text: str) -> List[str]:
    if not USE_TRANSFORMERS or not en_ar_model:
        return []

    import torch

    if MODEL_CHOICE == "opus-big":
        text = ">>ara<< " + text

    inputs = en_ar_tokenizer([text], return_tensors="pt", padding=True).to(device)
    variants = set()

    with torch.no_grad():
        outputs = en_ar_model.generate(
            **inputs,
            max_length=50,
            num_beams=5,
            num_return_sequences=3,
            early_stopping=True,
        )

        for output in outputs:
            result = en_ar_tokenizer.decode(output, skip_special_tokens=True).strip()
            if result:
                variants.update(add_arabic_variants(result))

    return list(variants)[:6]


# =============================================================================
# API
# =============================================================================


@app.route("/transliterate", methods=["POST"])
def transliterate():
    start = time.time()
    metrics["total_requests"] += 1

    data = request.get_json()
    text = data.get("text", "").strip()

    if not text or len(text) < 2:
        return jsonify({"variants": []})

    cache_key = f"en-ar-{text.lower()}"
    cached = cache.get(cache_key)

    if cached:
        metrics["cache_hits"] += 1
        return jsonify({"variants": cached, "cached": True})

    metrics["cache_misses"] += 1
    metrics["model_requests"] += 1

    variants = transliterate_en_to_ar(text)

    cache.set(cache_key, variants, timeout=CACHE_DEFAULT_TIMEOUT)

    elapsed = (time.time() - start) * 1000
    metrics["avg_response_time"] = (
        metrics["avg_response_time"] * (metrics["total_requests"] - 1) + elapsed
    ) / metrics["total_requests"]

    return jsonify(
        {
            "variants": variants,
            "cached": False,
            "response_time_ms": round(elapsed, 2),
        }
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "healthy",
            "model": "en-ar",
            "model_type": MODEL_CHOICE,
            "device": str(device),
            "using_transformers": USE_TRANSFORMERS,
            "metrics": metrics,
        }
    )


@app.route("/cache/info", methods=["GET"])
def cache_info():
    """Get Redis cache information"""
    try:
        if cache_config.get("CACHE_TYPE") == "RedisCache":
            redis_client = cache.cache._write_client
            info = redis_client.info()
            return jsonify(
                {
                    "cache_type": "Redis",
                    "redis_version": info.get("redis_version"),
                    "used_memory_human": info.get("used_memory_human"),
                    "connected_clients": info.get("connected_clients"),
                    "total_commands_processed": info.get("total_commands_processed"),
                    "keyspace_hits": info.get("keyspace_hits"),
                    "keyspace_misses": info.get("keyspace_misses"),
                    "keys": redis_client.dbsize(),
                }
            )
        else:
            return jsonify({"cache_type": "SimpleCache", "message": "Not using Redis"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/cache/clear", methods=["POST"])
def clear_cache():
    """Clear Redis cache"""
    try:
        cache.clear()
        metrics["cache_hits"] = 0
        metrics["cache_misses"] = 0
        return jsonify({"status": "cache cleared", "cache_type": "redis"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    success = load_models()

    if success:
        print("✅ EN → AR system ready")
    else:
        print("❌ Model unavailable")

    app.run(host="0.0.0.0", port=5000, threaded=True)
