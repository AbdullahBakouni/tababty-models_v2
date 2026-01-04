import os

from waitress import serve

from app import app

if __name__ == "__main__":
    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 5000))
    threads = int(os.getenv("WAITRESS_THREADS", 8))

    print("🚀 Starting Flask AI with Waitress (Windows-compatible)")
    print(f"   Host: {host}")
    print(f"   Port: {port}")
    print(f"   Threads: {threads}")
    print("")

    # Load models first
    print("📥 Loading AI models...")
    with app.app_context():
        from app import load_models

        success = load_models()

        if success:
            print("✅ Models loaded successfully!")
        else:
            print("⚠️  Models failed to load")

    print(f"\n✅ Server starting on http://{host}:{port}")
    print("📝 Endpoints:")
    print("   POST /transliterate")
    print("   POST /transliterate/batch")
    print("   GET  /health")
    print("   GET  /stats")

    # Start server
    serve(
        app,
        host=host,
        port=port,
        threads=threads,
        channel_timeout=30,
        cleanup_interval=10,
        connection_limit=3000,
        asyncore_use_poll=True,
    )
