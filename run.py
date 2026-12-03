import argparse

from sentinelx.server import serve

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SentinelX phishing detection platform")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    serve(a.host, a.port)
