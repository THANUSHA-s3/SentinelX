"""High-level analysis API used by the server and tests."""
import json
import os

from . import db
from .features import extract, vectorize
from .model import LogisticModel
from .text import analyse_cues, extract_urls
from .train import METRICS_PATH, MODEL_PATH

_model = None


def get_model() -> LogisticModel:
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            from .train import main as train_main
            import sys
            sys.argv = ["train"]
            train_main()
        _model = LogisticModel.load(MODEL_PATH)
    return _model


def verdict_for(p: float) -> str:
    return "phishing" if p >= 0.7 else "suspicious" if p >= 0.35 else "safe"


def analyse_url(url: str, log=True) -> dict:
    row = vectorize(url)
    model = get_model()
    p = model.predict_proba(row)
    v = verdict_for(p)
    if log:
        db.log_scan("url", url, p, v)
    return {"url": url, "score": round(p, 4), "verdict": v,
            "factors": model.explain(row), "features": extract(url)}


def analyse_text(text: str, log=True) -> dict:
    urls = extract_urls(text)
    results = [analyse_url(u, log=False) for u in urls]
    cues, cue_score = analyse_cues(text)
    url_risk = max((r["score"] for r in results), default=0.0)
    # Fusion: URL evidence dominates, social-engineering cues amplify it.
    combined = min(1.0, url_risk * 0.75 + cue_score * 0.6 + (0.1 if urls and cues else 0.0))
    if not urls:
        combined = min(1.0, cue_score * 0.9)
    v = verdict_for(combined)
    if log:
        db.log_scan("message", text, combined, v)
    return {"score": round(combined, 4), "verdict": v, "cues": cues,
            "cue_score": round(cue_score, 3), "urls": results}


def model_metrics() -> dict:
    get_model()
    with open(METRICS_PATH) as f:
        return json.load(f)
