"""Train + evaluate the SentinelX model.

Usage:
    python -m sentinelx.train                    # synthetic data (offline demo)
    python -m sentinelx.train --csv urls.csv     # real data, columns: url,label (1=phishing)
"""
import argparse
import csv
import json
import os
import random

from .datagen import make_dataset
from .features import vectorize
from .model import LogisticModel

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "..", "models", "model.json")
METRICS_PATH = os.path.join(HERE, "..", "models", "metrics.json")


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(r["url"], int(r["label"])) for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--n", type=int, default=6000)
    args = ap.parse_args()

    rows = load_csv(args.csv) if args.csv else make_dataset(args.n)
    random.Random(1).shuffle(rows)
    X = [vectorize(u) for u, _ in rows]
    y = [t for _, t in rows]
    cut = int(0.8 * len(rows))
    Xtr, ytr, Xte, yte = X[:cut], y[:cut], X[cut:], y[cut:]

    print(f"Training on {len(Xtr)} URLs, testing on {len(Xte)} ...")
    model = LogisticModel().fit(Xtr, ytr)
    metrics = {"train": model.evaluate(Xtr, ytr), "test": model.evaluate(Xte, yte),
               "source": args.csv or "synthetic"}
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
