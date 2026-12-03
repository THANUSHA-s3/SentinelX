"""Logistic regression implemented from scratch (pure Python, zero dependencies).

Includes: z-score standardisation, L2-regularised mini-batch gradient descent,
evaluation metrics (accuracy / precision / recall / F1 / ROC-AUC) and
per-prediction explanations (contribution = weight x standardised value).
"""
import json
import math
import random

from .features import FEATURE_NAMES, FEATURES, FEATURES_LOW


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class LogisticModel:
    def __init__(self):
        self.w = [0.0] * len(FEATURE_NAMES)
        self.b = 0.0
        self.mean = [0.0] * len(FEATURE_NAMES)
        self.std = [1.0] * len(FEATURE_NAMES)

    # ---------------------------------------------------------------- training
    def fit(self, X, y, epochs=60, lr=0.1, l2=1e-3, batch=64, seed=7):
        n, d = len(X), len(X[0])
        self.mean = [sum(r[j] for r in X) / n for j in range(d)]
        self.std = [
            math.sqrt(sum((r[j] - self.mean[j]) ** 2 for r in X) / n) or 1.0
            for j in range(d)
        ]
        Z = [self._scale(r) for r in X]
        rng = random.Random(seed)
        idx = list(range(n))
        for ep in range(epochs):
            rng.shuffle(idx)
            step = lr / (1 + 0.05 * ep)
            for s in range(0, n, batch):
                chunk = idx[s:s + batch]
                gw = [0.0] * d
                gb = 0.0
                for i in chunk:
                    err = sigmoid(sum(wj * zj for wj, zj in zip(self.w, Z[i])) + self.b) - y[i]
                    gb += err
                    zi = Z[i]
                    for j in range(d):
                        gw[j] += err * zi[j]
                m = len(chunk)
                for j in range(d):
                    self.w[j] -= step * (gw[j] / m + l2 * self.w[j])
                self.b -= step * gb / m
        return self

    def _scale(self, row):
        return [(v - m) / s for v, m, s in zip(row, self.mean, self.std)]

    # -------------------------------------------------------------- prediction
    def predict_proba(self, row) -> float:
        z = self._scale(row)
        return sigmoid(sum(w * v for w, v in zip(self.w, z)) + self.b)

    def explain(self, row, top=6):
        """Return the features that pushed the score most, with direction."""
        z = self._scale(row)
        out = []
        for name, w, v, raw in zip(FEATURE_NAMES, self.w, z, row):
            c = w * v
            out.append({"feature": name, "label": FEATURES[name] if v >= 0 else FEATURES_LOW[name],
                        "value": round(raw, 3), "contribution": round(c, 3)})
        out.sort(key=lambda r: -abs(r["contribution"]))
        return out[:top]

    # -------------------------------------------------------------- evaluation
    def evaluate(self, X, y, threshold=0.5):
        probs = [self.predict_proba(r) for r in X]
        tp = sum(1 for p, t in zip(probs, y) if p >= threshold and t == 1)
        fp = sum(1 for p, t in zip(probs, y) if p >= threshold and t == 0)
        tn = sum(1 for p, t in zip(probs, y) if p < threshold and t == 0)
        fn = sum(1 for p, t in zip(probs, y) if p < threshold and t == 1)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {
            "accuracy": round((tp + tn) / len(y), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc(probs, y), 4),
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "n": len(y),
        }

    # ------------------------------------------------------------ persistence
    def to_dict(self):
        return {"features": FEATURE_NAMES, "w": self.w, "b": self.b,
                "mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.w, m.b, m.mean, m.std = d["w"], d["b"], d["mean"], d["std"]
        return m

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


def roc_auc(probs, y) -> float:
    """Rank-based AUC (Mann-Whitney U) with tie handling."""
    pairs = sorted(zip(probs, y))
    pos = sum(y)
    neg = len(y) - pos
    if not pos or not neg:
        return 0.5
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        rank_sum += avg_rank * sum(t for _, t in pairs[i:j])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)
