"""Re-measure the saved model on the current features. Trains nothing.

Usage: python -m ml.evaluate
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
from sklearn.metrics import average_precision_score

from ml.data_gate import load, recall_at_fpr
from ml.feature_pipeline import build_feature_frame
from ml.train import decision_report, split3

MODEL_DIR, DATA_DIR = Path("artifacts/v1"), Path("data/raw")


def main():
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    booster = lgb.Booster(model_file=str(MODEL_DIR / "model.txt"))
    calibrator = joblib.load(MODEL_DIR / "calibrator.joblib")

    print("Building features for all rows (takes a few minutes)...", flush=True)
    _, _, test = split3(build_feature_frame(load(DATA_DIR)))
    y = test["isFraud"].to_numpy()
    score = calibrator.predict(booster.predict(test[meta["features"]]))
    report = decision_report(y, score, meta["block"]["threshold"], meta["challenge"]["threshold"])

    before = meta["test_metrics_calibrated"]
    print(f"TEST PR-AUC          now {average_precision_score(y, score):.4f}  before {before['pr_auc']}")
    print(f"TEST recall@1% FPR   now {recall_at_fpr(y, score, 0.01):.4f}  before {before['recall_at_1pct_fpr']}")
    for name in ("block_fpr", "block_recall", "block_plus_challenge_fpr", "block_plus_challenge_recall"):
        print(f"{name:28s} {report[name]}")


if __name__ == "__main__":
    main()
