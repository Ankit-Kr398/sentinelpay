"""Save the reference distributions the drift job compares live traffic against.

Reference period = the validation days (out-of-sample, the last period before the test period).
Usage: python -m ml.make_reference
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb

from ml.data_gate import load
from ml.feature_pipeline import build_feature_frame
from ml.train import split3
from monitoring.drift_job import MONITORED
from monitoring.psi import make_reference

MODEL_DIR, DATA_DIR = Path("artifacts/v1"), Path("data/raw")


def main():
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    booster = lgb.Booster(model_file=str(MODEL_DIR / "model.txt"))
    calibrator = joblib.load(MODEL_DIR / "calibrator.joblib")
    print("Building features for all rows (takes a few minutes)...", flush=True)
    _, val, _ = split3(build_feature_frame(load(DATA_DIR)))
    scores = calibrator.predict(booster.predict(val[meta["features"]]))
    reference = {
        "period": "validation days (TransactionDT day 120 to 149)",
        "rows": int(len(val)),
        "model_version": meta["version"],
        "score": make_reference(scores),
        "features": {name: make_reference(val[name]) for name in MONITORED},
    }
    out = MODEL_DIR / "reference.json"
    out.write_text(json.dumps(reference, indent=1))
    print(f"Wrote {out} from {len(val)} rows")


if __name__ == "__main__":
    main()
