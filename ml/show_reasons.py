"""Print score, decision and reasons for a handful of TEST transactions, so you can judge
whether the reasons make sense.

Usage: python -m ml.show_reasons --data-dir data/raw --artifact-dir artifacts/v1
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from ml.data_gate import load
from ml.feature_pipeline import add_payload_features, compute_velocity_features
from ml.feature_to_reason import ReasonExplainer
from ml.train import split3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--artifact-dir", type=Path, default=Path("artifacts/v1"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta = json.loads((args.artifact_dir / "meta.json").read_text())
    calibrator = joblib.load(args.artifact_dir / "calibrator.joblib")
    explainer = ReasonExplainer.from_artifacts(args.artifact_dir)

    df = add_payload_features(load(args.data_dir))
    df = df.join(compute_velocity_features(df))
    _, _, test = split3(df)

    raw = explainer.booster.predict(test[explainer.features])
    score = calibrator.predict(raw)
    y = test["isFraud"].to_numpy()
    order = np.argsort(-score)
    rng = np.random.default_rng(args.seed)

    fraud_idx = [i for i in order if y[i] == 1]
    legit_idx = [i for i in order if y[i] == 0]
    picks = ([("CAUGHT FRAUD (top score)", i) for i in fraud_idx[:3]]
             + [("FALSE ALARM (legit, high score)", i) for i in legit_idx[:2]]
             + [("MISSED FRAUD (lowest score)", i) for i in fraud_idx[-2:]]
             + [("RANDOM LEGIT", int(rng.choice(legit_idx)))])

    block, challenge = meta["block"]["threshold"], meta["challenge"]["threshold"]
    for title, i in picks:
        row = test.iloc[[i]]
        _, reasons = explainer.explain(row)
        s = float(score[i])
        decision = "BLOCK" if s >= block else "CHALLENGE" if s >= challenge else "APPROVE"
        print(f"\n[{title}]  score={s:.3f}  decision={decision}")
        for r in reasons[0] or ["(no notable risk signals)"]:
            print(f"   - {r}")


if __name__ == "__main__":
    main()
