"""Stage 1 diagnostics.

1. What did dropping dist1 / R_emaildomain cost? (judged on VALIDATION only)
2. How does the model do week by week across val + test? (drift check, not model selection)

Usage: python -m ml.diagnose --data-dir data/raw --out-dir artifacts/v1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ml.data_gate import load
from ml.feature_pipeline import PAYLOAD_FEATURES_V1, VELOCITY_FEATURES, build_feature_frame
from ml.train import VAL_END_DAY, fit, log, metrics, split3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/v1"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = build_feature_frame(load(args.data_dir))
    train, val, test = split3(df)
    # The ablation baseline is the ORIGINAL 17 features, i.e. without the two restored ones.
    core = [f for f in PAYLOAD_FEATURES_V1 if f not in ("dist1", "R_emaildomain")] + VELOCITY_FEATURES

    # 1. feature cost, validation only
    arms = {"v1 + velocity (current)": core,
            "  + dist1": core + ["dist1"],
            "  + R_emaildomain": core + ["R_emaildomain"],
            "  + both": core + ["dist1", "R_emaildomain"]}
    out = {"feature_cost_val": {}}
    models = {}
    for name, feats in arms.items():
        log(f"training: {name.strip()}")
        m = fit(train, val, feats, 42)
        models[name] = (m, feats)
        out["feature_cost_val"][name.strip()] = metrics(val["isFraud"], m.predict_proba(val[feats])[:, 1])
    print(pd.DataFrame(out["feature_cost_val"]).T.to_string())

    # 2. weekly performance of the current feature set (drift view)
    m, feats = models["v1 + velocity (current)"]
    both = pd.concat([val, test])
    both["p"] = m.predict_proba(both[feats])[:, 1]
    both["week"] = (both["TransactionDT"] // 86400) // 7
    rows = []
    for wk, g in both.groupby("week"):
        if g["isFraud"].sum() < 30:
            continue
        base = g["isFraud"].mean()
        pr = average_precision_score(g["isFraud"], g["p"])
        days = g["TransactionDT"] // 86400
        phase = "val" if days.max() < VAL_END_DAY else "test" if days.min() >= VAL_END_DAY else "mixed"
        rows.append({"week": int(wk), "split": phase, "n": len(g), "fraud_rate": round(base, 4),
                     "pr_auc": round(pr, 4), "pr_auc_over_base_rate": round(pr / base, 2)})
    weekly = pd.DataFrame(rows)
    out["weekly"] = rows
    print("\n", weekly.to_string(index=False))

    (args.out_dir / "diagnostics.json").write_text(json.dumps(out, indent=2))
    log("saved diagnostics.json")


if __name__ == "__main__":
    main()
