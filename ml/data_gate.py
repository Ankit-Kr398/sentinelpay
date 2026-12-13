"""Stage 0 data gate: are velocity features worth building?

Usage:
    python -m ml.data_gate --data-dir data/raw --out-dir reports/data_gate

Needs train_transaction.csv and train_identity.csv from the Kaggle
IEEE-CIS competition in --data-dir. Uses validation only; test is untouched.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve

from ml.feature_pipeline import VELOCITY_FEATURES, build_user_id, compute_velocity_features

TX_COLS = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
           "card1", "card4", "card6", "addr1", "dist1", "P_emaildomain", "R_emaildomain", "D1"]
ID_COLS = ["TransactionID", "DeviceType", "DeviceInfo"]
CATEGORICAL = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType"]
PAYLOAD_FEATURES = ["TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain",
                    "R_emaildomain", "addr1", "dist1", "DeviceType", "hour", "dow"]


def load(data_dir: Path) -> pd.DataFrame:
    tx = pd.read_csv(data_dir / "train_transaction.csv", usecols=TX_COLS)
    ident = pd.read_csv(data_dir / "train_identity.csv", usecols=ID_COLS)
    df = tx.merge(ident, on="TransactionID", how="left").reset_index(drop=True)
    df["user_id"] = build_user_id(df)
    df["device_id"] = df["DeviceInfo"]  # closest thing to a device id in IEEE-CIS
    df["hour"] = (df["TransactionDT"] // 3600) % 24
    df["dow"] = (df["TransactionDT"] // 86400) % 7  # relative weekday; true start day unknown
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def coverage_report(df):
    per_user = df.groupby("user_id").size()
    return {
        "rows": len(df),
        "fraud_rate": round(df["isFraud"].mean(), 4),
        "pct_non_null": {c: round(df[c].notna().mean(), 4)
                         for c in ["D1", "addr1", "dist1", "DeviceType", "DeviceInfo"]},
        "n_users": int(per_user.size),
        "tx_per_user": {q: float(per_user.quantile(q)) for q in [0.5, 0.9, 0.99]},
        "pct_users_single_tx": round((per_user == 1).mean(), 4),
    }


def velocity_report(df, out_dir):
    report = {}
    for f in VELOCITY_FEATURES:
        s = df[f]
        report[f] = {"pct_zero": round((s == 0).mean(), 4),
                     **{f"p{int(q*100)}": round(float(s.quantile(q)), 3) for q in [0.5, 0.9, 0.99]}}
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(s.clip(upper=s.quantile(0.999)), bins=60, log=True)
        ax.set_title(f)
        fig.savefig(out_dir / f"hist_{f}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    # Does fraud rate rise with activity? Quick signal check.
    buckets = pd.cut(df["tx_count_1h"], [-1, 0, 1, 4, np.inf], labels=["0", "1", "2-4", "5+"])
    report["fraud_rate_by_tx_count_1h"] = (
        df.groupby(buckets, observed=False)["isFraud"].agg(["mean", "size"]).round(4).to_dict("index"))
    return report


def time_split(df):
    day = df["TransactionDT"] // 86400
    return df[day < 120], df[(day >= 120) & (day < 150)]  # ~4 months train, 1 month val


def recall_at_fpr(y, p, target):
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= target].max())


def train_eval(train, val, features):
    model = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.05, num_leaves=63,
                               min_child_samples=100, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=42, verbose=-1)
    model.fit(train[features], train["isFraud"], eval_set=[(val[features], val["isFraud"])],
              eval_metric="average_precision", callbacks=[lgb.early_stopping(100, verbose=False)])
    p = model.predict_proba(val[features])[:, 1]
    y = val["isFraud"]
    return {"pr_auc": round(average_precision_score(y, p), 4),
            "recall_at_1pct_fpr": round(recall_at_fpr(y, p, 0.01), 4),
            "recall_at_0.5pct_fpr": round(recall_at_fpr(y, p, 0.005), 4),
            "best_iteration": int(model.best_iteration_)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/data_gate"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load(args.data_dir)
    df = df.join(compute_velocity_features(df))

    result = {"coverage": coverage_report(df), "velocity": velocity_report(df, args.out_dir)}
    train, val = time_split(df)
    result["split_rows"] = {"train": len(train), "val": len(val)}
    result["baseline"] = train_eval(train, val, PAYLOAD_FEATURES)
    result["with_velocity"] = train_eval(train, val, PAYLOAD_FEATURES + VELOCITY_FEATURES)
    result["pr_auc_lift"] = round(result["with_velocity"]["pr_auc"] - result["baseline"]["pr_auc"], 4)

    (args.out_dir / "data_gate.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
