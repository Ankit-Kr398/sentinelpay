"""Stage 1: compare, tune, calibrate, set thresholds, evaluate once on test, save.

Usage:
    python -m ml.train --data-dir data/raw --out-dir artifacts/v1

Steps (all model choices use VALIDATION only; test is touched exactly once, at the end):
  A. velocity check:  payload-only vs payload+velocity, several seeds
  B. imbalance:       unweighted vs scale_pos_weight (sqrt and full ratio), several seeds
  C. light tuning:    small random search, best validation PR-AUC
  D. calibration:     isotonic vs Platt (fair comparison), refit on validation
  E. thresholds:      BLOCK ~1% FPR, CHALLENGE ~5% FPR, from validation
  F. test:            one final evaluation + save artifacts
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss

from ml.calibrate import choose_and_fit, operating_point
from ml.data_gate import load, recall_at_fpr
from ml.feature_pipeline import (CATEGORICAL_FEATURES, PAYLOAD_FEATURES_V1, VELOCITY_FEATURES,
                                 add_payload_features, compute_velocity_features)

BASE_PARAMS = dict(n_estimators=3000, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
TRAIN_END_DAY, VAL_END_DAY = 120, 150  # train: days <120, val: 120-149, test: >=150


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split3(df):
    day = df["TransactionDT"] // 86400
    return df[day < TRAIN_END_DAY], df[(day >= TRAIN_END_DAY) & (day < VAL_END_DAY)], df[day >= VAL_END_DAY]


def fit(train, val, features, seed, **overrides):
    model = lgb.LGBMClassifier(**{**BASE_PARAMS, **overrides, "random_state": seed})
    model.fit(train[features], train["isFraud"], eval_set=[(val[features], val["isFraud"])],
              eval_metric="average_precision", callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def metrics(y, p):
    return {"pr_auc": round(float(average_precision_score(y, p)), 4),
            "recall_at_1pct_fpr": round(recall_at_fpr(y, p, 0.01), 4),
            "recall_at_0.5pct_fpr": round(recall_at_fpr(y, p, 0.005), 4)}


def run_seeds(train, val, features, seeds, **overrides):
    runs = []
    for s in seeds:
        m = fit(train, val, features, s, **overrides)
        runs.append(metrics(val["isFraud"], m.predict_proba(val[features])[:, 1]))
    return {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4),
                "std": round(float(np.std([r[k] for r in runs])), 4)} for k in runs[0]}


def calibration_table(y, s):
    edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s < hi)
        if m.sum():
            rows.append({"score_range": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(m.sum()),
                         "mean_predicted": round(float(s[m].mean()), 4),
                         "actual_fraud_rate": round(float(y[m].mean()), 4)})
    return rows


def decision_report(y, s, block_thr, chal_thr):
    block = s >= block_thr
    chal = (s >= chal_thr) & ~block
    appr = ~(block | chal)
    neg, pos = (y == 0).sum(), (y == 1).sum()
    out = {}
    for name, m in [("BLOCK", block), ("CHALLENGE", chal), ("APPROVE", appr)]:
        out[name] = {"share_of_traffic": round(float(m.mean()), 4),
                     "fraud_rate_inside": round(float(y[m].mean()), 4) if m.any() else None}
    out["block_fpr"] = round(float((block & (y == 0)).sum() / neg), 4)
    out["block_recall"] = round(float((block & (y == 1)).sum() / pos), 4)
    out["block_plus_challenge_fpr"] = round(float(((block | chal) & (y == 0)).sum() / neg), 4)
    out["block_plus_challenge_recall"] = round(float(((block | chal) & (y == 1)).sum() / pos), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/v1"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--trials", type=int, default=6, help="tuning trials (0 = skip)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seeds))

    log("loading data and building features")
    df = add_payload_features(load(args.data_dir))
    df = df.join(compute_velocity_features(df))
    train, val, test = split3(df)
    log(f"rows: train={len(train)} val={len(val)} test={len(test)}")
    feats_base = PAYLOAD_FEATURES_V1
    feats_all = PAYLOAD_FEATURES_V1 + VELOCITY_FEATURES
    result = {}

    # A. velocity check
    log("A. velocity check")
    result["A_velocity_check"] = {
        "payload_only": run_seeds(train, val, feats_base, seeds),
        "with_velocity": run_seeds(train, val, feats_all, seeds),
    }
    print(json.dumps(result["A_velocity_check"], indent=2))

    # B. imbalance handling (with velocity features)
    log("B. imbalance handling")
    ratio = float((train["isFraud"] == 0).sum() / (train["isFraud"] == 1).sum())
    arms = {"unweighted": {}, "sqrt_ratio": {"scale_pos_weight": ratio ** 0.5},
            "full_ratio": {"scale_pos_weight": ratio}}
    result["B_imbalance"] = {"neg_to_pos_ratio": round(ratio, 1)}
    result["B_imbalance"]["unweighted"] = result["A_velocity_check"]["with_velocity"]  # same run
    for name in ("sqrt_ratio", "full_ratio"):
        result["B_imbalance"][name] = run_seeds(train, val, feats_all, seeds, **arms[name])
    best_arm = max(arms, key=lambda a: result["B_imbalance"][a]["pr_auc"]["mean"])
    result["B_imbalance"]["winner"] = best_arm
    print(json.dumps(result["B_imbalance"], indent=2))

    # C. light tuning (seed 42, validation PR-AUC)
    best_params = dict(arms[best_arm])
    if args.trials > 0:
        log("C. tuning")
        rng = np.random.default_rng(42)
        trials = [{}]  # trial 0 = current defaults
        for _ in range(args.trials - 1):
            trials.append({"num_leaves": int(rng.choice([31, 63, 127])),
                           "min_child_samples": int(rng.choice([50, 100, 200])),
                           "colsample_bytree": float(rng.choice([0.6, 0.8, 1.0])),
                           "reg_lambda": float(rng.choice([0.0, 1.0, 10.0]))})
        scored = []
        for t in trials:
            m = fit(train, val, feats_all, 42, **best_params, **t)
            pr = average_precision_score(val["isFraud"], m.predict_proba(val[feats_all])[:, 1])
            scored.append((pr, t))
            log(f"   trial {t} -> val PR-AUC {pr:.4f}")
        best_pr, best_t = max(scored, key=lambda x: x[0])
        best_params.update(best_t)
        result["C_tuning"] = {"best_val_pr_auc": round(float(best_pr), 4), "best_params": best_params,
                              "all_trials": [{"params": t, "val_pr_auc": round(float(p), 4)} for p, t in scored]}

    # Final model
    log("final model")
    model = fit(train, val, feats_all, 42, **best_params)
    y_val, y_test = val["isFraud"].to_numpy(), test["isFraud"].to_numpy()
    p_val = model.predict_proba(val[feats_all])[:, 1]

    # D. calibration
    log("D. calibration")
    order = np.argsort(val["TransactionDT"].to_numpy(), kind="mergesort")
    calibrator, cal_report = choose_and_fit(p_val, y_val, order)
    s_val = calibrator.predict(p_val)
    result["D_calibration"] = cal_report

    # E. thresholds from validation (calibrated scores)
    log("E. thresholds")
    table = [operating_point(y_val, s_val, f) for f in (0.005, 0.01, 0.02, 0.05, 0.10)]
    block = operating_point(y_val, s_val, 0.01)
    challenge = operating_point(y_val, s_val, 0.05)
    result["E_thresholds"] = {"block": block, "challenge": challenge, "table": table}

    # F. test: evaluated once
    log("F. test evaluation (once)")
    p_test = model.predict_proba(test[feats_all])[:, 1]
    s_test = calibrator.predict(p_test)
    result["F_test"] = {
        "raw": {**metrics(y_test, p_test), "brier": round(float(brier_score_loss(y_test, p_test)), 5)},
        "calibrated": {**metrics(y_test, s_test), "brier": round(float(brier_score_loss(y_test, s_test)), 5)},
        "calibration_table_test": calibration_table(y_test, s_test),
        "decisions_at_val_thresholds": decision_report(y_test, s_test, block["threshold"], challenge["threshold"]),
        "test_fraud_rate": round(float(y_test.mean()), 4), "val_fraud_rate": round(float(y_val.mean()), 4),
    }
    print(json.dumps(result["E_thresholds"], indent=2))
    print(json.dumps(result["F_test"], indent=2))

    # Save artifacts
    model.booster_.save_model(str(args.out_dir / "model.txt"))  # stores pandas categories too
    joblib.dump(calibrator, args.out_dir / "calibrator.joblib")
    meta = {
        "version": "v1", "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_window_days": [0, TRAIN_END_DAY - 1], "val_window_days": [TRAIN_END_DAY, VAL_END_DAY - 1],
        "features": feats_all, "categorical_features": CATEGORICAL_FEATURES,
        "params": {**BASE_PARAMS, **best_params}, "best_iteration": int(model.best_iteration_),
        "imbalance_strategy": best_arm, "calibration_method": cal_report["chosen"],
        "threshold_table": table, "block": block, "challenge": challenge,
        "test_metrics_calibrated": result["F_test"]["calibrated"],
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (args.out_dir / "experiments.json").write_text(json.dumps(result, indent=2))
    log(f"saved to {args.out_dir}")


if __name__ == "__main__":
    main()
