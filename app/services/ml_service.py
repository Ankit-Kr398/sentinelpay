"""Load one model version folder and score one transaction."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.schemas.transaction import ScoreRequest
from ml.feature_pipeline import (DEFAULT_AMOUNT_RATIO, DEFAULT_SECONDS_SINCE_LAST,
                                 add_payload_features)
from ml.feature_to_reason import ReasonExplainer

# Used when Redis is unavailable: the customer looks new.
SAFE_VELOCITY = {
    "tx_count_5m": 0,
    "tx_count_1h": 0,
    "spend_1h": 0.0,
    "distinct_devices_24h": 0,
    "seconds_since_last_tx": DEFAULT_SECONDS_SINCE_LAST,
    "amount_vs_user_avg": DEFAULT_AMOUNT_RATIO,
}


def _text(value: str | None, upper: bool = False):
    """Match the dataset's spelling: 'visa', 'gmail.com', product 'W'."""
    if value is None or not value.strip():
        return None
    value = value.strip()
    return value.upper() if upper else value.lower()


def _plain(value):
    """A JSON-safe copy of one feature value (missing becomes None)."""
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


class ModelService:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.version = meta["version"]
        self.features = meta["features"]
        self.categorical = meta["categorical_features"]
        self.thresholds = {row["target_fpr"]: row["threshold"] for row in meta["threshold_table"]}
        self.calibrator = joblib.load(model_dir / "calibrator.joblib")
        self.explainer = ReasonExplainer.from_artifacts(model_dir)

    def frame(self, req: ScoreRequest, velocity: dict) -> pd.DataFrame:
        """One-row input with the same columns and types as training."""
        row = {
            "TransactionDT": req.timestamp,
            "TransactionAmt": req.amount,
            "ProductCD": _text(req.product_code, upper=True),
            "card4": _text(req.card_network),
            "card6": _text(req.card_type),
            "P_emaildomain": _text(req.email_domain),
            "R_emaildomain": _text(req.recipient_email_domain),
            "addr1": req.billing_zip,
            "dist1": req.billing_shipping_distance,
            "DeviceType": _text(req.device_type),
        }
        df = add_payload_features(pd.DataFrame([row]))
        for name, value in velocity.items():
            df[name] = value
        for col in df.columns:
            if col in self.categorical:
                df[col] = df[col].astype("object").astype("category")
            else:
                df[col] = df[col].astype(np.float64)
        return df[self.features]

    def score(self, req: ScoreRequest, velocity: dict) -> tuple[float, list[str], dict]:
        """Return (calibrated score, reasons, the exact feature vector the model saw)."""
        frame = self.frame(req, velocity)
        raw, reasons = self.explainer.explain(frame)
        features = {name: _plain(value) for name, value in frame.iloc[0].items()}
        return float(self.calibrator.predict(raw)[0]), reasons[0], features

    def decide(self, score: float, block_fpr: float, challenge_fpr: float) -> str:
        if score >= self.thresholds[block_fpr]:
            return "BLOCK"
        if score >= self.thresholds[challenge_fpr]:
            return "CHALLENGE"
        return "APPROVE"
