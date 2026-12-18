"""Load one model version folder and score one transaction."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.schemas.transaction import ScoreRequest
from ml.feature_pipeline import DEFAULT_AMOUNT_RATIO, DEFAULT_SECONDS_SINCE_LAST, add_payload_features, payload_arrays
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


REASON_MODES = ("all", "flagged")


class ModelService:
    def __init__(self, model_dir, reasons_for: str = "all"):
        """reasons_for: "all" explains every decision; "flagged" only CHALLENGE and BLOCK.

        The explanation (TreeSHAP) is most of the CPU a request uses, so "flagged" lets far more
        requests through on the same hardware. An approved payment then has no reasons.
        """
        if reasons_for not in REASON_MODES:
            raise ValueError(f"reasons_for must be one of {REASON_MODES}")
        self.reasons_for = reasons_for
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.version = meta["version"]
        self.features = meta["features"]
        self.categorical = meta["categorical_features"]
        self.thresholds = {row["target_fpr"]: row["threshold"] for row in meta["threshold_table"]}
        self.calibrator = joblib.load(model_dir / "calibrator.joblib")
        self.explainer = ReasonExplainer.from_artifacts(model_dir)
        # LightGBM stores each categorical column's levels in the model file; a value's code is its
        # position there, and an unknown value is missing. (This is what its own pandas path does.)
        order = [name for name in self.features if name in self.categorical]
        levels = self.explainer.booster.pandas_categorical or []
        self.codes = {name: {value: float(i) for i, value in enumerate(known)}
                      for name, known in zip(order, levels, strict=True)}

    def frame(self, req: ScoreRequest, velocity: dict) -> pd.DataFrame:
        """One-row pandas input, as in training. The slow reference that score() must agree with."""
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

    def row(self, req: ScoreRequest, velocity: dict) -> tuple[list, list]:
        """The model input without pandas: (numbers for LightGBM, readable values), in feature order."""
        raw = {
            "TransactionAmt": req.amount,
            "ProductCD": _text(req.product_code, upper=True),
            "card4": _text(req.card_network),
            "card6": _text(req.card_type),
            "P_emaildomain": _text(req.email_domain),
            "R_emaildomain": _text(req.recipient_email_domain),
            "addr1": req.billing_zip,
            "dist1": req.billing_shipping_distance,
            "DeviceType": _text(req.device_type),
            **{k: v.item() for k, v in payload_arrays(req.timestamp, req.amount).items()},
            **velocity,
        }
        nan = float("nan")
        values, numbers = [], []
        for name in self.features:
            value = raw[name]
            if name in self.codes:
                values.append(nan if value is None else value)
                numbers.append(self.codes[name].get(value, nan))
            else:
                value = nan if value is None else float(value)
                values.append(value)
                numbers.append(value)
        return numbers, values

    def predict(self, req: ScoreRequest, velocity: dict) -> tuple[float, list, list]:
        """The calibrated score alone (a fraction of a millisecond), plus the row for explaining it."""
        numbers, values = self.row(req, velocity)
        raw = float(self.explainer.booster.predict(np.asarray([numbers]), num_threads=1)[0])
        return float(self.calibrator.predict(np.array([raw]))[0]), numbers, values

    def wants_reasons(self, decision: str) -> bool:
        return self.reasons_for == "all" or decision != "APPROVE"

    def reasons(self, numbers: list, values: list) -> list[str]:
        """Up to three sentences on why the score is what it is (TreeSHAP: the slow part)."""
        return self.explainer.explain_row(numbers, values)[1]

    def feature_vector(self, values: list) -> dict:
        return {name: None if isinstance(v, float) and v != v else v for name, v in zip(self.features, values)}

    def score(self, req: ScoreRequest, velocity: dict) -> tuple[float, list[str], dict]:
        """Return (calibrated score, reasons, the exact feature vector the model saw). Always explains."""
        score, numbers, values = self.predict(req, velocity)
        return score, self.reasons(numbers, values), self.feature_vector(values)

    def score_with_pandas(self, req: ScoreRequest, velocity: dict) -> tuple[float, list[str], dict]:
        """Same answer through the slow pandas path. Used only to test score()."""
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
