"""Audit records: build on the API side, validate and store on the worker side.

Imports only SQLAlchemy and the models, so the worker image stays small.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy.dialects.postgresql import insert

from app.db.models import Transaction

DEFAULT_STREAM = "audit:stream"
# The payload fields that are safe to keep. user_id, device_id and ip_address are left out:
# only their HMACs (user_ref, device_ref) are stored.
RAW_FIELDS = {"currency", "product_code", "card_network", "card_type", "email_domain",
              "recipient_email_domain", "billing_zip", "billing_shipping_distance", "device_type"}


def build_record(*, merchant_id: str, body, user_ref: str, device_ref: str | None,
                 features: dict, response) -> dict:
    return {
        "merchant_id": merchant_id,
        "external_tx_id": body.transaction_id,
        "user_ref": user_ref,
        "device_ref": device_ref,
        "amount": body.amount,
        "event_ts": body.timestamp,
        "raw_features": body.model_dump(include=RAW_FIELDS),
        "feature_vector": features,
        "fraud_score": response.fraud_score,
        "decision": response.decision,
        "top_reasons": response.top_reasons,
        "model_version": response.model_version,
        "processing_ms": response.processing_ms,
        "degraded": response.degraded,
    }


def to_row(record: dict) -> dict:
    """Validate one record and convert it to table columns. Raises on a malformed record."""
    return {
        "merchant_id": uuid.UUID(record["merchant_id"]),
        "external_tx_id": str(record["external_tx_id"]),
        "user_ref": str(record["user_ref"]),
        "device_ref": record["device_ref"],
        "amount": float(record["amount"]),
        "event_ts": datetime.fromtimestamp(int(record["event_ts"]), tz=timezone.utc),
        "raw_features": dict(record["raw_features"]),
        "feature_vector": dict(record["feature_vector"]),
        "fraud_score": float(record["fraud_score"]),
        "decision": str(record["decision"]),
        "top_reasons": list(record["top_reasons"]),
        "model_version": str(record["model_version"]),
        "processing_ms": float(record["processing_ms"]),
        "degraded": bool(record["degraded"]),
    }


def insert_rows(session_factory, rows: list[dict]) -> None:
    """One transaction. A row that already exists (a retry) is skipped silently."""
    stmt = insert(Transaction).values(rows).on_conflict_do_nothing(
        index_elements=["merchant_id", "external_tx_id"])
    with session_factory() as db:
        db.execute(stmt)
        db.commit()
