"""Database tables (blueprint section 8)."""
import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    MetaData,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING = {
    "pk": "pk_%(table_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)
    type_annotation_map = {datetime: DateTime(timezone=True)}


def uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(primary_key=True, server_default=text("gen_random_uuid()"))


def now_column() -> Mapped[datetime]:
    return mapped_column(server_default=func.now())


class Merchant(Base):
    __tablename__ = "merchants"
    __table_args__ = (
        CheckConstraint(
            "block_fpr > 0 AND block_fpr < challenge_fpr AND challenge_fpr < 1",
            name="fpr_order",
        ),
        CheckConstraint("rate_limit_rps > 0", name="rate_limit_positive"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    name: Mapped[str] = mapped_column(String(200))
    # Operating points, not raw scores: looked up in the model's threshold_table.
    block_fpr: Mapped[float] = mapped_column(server_default=text("0.01"))
    challenge_fpr: Mapped[float] = mapped_column(server_default=text("0.05"))
    rate_limit_rps: Mapped[int] = mapped_column(server_default=text("50"))
    created_at: Mapped[datetime] = now_column()


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = uuid_pk()
    merchant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("merchants.id"), index=True)
    key_prefix: Mapped[str] = mapped_column(String(16))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)  # SHA-256 hex
    label: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = now_column()
    last_used_at: Mapped[datetime | None]
    revoked_at: Mapped[datetime | None]


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(
            "role IN ('merchant_admin', 'analyst', 'platform_admin')", name="role_valid"
        ),
        # Only platform admins have no merchant.
        CheckConstraint(
            "(role = 'platform_admin') = (merchant_id IS NULL)", name="role_merchant"
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    merchant_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("merchants.id"), index=True
    )
    email: Mapped[str] = mapped_column(String(320), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = now_column()


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        UniqueConstraint("merchant_id", "external_tx_id"),
        Index(None, "merchant_id", "created_at"),
        Index(None, "decision"),
        CheckConstraint("decision IN ('APPROVE', 'CHALLENGE', 'BLOCK')", name="decision_valid"),
        CheckConstraint("fraud_score >= 0 AND fraud_score <= 1", name="score_range"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    merchant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("merchants.id"))
    external_tx_id: Mapped[str] = mapped_column(String(100))
    user_ref: Mapped[str] = mapped_column(String(64))  # HMAC, never the raw ID
    device_ref: Mapped[str | None] = mapped_column(String(64))  # HMAC
    amount: Mapped[float]
    event_ts: Mapped[datetime]
    # Must not contain raw user_id, device_id or ip_address.
    raw_features: Mapped[dict] = mapped_column(JSONB)
    feature_vector: Mapped[dict] = mapped_column(JSONB)
    fraud_score: Mapped[float]
    decision: Mapped[str] = mapped_column(String(10))
    top_reasons: Mapped[list] = mapped_column(JSONB)
    model_version: Mapped[str] = mapped_column(String(50))
    processing_ms: Mapped[float]
    degraded: Mapped[bool] = mapped_column(server_default=text("false"))
    created_at: Mapped[datetime] = now_column()


class FeedbackLabel(Base):
    __tablename__ = "feedback_labels"
    __table_args__ = (CheckConstraint("actual_label IN (0, 1)", name="label_binary"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    # One current label per transaction; relabeling updates the row.
    transaction_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("transactions.id"), unique=True
    )
    analyst_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"))
    actual_label: Mapped[int] = mapped_column(SmallInteger)
    notes: Mapped[str | None] = mapped_column(Text)
    labeled_at: Mapped[datetime] = now_column()


class ModelVersion(Base):
    __tablename__ = "model_versions"

    version: Mapped[str] = mapped_column(String(50), primary_key=True)
    trained_at: Mapped[datetime]
    train_window: Mapped[dict] = mapped_column(JSONB)
    pr_auc: Mapped[float]
    recall_at_1pct_fpr: Mapped[float]
    calibration_method: Mapped[str] = mapped_column(String(20))
    threshold_table: Mapped[list] = mapped_column(JSONB)
    artifact_path: Mapped[str] = mapped_column(String(500))
