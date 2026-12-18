"""Schema rules enforced by Postgres. Needs a migrated database; every test rolls back."""
import os
from datetime import datetime, timezone

import pytest

pytest.importorskip("sqlalchemy")
from dotenv import load_dotenv
from sqlalchemy.exc import IntegrityError  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

load_dotenv()
if not os.getenv("POSTGRES_PASSWORD"):
    pytest.skip("no database configured (.env)", allow_module_level=True)

from app.db.models import Merchant, Transaction, User  # noqa: E402
from app.db.session import engine  # noqa: E402


@pytest.fixture
def session():
    with engine.connect() as conn:
        outer = conn.begin()
        with Session(bind=conn, join_transaction_mode="create_savepoint") as s:
            yield s
        outer.rollback()


def make_merchant(session, **kwargs):
    merchant = Merchant(name="test", **kwargs)
    session.add(merchant)
    session.flush()
    return merchant


def make_tx(merchant, external_id="tx-1"):
    return Transaction(
        merchant_id=merchant.id, external_tx_id=external_id, user_ref="u" * 64,
        amount=10.0, event_ts=datetime.now(timezone.utc), raw_features={},
        feature_vector={}, fraud_score=0.1, decision="APPROVE", top_reasons=[],
        model_version="v1", processing_ms=1.0,
    )


def test_merchant_defaults(session):
    merchant = make_merchant(session)
    session.refresh(merchant)
    assert (merchant.block_fpr, merchant.challenge_fpr) == (0.01, 0.05)


def test_block_fpr_must_be_below_challenge_fpr(session):
    with pytest.raises(IntegrityError):
        make_merchant(session, block_fpr=0.05, challenge_fpr=0.01)


def test_same_tx_id_rejected_within_merchant_only(session):
    a, b = make_merchant(session), make_merchant(session)
    session.add_all([make_tx(a), make_tx(b)])
    session.flush()  # same external ID, different merchants: allowed
    session.add(make_tx(a))
    with pytest.raises(IntegrityError):
        session.flush()


def test_analyst_needs_a_merchant(session):
    session.add(User(email="x@example.com", password_hash="h", role="analyst"))
    with pytest.raises(IntegrityError):
        session.flush()
