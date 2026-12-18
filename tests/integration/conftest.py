"""Shared test setup: a throwaway model, real Redis and Postgres, and tenant helpers."""
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.config import redis_url
from app.core.security import create_token
from app.db.models import Transaction
from app.main import create_app, make_redis
from app.services import auth_service as svc
from ml.calibrate import Platt
from ml.feature_pipeline import CATEGORICAL_FEATURES, FEATURES_ALL

load_dotenv()
JWT_SECRET = "test-secret-" + "x" * 40
PASSWORD = "correct horse battery"


@pytest.fixture(scope="session")
def session_factory():
    if not os.getenv("POSTGRES_PASSWORD"):
        pytest.skip("no database configured (.env)")
    from app.db.session import SessionLocal
    return SessionLocal


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 100, (500, len(FEATURES_ALL))), columns=FEATURES_ALL)
    for col in CATEGORICAL_FEATURES:
        X[col] = pd.Series(rng.choice(["a", "b"], 500)).astype("category")
    y = rng.integers(0, 2, 500)
    booster = lgb.train({"objective": "binary", "verbose": -1}, lgb.Dataset(X, y), 5)
    booster.save_model(str(out / "model.txt"))
    joblib.dump(Platt().fit(booster.predict(X), y), out / "calibrator.joblib")
    (out / "meta.json").write_text(json.dumps({
        "version": "test", "features": FEATURES_ALL, "categorical_features": CATEGORICAL_FEATURES,
        "threshold_table": [{"target_fpr": 0.01, "threshold": 0.9},
                            {"target_fpr": 0.05, "threshold": 0.6}],
    }))
    return out


@dataclass
class Tenant:
    merchant_id: str
    key: str
    key_id: str
    key_hash: str
    admin_id: str
    analyst_id: str
    admin_token: str
    analyst_token: str

    @property
    def headers(self):
        return {"X-API-Key": self.key}

    @property
    def admin(self):
        return {"Authorization": f"Bearer {self.admin_token}"}

    @property
    def analyst(self):
        return {"Authorization": f"Bearer {self.analyst_token}"}


class Env:
    """An app wired to real Redis and Postgres. Everything it creates is deleted afterwards."""

    def __init__(self, model_dir, session_factory, redis_address=None):
        self.stream = f"audit:test:{uuid.uuid4().hex}"  # never the real stream
        self.now = 5000.0  # fixed clock: the rate-limit second only moves when a test says so
        self.redis = make_redis(redis_address or redis_url())
        self.sessions = session_factory
        self.merchants, self.hashes, self.users = [], [], []
        app = create_app(model_dir, self.redis, pepper="test-pepper", secret=JWT_SECRET,
                         session_factory=session_factory, clock=lambda: self.now,
                         audit_stream=self.stream)
        self._context = TestClient(app)
        self.client = self._context.__enter__()

    def tenant(self, rps=50) -> Tenant:
        with self.sessions() as db:
            merchant = svc.create_merchant(db, "test merchant", rate_limit_rps=rps)
            admin = svc.create_user(db, f"admin-{uuid.uuid4().hex}@t.example", PASSWORD,
                                    "merchant_admin", merchant.id)
            analyst = svc.create_user(db, f"analyst-{uuid.uuid4().hex}@t.example", PASSWORD,
                                      "analyst", merchant.id)
            row, key = svc.issue_api_key(db, merchant.id, "test")
        self.merchants.append(merchant.id)
        self.hashes.append(row.key_hash)
        def token(user):
            return create_token(JWT_SECRET, user.id, merchant.id, user.role)

        return Tenant(str(merchant.id), key, str(row.id), row.key_hash, str(admin.id),
                      str(analyst.id), token(admin), token(analyst))

    def platform_admin_headers(self) -> dict:
        with self.sessions() as db:
            user = svc.create_user(db, f"root-{uuid.uuid4().hex}@t.example", PASSWORD,
                                   "platform_admin", None)
        self.users.append(user.id)
        return {"Authorization": "Bearer " + create_token(JWT_SECRET, user.id, None, user.role)}

    def worker(self, **kwargs):
        from worker.audit_worker import AuditWorker
        return AuditWorker(self.redis, kwargs.pop("sessions", self.sessions), stream=self.stream, **kwargs)

    def add_transaction(self, tenant: Tenant) -> str:
        with self.sessions() as db:
            row = Transaction(
                merchant_id=uuid.UUID(tenant.merchant_id), external_tx_id=uuid.uuid4().hex,
                user_ref="u" * 64, amount=10.0, event_ts=datetime.now(timezone.utc),
                raw_features={}, feature_vector={}, fraud_score=0.1, decision="APPROVE",
                top_reasons=[], model_version="test", processing_ms=1.0)
            db.add(row)
            db.commit()
            return str(row.id)

    def close(self):
        self._context.__exit__(None, None, None)
        with self.sessions() as db:
            for m in self.merchants:
                for sql in ("DELETE FROM feedback_labels WHERE transaction_id IN "
                            "(SELECT id FROM transactions WHERE merchant_id = :m)",
                            "DELETE FROM transactions WHERE merchant_id = :m",
                            "DELETE FROM api_keys WHERE merchant_id = :m",
                            "DELETE FROM users WHERE merchant_id = :m",
                            "DELETE FROM merchants WHERE id = :m"):
                    db.execute(text(sql), {"m": m})
            for u in self.users:
                db.execute(text("DELETE FROM users WHERE id = :u"), {"u": u})
            db.commit()
        try:
            for h in self.hashes:
                for pattern in (f"apikey:{h}", f"rl:{h}:*", f"idem:{h}:*"):
                    for key in self.redis.scan_iter(pattern, count=1000):
                        self.redis.delete(key)
            self.redis.delete(self.stream, f"{self.stream}:dead")
            for m in self.merchants:
                for key in self.redis.scan_iter(f"t2:{m}:*", count=1000):
                    self.redis.delete(key)
        except Exception:  # Redis may be intentionally unreachable in a test
            pass


@pytest.fixture
def env(tiny_model, session_factory):
    e = Env(tiny_model, session_factory)
    yield e
    e.close()


@pytest.fixture
def env_redis_down(tiny_model, session_factory):
    e = Env(tiny_model, session_factory, redis_address="redis://127.0.0.1:1/0")
    yield e
    e.close()
