"""Run: python -m uvicorn app.main:app"""
import os
import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.api.v1.endpoints import auth, feedback, merchants, score
from app.core import metrics
from app.core.config import jwt_secret, redis_url
from app.services.ml_service import ModelService
from app.services.redis_service import VelocityStore


def make_redis(url: str) -> Redis:
    # Fail fast, and never retry: a retried script would look like a duplicate.
    return Redis.from_url(url, decode_responses=True, socket_timeout=0.25,
                          socket_connect_timeout=0.25, retry=Retry(NoBackoff(), 0))


def create_app(model_dir=None, redis_client=None, pepper=None, secret=None,
               session_factory=None, clock=time.time, audit_stream="audit:stream") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pepper = pepper or os.getenv("HMAC_PEPPER")
        if not app.state.pepper:
            raise RuntimeError("Set HMAC_PEPPER in .env")
        interval = os.getenv("PY_SWITCH_INTERVAL")  # experiment knob; unset means Python's default (5 ms)
        if interval:
            sys.setswitchinterval(float(interval))
        app.state.jwt_secret = secret or jwt_secret()
        app.state.token_minutes = 60
        app.state.audit_stream = audit_stream
        app.state.clock = clock  # tests replace it to control the rate-limit window
        factory = session_factory
        if factory is None:
            from app.db.session import SessionLocal  # imported late: needs the database settings
            factory = SessionLocal
        app.state.session_factory = factory
        app.state.model = ModelService(model_dir or os.getenv("MODEL_DIR", "artifacts/v1"),
                                       reasons_for=os.getenv("REASONS_FOR", "all"))
        app.state.redis = redis_client or make_redis(redis_url())
        app.state.velocity = VelocityStore(app.state.redis)
        yield

    app = FastAPI(title="SentinelPay", lifespan=lifespan)

    @app.middleware("http")
    async def start_timer(request: Request, call_next):
        request.state.started = time.perf_counter()
        return await call_next(request)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    for module in (score, auth, merchants, feedback, metrics):
        app.include_router(module.router)
    return app


app = create_app()
