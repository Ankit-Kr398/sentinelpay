import json
import logging
import time

from fastapi import APIRouter, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from redis.exceptions import RedisError

from app.core import metrics
from app.core.security import hash_api_key, pseudonymize
from app.schemas.transaction import ScoreRequest, ScoreResponse
from app.services import audit_service, auth_service
from app.services.ml_service import SAFE_VELOCITY

router = APIRouter()
log = logging.getLogger("sentinelpay")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

KEY_CACHE_TTL = 300  # seconds; revoking a key deletes its entry at once
BAD_KEY_TTL = 30     # unknown keys are remembered briefly so floods do not reach Postgres
RESPONSE_TTL = 600


def tenant_for(state, key_hash: str, cached: str | None, cache_ok: bool) -> dict | None:
    """Tenant config from the Redis cache, else from Postgres (and then cached)."""
    if cached == "invalid":
        return None
    if cached:
        return json.loads(cached)
    with state.session_factory() as db:
        tenant = auth_service.find_active_key(db, key_hash)
    if cache_ok:
        try:
            if tenant:
                state.redis.set(f"apikey:{key_hash}", json.dumps(tenant), ex=KEY_CACHE_TTL)
            else:
                state.redis.set(f"apikey:{key_hash}", "invalid", ex=BAD_KEY_TTL)
        except RedisError:
            pass
    return tenant


# A plain "def" endpoint runs in FastAPI's threadpool, so model inference
# never blocks the event loop.
@router.post("/api/v1/score", response_model=ScoreResponse)
def score(body: ScoreRequest, request: Request, api_key: str | None = Security(api_key_header)):
    if not api_key:
        raise HTTPException(401, "Missing X-API-Key header")
    state = request.app.state
    key_hash = hash_api_key(api_key)
    rate_key = f"rl:{key_hash}:{int(state.clock())}"
    prefix = f"idem:{key_hash}:{body.transaction_id}"

    # Redis round trip 1: key cache, rate-limit counter, stored response.
    redis_ok, cached, count, stored = True, None, 0, None
    try:
        pipe = state.redis.pipeline(transaction=False)
        pipe.get(f"apikey:{key_hash}")
        pipe.incr(rate_key)
        pipe.expire(rate_key, 2)
        pipe.get(f"{prefix}:resp")
        cached, count, _, stored = pipe.execute()
    except RedisError:
        log.warning("Redis unavailable; authenticating from Postgres, scoring degraded", exc_info=True)
        redis_ok = False
        metrics.REDIS_FALLBACK.inc()

    tenant = tenant_for(state, key_hash, cached, cache_ok=redis_ok)
    if tenant is None:
        raise HTTPException(401, "Invalid or revoked API key")
    if redis_ok and count > tenant["rate_limit_rps"]:
        metrics.RATE_LIMITED.inc()
        raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": "1"})
    if stored:
        metrics.IDEMPOTENT_REPLAYS.inc()
        return ScoreResponse.model_validate_json(stored)

    # Redis round trip 2: claim this transaction, read history, record it.
    degraded, velocity = not redis_ok, SAFE_VELOCITY
    user_ref = pseudonymize(body.user_id, state.pepper)
    device_ref = pseudonymize(body.device_id, state.pepper) if body.device_id else None
    if redis_ok:
        try:
            velocity = state.velocity.record_and_read(
                merchant_id=tenant["merchant_id"],
                user_ref=user_ref,
                tx_id=body.transaction_id,
                ts=body.timestamp,
                amount=body.amount,
                device_ref=device_ref,
                lock_key=f"{prefix}:lock",
            )
        except RedisError:
            log.warning("Redis failed during scoring; using safe defaults", exc_info=True)
            degraded, velocity = True, SAFE_VELOCITY
            metrics.REDIS_FALLBACK.inc()
        if velocity is None:
            raise HTTPException(409, "Transaction already received; retry shortly",
                                headers={"Retry-After": "1"})

    model_started = time.perf_counter()
    fraud_score, numbers, values = state.model.predict(body, velocity)
    decision = state.model.decide(fraud_score, tenant["block_fpr"], tenant["challenge_fpr"])
    reasons = state.model.reasons(numbers, values) if state.model.wants_reasons(decision) else []
    metrics.INFERENCE.observe(time.perf_counter() - model_started)
    features = state.model.feature_vector(values)
    response = ScoreResponse(
        transaction_id=body.transaction_id,
        fraud_score=fraud_score,
        decision=decision,
        top_reasons=reasons,
        model_version=state.model.version,
        processing_ms=round((time.perf_counter() - request.state.started) * 1000, 2),
        degraded=degraded,
    )
    metrics.REQUEST.observe(response.processing_ms / 1000)
    metrics.DECISIONS.labels(response.decision, tenant["merchant_id"]).inc()
    metrics.SCORE.observe(fraud_score)
    record = audit_service.build_record(merchant_id=tenant["merchant_id"], body=body, user_ref=user_ref,
                                        device_ref=device_ref, features=features, response=response)
    save_response_and_audit(state, prefix, response, record, store_response=not degraded)
    return response


def save_response_and_audit(state, prefix, response, record, store_response: bool) -> None:
    """One pipelined Redis call: the idempotent response and the audit record."""
    try:
        pipe = state.redis.pipeline(transaction=False)
        if store_response:
            pipe.set(f"{prefix}:resp", response.model_dump_json(), ex=RESPONSE_TTL)
        pipe.xadd(state.audit_stream, {"data": json.dumps(record)})
        pipe.execute()
    except RedisError:
        # Redis could not take the record, so write it to Postgres ourselves (slower, but not lost).
        log.warning("Could not queue the audit record; writing it directly", exc_info=True)
        metrics.REDIS_FALLBACK.inc()
        try:
            audit_service.insert_rows(state.session_factory, [audit_service.to_row(record)])
        except Exception:
            log.error("AUDIT RECORD LOST for transaction %s", record["external_tx_id"], exc_info=True)
