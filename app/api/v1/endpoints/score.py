import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from redis.exceptions import RedisError

from app.core.merchant import MerchantContext, current_merchant
from app.core.security import pseudonymize
from app.schemas.transaction import ScoreRequest, ScoreResponse
from app.services.ml_service import SAFE_VELOCITY

router = APIRouter()
log = logging.getLogger("sentinelpay")
RESPONSE_TTL = 600


# A plain "def" endpoint runs in FastAPI's threadpool, so model inference
# never blocks the event loop.
@router.post("/api/v1/score", response_model=ScoreResponse)
def score(body: ScoreRequest, request: Request,
          merchant: MerchantContext = Depends(current_merchant)):
    state = request.app.state
    prefix = f"idem:{merchant.id}:{body.transaction_id}"
    degraded, velocity = False, SAFE_VELOCITY
    try:
        # Round trip 1: was this already answered?
        stored = state.redis.get(f"{prefix}:resp")
        if stored:
            return ScoreResponse.model_validate_json(stored)
        # Round trip 2: claim, read the history, record this event.
        device = pseudonymize(body.device_id, state.pepper) if body.device_id else None
        velocity = state.velocity.record_and_read(
            merchant_id=merchant.id,
            user_ref=pseudonymize(body.user_id, state.pepper),
            tx_id=body.transaction_id,
            ts=body.timestamp,
            amount=body.amount,
            device_ref=device,
            lock_key=f"{prefix}:lock",
        )
    except RedisError:
        log.warning("Redis unavailable; scoring with safe defaults", exc_info=True)
        degraded, velocity = True, SAFE_VELOCITY

    if velocity is None:
        raise HTTPException(409, "Transaction already received; retry shortly",
                            headers={"Retry-After": "1"})

    fraud_score, reasons = state.model.score(body, velocity)
    response = ScoreResponse(
        transaction_id=body.transaction_id,
        fraud_score=fraud_score,
        decision=state.model.decide(fraud_score, merchant.block_fpr, merchant.challenge_fpr),
        top_reasons=reasons,
        model_version=state.model.version,
        processing_ms=round((time.perf_counter() - request.state.started) * 1000, 2),
        degraded=degraded,
    )
    if not degraded:
        try:
            state.redis.set(f"{prefix}:resp", response.model_dump_json(), ex=RESPONSE_TTL)
        except RedisError:
            log.warning("Could not store the idempotent response", exc_info=True)
    return response
