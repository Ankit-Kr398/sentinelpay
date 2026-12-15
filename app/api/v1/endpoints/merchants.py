"""Admin routes: merchants, users and API keys."""
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import Principal, get_session, require_role
from app.db.models import ApiKey, Merchant
from app.schemas.auth import (ApiKeyCreate, ApiKeyCreated, ApiKeyOut, MerchantCreate,
                              MerchantOut, UserCreate, UserOut)
from app.services import auth_service as svc

router = APIRouter(prefix="/admin")
log = logging.getLogger("sentinelpay")


@router.post("/merchants", response_model=MerchantOut, status_code=201)
def create_merchant(body: MerchantCreate, request: Request,
                    _: Principal = Depends(require_role("platform_admin")),
                    db: Session = Depends(get_session)):
    allowed = sorted(request.app.state.model.thresholds)
    for value in (body.block_fpr, body.challenge_fpr):
        if value not in allowed:  # the score thresholds exist only for these operating points
            raise HTTPException(422, f"false-positive rate must be one of {allowed}")
    if body.block_fpr >= body.challenge_fpr:
        raise HTTPException(422, "block_fpr must be lower than challenge_fpr")
    return svc.create_merchant(db, body.name, body.block_fpr, body.challenge_fpr, body.rate_limit_rps)


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: UserCreate,
                who: Principal = Depends(require_role("platform_admin", "merchant_admin")),
                db: Session = Depends(get_session)):
    if who.role == "merchant_admin":
        if body.role != "analyst" or body.merchant_id not in (None, who.merchant_id):
            raise HTTPException(403, "Merchant admins can only add analysts to their own merchant")
        merchant_id = who.merchant_id
    else:
        if body.merchant_id is None:
            raise HTTPException(422, "merchant_id is required")
        if db.get(Merchant, body.merchant_id) is None:
            raise HTTPException(404, "Merchant not found")
        merchant_id = body.merchant_id
    try:
        return svc.create_user(db, body.email, body.password, body.role, merchant_id)
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "That email is already registered")


@router.post("/api-keys", response_model=ApiKeyCreated, status_code=201)
def create_api_key(body: ApiKeyCreate, who: Principal = Depends(require_role("merchant_admin")),
                   db: Session = Depends(get_session)):
    row, key = svc.issue_api_key(db, who.merchant_id, body.label)
    return ApiKeyCreated(**ApiKeyOut.model_validate(row, from_attributes=True).model_dump(), key=key)


@router.get("/api-keys", response_model=list[ApiKeyOut])
def list_api_keys(who: Principal = Depends(require_role("merchant_admin")),
                  db: Session = Depends(get_session)):
    rows = db.scalars(select(ApiKey).where(ApiKey.merchant_id == who.merchant_id)
                      .order_by(ApiKey.created_at.desc()))
    return [ApiKeyOut.model_validate(r, from_attributes=True) for r in rows]


@router.delete("/api-keys/{key_id}", status_code=204)
def revoke_api_key(key_id: uuid.UUID, request: Request,
                   who: Principal = Depends(require_role("merchant_admin")),
                   db: Session = Depends(get_session)):
    row = svc.revoke_key(db, who.merchant_id, key_id)
    if row is None:
        raise HTTPException(404, "API key not found")
    try:  # without this, the key would keep working until its 5-minute cache entry expires
        request.app.state.redis.delete(f"apikey:{row.key_hash}")
    except RedisError:
        log.error("Revoked in the database but could not clear the cache", exc_info=True)
        raise HTTPException(503, "Key revoked, but the cache could not be cleared. Retry this call.")
    return Response(status_code=204)
