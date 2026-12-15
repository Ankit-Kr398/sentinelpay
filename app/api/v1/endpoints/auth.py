from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_session
from app.core.security import DUMMY_HASH, create_token, verify_password
from app.db.models import User
from app.schemas.auth import LoginRequest, TokenResponse

router = APIRouter()


@router.post("/auth/login", response_model=TokenResponse)
def login(body: LoginRequest, request: Request, db: Session = Depends(get_session)):
    user = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    # Always run one password check, so timing does not reveal which emails exist.
    password_ok = verify_password(body.password, user.password_hash if user else DUMMY_HASH)
    if user is None or not password_ok:
        raise HTTPException(401, "Invalid email or password")
    token = create_token(request.app.state.jwt_secret, user.id, user.merchant_id, user.role,
                         minutes=request.app.state.token_minutes)
    return TokenResponse(access_token=token)
