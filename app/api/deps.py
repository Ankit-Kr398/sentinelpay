import uuid
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPBearer

from app.core.security import decode_token

bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Principal:
    user_id: uuid.UUID
    merchant_id: uuid.UUID | None
    role: str


def get_session(request: Request):
    with request.app.state.session_factory() as session:
        yield session


def principal(request: Request, credentials=Depends(bearer)) -> Principal:
    unauthorized = HTTPException(401, "Invalid or expired token",
                                 headers={"WWW-Authenticate": "Bearer"})
    if credentials is None:
        raise unauthorized
    try:
        claims = decode_token(request.app.state.jwt_secret, credentials.credentials)
        merchant = claims.get("merchant_id")
        return Principal(uuid.UUID(claims["sub"]), uuid.UUID(merchant) if merchant else None,
                         claims["role"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise unauthorized


def require_role(*roles: str):
    def check(who: Principal = Depends(principal)) -> Principal:
        if who.role not in roles:
            raise HTTPException(403, "Your role cannot do this")
        return who
    return check
