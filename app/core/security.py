"""Hashing, API keys and JWTs."""
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

_hasher = PasswordHasher()
# Verified when the email is unknown, so "no such user" takes as long as "wrong password".
DUMMY_HASH = _hasher.hash("not-a-real-password")


def pseudonymize(value: str, pepper: str) -> str:
    """HMAC-SHA256: raw user and device IDs never reach Redis or Postgres."""
    return hmac.new(pepper.encode(), value.encode(), hashlib.sha256).hexdigest()


def hash_password(password: str) -> str:
    """Argon2: passwords are low-entropy, so the hash must be slow."""
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def hash_api_key(key: str) -> str:
    """SHA-256 is fine here: the key is 256 random bits, so there is nothing to brute-force."""
    return hashlib.sha256(key.encode()).hexdigest()


def new_api_key() -> tuple[str, str, str]:
    """Return (key, prefix, hash). The key is shown once and never stored."""
    key = "sk_live_" + secrets.token_urlsafe(32)
    return key, key[:12], hash_api_key(key)


def create_token(secret: str, user_id, merchant_id, role: str, minutes: int = 60) -> str:
    now = datetime.now(timezone.utc)
    claims = {
        "sub": str(user_id),
        "merchant_id": str(merchant_id) if merchant_id else None,
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=minutes),
    }
    return jwt.encode(claims, secret, algorithm="HS256")


def decode_token(secret: str, token: str) -> dict:
    """Raises jwt.PyJWTError if the signature is wrong or the token expired."""
    return jwt.decode(token, secret, algorithms=["HS256"], options={"require": ["exp", "sub"]})
