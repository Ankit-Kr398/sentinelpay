"""Database operations for merchants, users and API keys."""
import uuid

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.security import hash_password, new_api_key
from app.db.models import ApiKey, Merchant, User


def create_merchant(db: Session, name: str, block_fpr: float = 0.01, challenge_fpr: float = 0.05,
                    rate_limit_rps: int = 50) -> Merchant:
    merchant = Merchant(name=name, block_fpr=block_fpr, challenge_fpr=challenge_fpr,
                        rate_limit_rps=rate_limit_rps)
    db.add(merchant)
    db.commit()
    return merchant


def create_user(db: Session, email: str, password: str, role: str,
                merchant_id: uuid.UUID | None) -> User:
    user = User(email=email.strip().lower(), password_hash=hash_password(password),
                role=role, merchant_id=merchant_id)
    db.add(user)
    db.commit()
    return user


def issue_api_key(db: Session, merchant_id: uuid.UUID, label: str | None = None):
    """Return (row, plaintext key). The plaintext exists only in this return value."""
    key, prefix, key_hash = new_api_key()
    row = ApiKey(merchant_id=merchant_id, key_prefix=prefix, key_hash=key_hash, label=label)
    db.add(row)
    db.commit()
    return row, key


def find_active_key(db: Session, key_hash: str) -> dict | None:
    """Tenant config for a valid, non-revoked key (the source for the Redis cache)."""
    row = db.execute(
        select(ApiKey.id, ApiKey.merchant_id, Merchant.block_fpr, Merchant.challenge_fpr,
               Merchant.rate_limit_rps)
        .join(Merchant, Merchant.id == ApiKey.merchant_id)
        .where(ApiKey.key_hash == key_hash, ApiKey.revoked_at.is_(None))
    ).first()
    if row is None:
        return None
    # Approximate by design: written when the cache refreshes (every 5 min), not per request.
    db.execute(update(ApiKey).where(ApiKey.id == row.id).values(last_used_at=func.now()))
    db.commit()
    return {"api_key_id": str(row.id), "merchant_id": str(row.merchant_id),
            "block_fpr": row.block_fpr, "challenge_fpr": row.challenge_fpr,
            "rate_limit_rps": row.rate_limit_rps}


def revoke_key(db: Session, merchant_id: uuid.UUID, key_id: uuid.UUID) -> ApiKey | None:
    """Revoke one of THIS merchant's keys. None if it does not exist or is another merchant's."""
    row = db.scalar(select(ApiKey).where(ApiKey.id == key_id, ApiKey.merchant_id == merchant_id))
    if row is not None and row.revoked_at is None:
        row.revoked_at = func.now()
        db.commit()
    return row
