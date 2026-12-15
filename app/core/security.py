import hashlib
import hmac


def pseudonymize(value: str, pepper: str) -> str:
    """HMAC-SHA256: raw user and device IDs never reach Redis or Postgres."""
    return hmac.new(pepper.encode(), value.encode(), hashlib.sha256).hexdigest()
