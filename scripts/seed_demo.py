"""Create a demo shop with an admin, an analyst and an API key (printed once).

Usage: python -m scripts.seed_demo [--rate-limit 100000]
"""
import argparse
import secrets

from app.db.session import SessionLocal
from app.services import auth_service as svc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate-limit", type=int, default=50, help="requests per second allowed for this shop")
    rate_limit = ap.parse_args().rate_limit
    password = secrets.token_urlsafe(12)
    tag = secrets.token_hex(3)
    with SessionLocal() as db:
        merchant = svc.create_merchant(db, f"Demo Shop {tag}", rate_limit_rps=rate_limit)
        admin = svc.create_user(db, f"admin-{tag}@demo.example", password, "merchant_admin", merchant.id)
        analyst = svc.create_user(db, f"analyst-{tag}@demo.example", password, "analyst", merchant.id)
        _, key = svc.issue_api_key(db, merchant.id, "demo key")
    print(f"Merchant:  Demo Shop {tag}")
    print(f"Merchant id: {merchant.id}")
    print(f"Admin:     {admin.email}")
    print(f"Analyst:   {analyst.email}")
    print(f"Password:  {password}   (same for both)")
    print(f"API key:   {key}   (shown once)")


if __name__ == "__main__":
    main()
