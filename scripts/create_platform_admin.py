"""Create the first platform admin.  Usage: python -m scripts.create_platform_admin you@example.com"""
import argparse
import getpass
import sys

from app.db.session import SessionLocal
from app.services import auth_service


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("email")
    email = ap.parse_args().email
    password = getpass.getpass("Password (min 10 characters, hidden): ")
    if len(password) < 10 or password != getpass.getpass("Repeat password: "):
        sys.exit("Passwords must match and be at least 10 characters.")
    with SessionLocal() as db:
        user = auth_service.create_user(db, email, password, "platform_admin", None)
    print(f"Created platform admin {user.email}")


if __name__ == "__main__":
    main()
