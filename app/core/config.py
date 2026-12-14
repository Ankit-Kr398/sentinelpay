"""Settings read from environment variables (and .env for local development)."""
import os

from dotenv import load_dotenv
from sqlalchemy import URL

load_dotenv()


def database_url() -> URL:
    # URL.create escapes special characters in the password.
    return URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRES_PORT", "5433")),
        database=os.environ["POSTGRES_DB"],
    )
