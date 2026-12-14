from alembic import context
from sqlalchemy import create_engine

from app.core.config import database_url
from app.db.models import Base

engine = create_engine(database_url())
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()
