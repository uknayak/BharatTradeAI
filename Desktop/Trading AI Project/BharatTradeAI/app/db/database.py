import logging

from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import StaticPool

from config.settings import settings

logger = logging.getLogger(__name__)


def _build_engine():
    primary_url = settings.database_url
    try:
        engine = create_engine(primary_url, pool_pre_ping=True)
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return engine
    except Exception as exc:
        if settings.environment.strip().casefold() in {"prod", "production"}:
            raise RuntimeError(
                "The configured production database is unavailable; refusing SQLite fallback."
            ) from exc
        logger.warning(
            "Could not connect to the configured database; using the local SQLite "
            "development fallback.",
            exc_info=True,
        )
        fallback_url = "sqlite:///./bharattradeai.db"
        return create_engine(
            fallback_url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )


engine = _build_engine()
database_backend = engine.dialect.name
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
