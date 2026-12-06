from app.db.database import Base, engine


def init_db() -> dict:
    try:
        Base.metadata.create_all(bind=engine)
        return {"status": "initialized", "database": engine.dialect.name}
    except Exception as exc:
        return {"status": "unavailable", "detail": str(exc)}
