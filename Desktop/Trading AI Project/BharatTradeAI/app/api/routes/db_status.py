from fastapi import APIRouter
from sqlalchemy import text

from app.db.database import SessionLocal, database_backend

router = APIRouter(prefix="/api/v1", tags=["database"])


@router.get("/db-status")
def db_status() -> dict:
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return {"status": "connected", "database": database_backend}
    except Exception as exc:  # pragma: no cover
        return {"status": "error", "database": database_backend, "detail": str(exc)}
