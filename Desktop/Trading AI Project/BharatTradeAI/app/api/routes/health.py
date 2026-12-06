from fastapi import APIRouter
from sqlalchemy import text

from app.core.redis_client import check_redis
from app.db.database import SessionLocal, database_backend
from config.settings import settings

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": settings.app_name,
        "environment": settings.environment,
    }


@router.get("/ready")
def readiness_check() -> dict:
    db_status = {"status": "pending", "detail": "not checked"}
    redis_status = {"status": "pending", "detail": "not checked"}

    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        db_status = {
            "status": "connected",
            "detail": f"{database_backend} connection successful",
        }
    except Exception as exc:  # pragma: no cover
        db_status = {"status": "unavailable", "detail": str(exc)}

    redis_status = check_redis()

    if db_status["status"] == "connected" and redis_status["status"] == "connected":
        overall = "ready"
    elif db_status["status"] in {"unavailable", "error"} or redis_status["status"] in {
        "unavailable",
        "error",
    }:
        overall = "degraded"
    else:
        overall = "starting"

    return {
        "status": overall,
        "checks": {
            "database": db_status,
            "redis": redis_status,
            "market_data": {
                "status": "not_checked",
                "detail": "External market providers are checked by feature requests, not by readiness probes.",
            },
        },
    }
