import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from fastapi import FastAPI

from app.api.routes.broker import router as broker_router
from app.api.routes.ai_stock_picks import router as ai_stock_picks_router
from app.api.routes.db_status import router as db_status_router
from app.api.routes.health import router as health_router
from app.api.routes.market import router as market_router
from app.api.routes.news import router as news_router
from app.api.routes.stocks import router as stocks_router
from app.api.routes.stock_analyst import router as stock_analyst_router
from app.api.routes.trading_alerts import router as trading_alerts_router
from app.db.init_db import init_db
from app.services.market.historical_data import daily_history_sync_is_stale, sync_daily_history
from config.settings import settings, validate_production_configuration
from app.db.database import SessionLocal
from app.services.trading_alerts import is_trading_day, next_scheduled_at, run_daily_alerts

logger = logging.getLogger(__name__)
MARKET_TIMEZONE = ZoneInfo("Asia/Kolkata")
HISTORY_SYNC_TIME = time(hour=16, minute=15)


def _next_history_sync(now: datetime) -> datetime:
    target = datetime.combine(now.date(), HISTORY_SYNC_TIME, tzinfo=MARKET_TIMEZONE)
    if target <= now:
        target += timedelta(days=1)
    while target.weekday() >= 5:
        target += timedelta(days=1)
    return target


async def _market_history_scheduler() -> None:
    try:
        if await asyncio.to_thread(daily_history_sync_is_stale):
            result = await asyncio.to_thread(sync_daily_history)
            if result["warnings"]:
                logger.warning(
                    "Startup Yahoo market history sync completed with warnings: %s",
                    "; ".join(result["warnings"]),
                )
    except Exception:
        logger.exception("Startup Yahoo daily market history sync failed.")

    while True:
        now = datetime.now(MARKET_TIMEZONE)
        target = _next_history_sync(now)
        await asyncio.sleep((target - now).total_seconds())
        try:
            result = await asyncio.to_thread(sync_daily_history)
            if result["warnings"]:
                logger.warning(
                    "Scheduled Yahoo market history sync completed with warnings: %s",
                    "; ".join(result["warnings"]),
                )
        except Exception:
            logger.exception("Scheduled Yahoo daily market history sync failed.")


async def _trading_alerts_scheduler() -> None:
    while True:
        target = next_scheduled_at()
        await asyncio.sleep(max(1, (target - datetime.now(MARKET_TIMEZONE)).total_seconds()))
        if not is_trading_day(target.date()):
            continue
        try:
            with SessionLocal() as db:
                await asyncio.to_thread(run_daily_alerts, db)
        except Exception:
            logger.exception("Scheduled trading alerts execution failed.")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    validate_production_configuration()
    database_status = init_db()
    if database_status["status"] != "initialized":
        raise RuntimeError(
            "Application startup failed because database initialization did not complete."
        )
    task = asyncio.create_task(_market_history_scheduler())
    alerts_task = asyncio.create_task(_trading_alerts_scheduler())
    try:
        yield
    finally:
        task.cancel()
        alerts_task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        try:
            await alerts_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title=settings.app_name,
    description="Indian market intelligence and alert platform",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(db_status_router)
app.include_router(broker_router)
app.include_router(ai_stock_picks_router)
app.include_router(news_router)
app.include_router(market_router)
app.include_router(stocks_router)
app.include_router(stock_analyst_router)
app.include_router(trading_alerts_router)


@app.get("/")
def root() -> dict:
    return {
        "message": "Welcome to BharatTradeAI",
        "status": "running",
    }
