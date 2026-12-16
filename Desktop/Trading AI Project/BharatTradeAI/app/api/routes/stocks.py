from fastapi import APIRouter, HTTPException
from fastapi import Query
import requests

from app.services.market.historical_data import (
    SyncCooldownError,
    SyncInProgressError,
    get_daily_history,
    get_intraday_history,
    sync_daily_history_for_symbol,
    sync_daily_history,
)
from app.services.market.live_quotes import fetch_live_quotes

router = APIRouter(prefix="/api/v1/stocks", tags=["stocks"])


@router.get("/live")
def live_stock_quotes() -> dict:
    response = fetch_live_quotes()
    if response["status"] == "error":
        raise HTTPException(status_code=502, detail=response["message"])
    return response


@router.get("/catalog")
def stock_catalog(
    query: str = Query(default="", max_length=100),
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict:
    """Search the current official NSE EQ-series catalog without bulk quote polling."""
    from app.services.market.instrument_catalog import (
        InstrumentCatalogUnavailable,
        search_nse_equities,
    )

    try:
        return search_nse_equities(query, limit=limit, offset=offset)
    except InstrumentCatalogUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/quote/{symbol}")
def live_stock_quote(symbol: str) -> dict:
    """Fetch one NSE quote on demand for symbols outside the default watchlist."""
    from app.services.market.live_quotes import UnknownNSEEquity, fetch_nse_equity_quote

    try:
        return fetch_nse_equity_quote(symbol)
    except UnknownNSEEquity as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Yahoo Finance could not return a quote for {symbol.upper()}: {exc}",
        ) from exc


@router.get("/history/{symbol}")
def daily_stock_history(symbol: str, limit: int = Query(default=100, ge=1, le=500)) -> dict:
    try:
        return get_daily_history(symbol, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/intraday/{symbol}")
def intraday_stock_history(
    symbol: str,
    interval: str = Query(default="5m", pattern="^(1m|5m|15m)$"),
) -> dict:
    try:
        return get_intraday_history(symbol, interval=interval)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Yahoo Finance intraday data is currently unavailable.") from exc


@router.post("/history/sync")
def sync_stock_history() -> dict:
    try:
        result = sync_daily_history(manual=True)
    except SyncCooldownError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except SyncInProgressError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if result["status"] == "error":
        details = "; ".join(result["warnings"])
        raise HTTPException(
            status_code=502,
            detail=details or "Yahoo Finance history sync failed without returning market data.",
        )
    return result


@router.post("/history/{symbol}/sync")
def sync_one_stock_history(symbol: str) -> dict:
    try:
        result = sync_daily_history_for_symbol(symbol, manual=True)
    except SyncCooldownError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except SyncInProgressError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if result["status"] == "error":
        details = "; ".join(result["warnings"])
        raise HTTPException(
            status_code=502,
            detail=details or f"Yahoo Finance history sync failed for {symbol.upper()}.",
        )
    return result
