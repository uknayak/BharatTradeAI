"""NSE equity master catalog used to resolve and browse supported stocks."""

from __future__ import annotations

import csv
import io
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

import requests
from sqlalchemy.exc import SQLAlchemyError

from app.db.database import Base, SessionLocal, engine
from app.db.models import MarketInstrument

logger = logging.getLogger(__name__)

NSE_EQUITY_MASTER_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
CATALOG_TTL_SECONDS = 6 * 60 * 60
REQUEST_TIMEOUT_SECONDS = 20
MINIMUM_EXPECTED_EQUITIES = 1000

_catalog_lock = threading.Lock()
_catalog_cache: tuple[float, list[dict[str, str]], dict[str, Any]] | None = None


class InstrumentCatalogUnavailable(RuntimeError):
    """Raised when neither a fresh nor a cached NSE equity master is available."""


def _parse_nse_equity_master(content: str) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise ValueError("The NSE equity master has no CSV header.")

    fields = {field.strip().upper(): field for field in reader.fieldnames}
    symbol_field = fields.get("SYMBOL")
    name_field = fields.get("NAME OF COMPANY")
    series_field = fields.get("SERIES")
    if not symbol_field or not name_field or not series_field:
        raise ValueError("The NSE equity master is missing required columns.")

    instruments: dict[str, dict[str, str]] = {}
    for row in reader:
        symbol = (row.get(symbol_field) or "").strip().upper()
        name = (row.get(name_field) or "").strip()
        series = (row.get(series_field) or "").strip().upper()
        if not symbol or not name or series != "EQ":
            continue
        if any(character.isspace() for character in symbol):
            continue
        instruments[symbol] = {
            "symbol": symbol,
            "name": name,
            "exchange": "NSE",
            "type": "EQUITY",
            "yahoo_symbol": f"{symbol}.NS",
        }

    if not instruments:
        raise ValueError("The NSE equity master contained no EQ-series shares.")
    return sorted(instruments.values(), key=lambda item: (item["symbol"], item["name"]))


def _download_nse_equity_master() -> list[dict[str, str]]:
    response = requests.get(
        NSE_EQUITY_MASTER_URL,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    instruments = _parse_nse_equity_master(response.content.decode("utf-8-sig"))
    if len(instruments) < MINIMUM_EXPECTED_EQUITIES:
        raise ValueError(
            f"The NSE equity master returned only {len(instruments)} EQ-series shares; "
            "the catalog refresh was rejected."
        )
    return instruments


def _persist_nse_equities(instruments: list[dict[str, str]]) -> tuple[int, str | None]:
    try:
        Base.metadata.create_all(bind=engine, tables=[MarketInstrument.__table__])
        db = SessionLocal()
        try:
            symbols = [instrument["symbol"] for instrument in instruments]
            existing: list[MarketInstrument] = []
            for start in range(0, len(symbols), 500):
                existing.extend(
                    db.query(MarketInstrument)
                    .filter(MarketInstrument.symbol.in_(symbols[start:start + 500]))
                    .all()
                )
            by_symbol = {row.symbol.upper(): row for row in existing}
            added = 0
            exchange_conflicts: list[str] = []
            for instrument in instruments:
                row = by_symbol.get(instrument["symbol"])
                if row is None:
                    row = MarketInstrument(
                        symbol=instrument["symbol"],
                        exchange="NSE",
                        instrument_type="stock",
                        is_active=True,
                    )
                    db.add(row)
                    added += 1
                elif (row.exchange or "").upper() == "NSE":
                    row.instrument_type = "stock"
                    row.is_active = True
                else:
                    exchange_conflicts.append(instrument["symbol"])
            db.commit()
            warning = None
            if exchange_conflicts:
                warning = (
                    f"{len(exchange_conflicts)} NSE symbols already exist as BSE rows in the "
                    "single-exchange instrument table and were not duplicated."
                )
            return added, warning
        except SQLAlchemyError:
            db.rollback()
            raise
        finally:
            db.close()
    except SQLAlchemyError as exc:
        logger.exception("Could not persist the refreshed NSE equity catalog.")
        return 0, f"Catalog is available for lookup, but database registration failed: {exc}"


def get_nse_equity_catalog(*, force_refresh: bool = False) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Return a cached NSE EQ-series catalog, refreshing it at most every six hours."""
    global _catalog_cache

    with _catalog_lock:
        now = time.monotonic()
        if (
            not force_refresh
            and _catalog_cache is not None
            and now - _catalog_cache[0] < CATALOG_TTL_SECONDS
        ):
            return list(_catalog_cache[1]), dict(_catalog_cache[2])

        try:
            instruments = _download_nse_equity_master()
        except (requests.RequestException, UnicodeDecodeError, ValueError) as exc:
            if _catalog_cache is not None:
                logger.warning("NSE master refresh failed; serving the cached catalog: %s", exc)
                metadata = dict(_catalog_cache[2])
                metadata.update(
                    {
                        "freshness": "stale",
                        "warning": f"NSE master refresh failed; showing the previous catalog. {exc}",
                    }
                )
                return list(_catalog_cache[1]), metadata
            raise InstrumentCatalogUnavailable(
                f"The NSE equity catalog is unavailable: {exc}"
            ) from exc

        added, persistence_warning = _persist_nse_equities(instruments)
        metadata = {
            "source": "NSE",
            "sourceUrl": NSE_EQUITY_MASTER_URL,
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "freshness": "fresh",
            "total": len(instruments),
            "addedToDatabase": added,
            "persistenceWarning": persistence_warning,
        }
        _catalog_cache = (time.monotonic(), instruments, metadata)
        return list(instruments), dict(metadata)


def search_nse_equities(query: str = "", *, limit: int = 20, offset: int = 0) -> dict[str, Any]:
    """Search the current NSE catalog by symbol or company name and return a page."""
    instruments, metadata = get_nse_equity_catalog()
    normalized = query.strip().casefold()
    matches = [
        instrument for instrument in instruments
        if not normalized
        or normalized in instrument["symbol"].casefold()
        or normalized in instrument["name"].casefold()
    ]
    return {
        **metadata,
        "status": "ready" if matches else "no_data",
        "query": query.strip(),
        "offset": offset,
        "limit": limit,
        "total": len(matches),
        "instruments": matches[offset:offset + limit],
    }


def resolve_nse_equity(symbol: str) -> dict[str, str] | None:
    normalized = symbol.strip().upper()
    if not normalized:
        return None
    instruments, _ = get_nse_equity_catalog()
    return next(
        (instrument for instrument in instruments if instrument["symbol"] == normalized),
        None,
    )


def yahoo_symbol_for_equity(symbol: str, exchange: str) -> str:
    """Build the provider ticker for a listed NSE/BSE equity."""
    normalized_symbol = symbol.strip().upper()
    normalized_exchange = exchange.strip().upper()
    if normalized_exchange not in {"NSE", "BSE"}:
        raise ValueError("Exchange must be NSE or BSE.")
    suffix = "NS" if normalized_exchange == "NSE" else "BO"
    return f"{normalized_symbol}.{suffix}"
