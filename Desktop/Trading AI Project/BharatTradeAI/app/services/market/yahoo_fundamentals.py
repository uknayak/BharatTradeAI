"""Best-effort current company statements from Yahoo Finance timeseries."""

import logging
import math
import threading
import time
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

YAHOO_FUNDAMENTALS_URL = (
    "https://query1.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries"
)
FUNDAMENTAL_SERIES = (
    "annualOperatingRevenue",
    "annualNetIncome",
    "annualEBIT",
    "annualOperatingIncome",
    "annualStockholdersEquity",
    "annualTotalDebt",
    "annualOperatingCashFlow",
    "quarterlyOperatingRevenue",
    "quarterlyNetIncome",
    "quarterlyEBIT",
    "quarterlyOperatingIncome",
    "quarterlyStockholdersEquity",
    "quarterlyTotalDebt",
)
CACHE_TTL_SECONDS = 6 * 60 * 60
REQUEST_TIMEOUT_SECONDS = 12
_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_cache_lock = threading.Lock()


def _series_records(result: Any, cutoff: date) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {}
    if not isinstance(result, list):
        return records
    for item in result:
        if not isinstance(item, dict):
            continue
        metadata = item.get("meta")
        series_types = metadata.get("type") if isinstance(metadata, dict) else None
        series_name = series_types[0] if isinstance(series_types, list) and series_types else None
        values = item.get(series_name) if isinstance(series_name, str) else None
        if not isinstance(values, list):
            continue
        parsed: list[dict[str, Any]] = []
        for value in values:
            if not isinstance(value, dict):
                continue
            as_of_date = value.get("asOfDate")
            reported = value.get("reportedValue")
            raw = reported.get("raw") if isinstance(reported, dict) else None
            if (
                not isinstance(as_of_date, str)
                or not isinstance(raw, (int, float))
                or not math.isfinite(float(raw))
            ):
                continue
            try:
                parsed_date = date.fromisoformat(as_of_date)
            except ValueError:
                continue
            if parsed_date > cutoff:
                continue
            parsed.append(
                {
                    "as_of_date": as_of_date,
                    "value": float(raw),
                    "currency": value.get("currencyCode"),
                    "period_type": value.get("periodType"),
                }
            )
        if parsed:
            records[series_name] = sorted(parsed, key=lambda row: row["as_of_date"])
    return records


def fetch_yahoo_fundamentals(
    yahoo_symbol: str,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fetch bounded annual and quarterly statement series; never infer missing values."""
    normalized_symbol = yahoo_symbol.strip().upper()
    if not normalized_symbol:
        raise ValueError("A Yahoo Finance symbol is required.")
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    current_time = current_time.astimezone(timezone.utc)
    market_cutoff = current_time.date()

    with _cache_lock:
        cached = _cache.get(normalized_symbol)
        if cached and time.monotonic() - cached[0] < CACHE_TTL_SECONDS:
            return deepcopy(cached[1])

    period_end = int((current_time + timedelta(days=1)).timestamp())
    period_start = int((current_time - timedelta(days=8 * 366)).timestamp())
    url = f"{YAHOO_FUNDAMENTALS_URL}/{quote(normalized_symbol, safe='')}"
    response = requests.get(
        url,
        params={
            "type": ",".join(FUNDAMENTAL_SERIES),
            "period1": period_start,
            "period2": period_end,
        },
        headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    timeseries = payload.get("timeseries") if isinstance(payload, dict) else None
    if not isinstance(timeseries, dict) or timeseries.get("error"):
        raise ValueError(f"Yahoo Finance returned no financial statement data for {normalized_symbol}.")
    series = _series_records(timeseries.get("result"), market_cutoff)
    required = (
        "annualOperatingRevenue",
        "annualNetIncome",
        "annualStockholdersEquity",
        "annualTotalDebt",
        "annualOperatingCashFlow",
    )
    complete = all(series.get(name) for name in required)
    result = {
        "status": "ready" if complete else "partial" if series else "no_data",
        "provider": "Yahoo Finance fundamentals timeseries",
        "symbol": normalized_symbol,
        "retrieved_at": current_time.isoformat(),
        "as_of_date": market_cutoff.isoformat(),
        "series": series,
        "missing_series": [name for name in required if not series.get(name)],
        "message": None if complete else (
            "Some annual statement series are unavailable from Yahoo Finance for this symbol."
            if series else "Yahoo Finance returned no usable financial statement observations."
        ),
    }
    with _cache_lock:
        _cache[normalized_symbol] = (time.monotonic(), deepcopy(result))
    logger.info(
        "Yahoo fundamentals fetched symbol=%s status=%s series=%d missing=%s",
        normalized_symbol,
        result["status"],
        len(series),
        ",".join(result["missing_series"]),
    )
    return result
