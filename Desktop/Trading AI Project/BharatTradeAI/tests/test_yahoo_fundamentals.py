from datetime import datetime, timezone

from app.services.market import yahoo_fundamentals


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _series(name, observations):
    return {
        "meta": {"type": [name]},
        name: [
            {
                "asOfDate": period,
                "reportedValue": {"raw": value},
                "currencyCode": "INR",
                "periodType": "12M" if name.startswith("annual") else "3M",
            }
            for period, value in observations
        ],
    }


def test_fundamentals_request_parses_statement_series_and_excludes_future_periods(monkeypatch):
    yahoo_fundamentals._cache.clear()
    payload = {
        "timeseries": {
            "result": [
                _series("annualOperatingRevenue", [
                    ("2024-03-31", 1000),
                    ("2025-03-31", 1200),
                    ("2027-03-31", 1500),
                ]),
                _series("annualNetIncome", [
                    ("2024-03-31", 100),
                    ("2025-03-31", 140),
                ]),
            ],
            "error": None,
        }
    }
    requests = []
    monkeypatch.setattr(
        yahoo_fundamentals.requests,
        "get",
        lambda url, **kwargs: (requests.append((url, kwargs)) or _Response(payload)),
    )

    result = yahoo_fundamentals.fetch_yahoo_fundamentals(
        "RELIANCE.NS",
        now=datetime(2026, 12, 9, tzinfo=timezone.utc),
    )

    assert result["status"] == "partial"
    assert result["series"]["annualOperatingRevenue"][-1]["as_of_date"] == "2025-03-31"
    assert result["series"]["annualNetIncome"][-1]["value"] == 140
    assert requests[0][1]["params"]["type"].split(",") == list(yahoo_fundamentals.FUNDAMENTAL_SERIES)


def test_fundamentals_request_returns_a_copy_from_cache(monkeypatch):
    yahoo_fundamentals._cache.clear()
    calls = []
    monkeypatch.setattr(
        yahoo_fundamentals.requests,
        "get",
        lambda *_args, **_kwargs: (calls.append(True) or _Response({"timeseries": {"result": [], "error": None}})),
    )
    now = datetime(2026, 12, 9, tzinfo=timezone.utc)

    first = yahoo_fundamentals.fetch_yahoo_fundamentals("TCS.NS", now=now)
    first["series"]["mutated"] = []
    second = yahoo_fundamentals.fetch_yahoo_fundamentals("TCS.NS", now=now)

    assert len(calls) == 1
    assert second["status"] == "no_data"
    assert "mutated" not in second["series"]
