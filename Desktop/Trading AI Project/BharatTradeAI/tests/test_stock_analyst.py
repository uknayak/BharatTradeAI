from datetime import datetime, timedelta, timezone

import requests
from fastapi.testclient import TestClient

from app.db.models import MarketInstrument
from app.main import app
from app.services.ai_picks import stock_analyst


def _daily_chart_result():
    start = datetime.now(timezone.utc).replace(hour=9, minute=15, second=0, microsecond=0) - timedelta(days=240)
    timestamps = [int((start + timedelta(days=index)).timestamp()) for index in range(240)]
    closes = [100 + index * 0.2 for index in range(240)]
    return {
        "timestamp": timestamps,
        "meta": {"epsTrailingTwelveMonths": 5, "bookValue": 30},
        "indicators": {
            "quote": [{
                "open": [value - 0.1 for value in closes],
                "high": [value + 1 for value in closes],
                "low": [value - 1 for value in closes],
                "close": closes,
                "volume": [1000 + index for index in range(240)],
            }]
        },
    }


def _empty_fundamental_response():
    return {
        "status": "no_data",
        "provider": "Yahoo Finance fundamentals timeseries",
        "retrieved_at": None,
        "series": {},
        "missing_series": [],
        "message": "No financial statements in this test.",
    }


def test_analyze_stock_returns_grounded_technical_and_strategy_results(monkeypatch):
    instrument = {
        "symbol": "RELIANCE",
        "name": "Reliance Industries",
        "exchange": "NSE",
        "type": "EQUITY",
        "yahoo_symbol": "RELIANCE.NS",
    }
    chart = _daily_chart_result()
    answer_calls = []
    monkeypatch.setattr(stock_analyst, "_resolve_instrument", lambda *_: instrument)
    monkeypatch.setattr(
        stock_analyst,
        "_fetch_quote",
        lambda *_args, **_kwargs: {
            "lastPrice": 150.0,
            "changePct": 1.2,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "timestampStatus": "fresh",
        },
    )
    monkeypatch.setattr(stock_analyst, "_fetch_chart_result", lambda *_args, **_kwargs: chart)
    monkeypatch.setattr(stock_analyst, "fetch_yahoo_fundamentals", lambda *_args, **_kwargs: _empty_fundamental_response())
    monkeypatch.setattr(stock_analyst, "_company_news", lambda *_: {
        "status": "no_data",
        "lookback_days": 7,
        "article_count": 0,
        "analyzed_article_count": 0,
        "sentiment_label": "unavailable",
        "sentiment_score": None,
        "sentiment_model": "ProsusAI/finbert",
        "articles": [],
        "message": "No stored articles.",
    })
    monkeypatch.setattr(stock_analyst, "get_stock_direction_prediction", lambda _: {
        "status": "not_trained",
        "validation_status": "not_trained",
        "message": "No validated model is stored.",
    })

    def grounded_answer(**kwargs):
        answer_calls.append(kwargs)
        return {
            "status": "ready",
            "provider": "Ollama",
            "model": "gemma3",
            "answer": "Daily price history shows a rising trend.",
            "evidence_ids": ["trend"],
        }

    monkeypatch.setattr(stock_analyst, "_grounded_chat_answer", grounded_answer)

    response = stock_analyst.analyze_stock(
        symbol="RELIANCE",
        exchange="NSE",
        strategy="swing",
        question="Explain the trend simply.",
        conversation=[{"role": "user", "content": "What is RSI?"}],
    )

    assert response["instrument"]["symbol"] == "RELIANCE"
    assert response["stock_overview"]["current_price"] == 150
    assert response["technical_analysis"]["daily_candle_count"] == 240
    assert response["technical_analysis"]["indicators"]["sma"]["200"] is not None
    assert response["historical_data"]["daily_bars_available"] == 240
    assert response["historical_data"]["recent_daily_ohlcv"][-1]["close"] == chart["indicators"]["quote"][0]["close"][-1]
    assert {item["strategy"] for item in response["strategy_comparison"]} == set(stock_analyst.STRATEGIES)
    assert response["prediction"]["bullish_probability"] is None
    assert response["prediction"]["sideways_probability"] is None
    assert response["prediction"]["model_status"] == "not_trained"
    assert response["prediction"]["message"] == "No validated model is stored."
    assert response["final_decision"]["label"] in {"BUY", "HOLD", "AVOID"}
    assert response["strategy"]["technical_reference_plan"]["type"].startswith("ATR-based")
    assert response["analysis_log"]["stages"][-1]["stage"] == "gemma_evidence_selection"
    assert answer_calls[0]["question"] == "Explain the trend simply."
    assert answer_calls[0]["conversation"][0]["content"] == "What is RSI?"


def test_long_term_recommendation_is_not_rated_without_statement_fundamentals(monkeypatch):
    assessment = stock_analyst._strategy_assessment(
        "long_term",
        100.0,
        {"indicators": {"atr_14": 2, "intraday_atr_14": None, "support_20": 95}, "signals": [], "status": "ready"},
        {"status": "partial"},
        None,
    )

    assert assessment["recommendation"] == "NOT RATED"
    assert assessment["suitability"] == "insufficient_fundamental_evidence"


def test_fundamental_statements_enable_equity_and_long_term_assessments():
    statement_data = {
        "status": "ready",
        "provider": "Yahoo Finance fundamentals timeseries",
        "retrieved_at": "2026-12-09T10:00:00+00:00",
        "series": {
            "annualOperatingRevenue": [
                {"as_of_date": "2024-03-31", "value": 1000},
                {"as_of_date": "2025-03-31", "value": 1200},
            ],
            "annualNetIncome": [
                {"as_of_date": "2024-03-31", "value": 100},
                {"as_of_date": "2025-03-31", "value": 140},
            ],
            "annualStockholdersEquity": [
                {"as_of_date": "2024-03-31", "value": 600},
                {"as_of_date": "2025-03-31", "value": 700},
            ],
            "annualTotalDebt": [
                {"as_of_date": "2024-03-31", "value": 120},
                {"as_of_date": "2025-03-31", "value": 100},
            ],
            "annualEBIT": [
                {"as_of_date": "2024-03-31", "value": 150},
                {"as_of_date": "2025-03-31", "value": 180},
            ],
            "annualOperatingCashFlow": [
                {"as_of_date": "2024-03-31", "value": 120},
                {"as_of_date": "2025-03-31", "value": 160},
            ],
            "quarterlyOperatingRevenue": [
                {"as_of_date": "2025-06-30", "value": 300},
                {"as_of_date": "2025-09-30", "value": 330},
            ],
            "quarterlyNetIncome": [
                {"as_of_date": "2025-06-30", "value": 30},
                {"as_of_date": "2025-09-30", "value": 40},
            ],
            "quarterlyEBIT": [],
            "quarterlyStockholdersEquity": [],
            "quarterlyTotalDebt": [],
        },
    }

    fundamentals = stock_analyst._fundamental_analysis(
        {
            "epsTrailingTwelveMonths": 5,
            "bookValue": 40,
            "marketCap": 2000,
        },
        100,
        statement_data,
    )
    technical = {
        "indicators": {"atr_14": 2, "intraday_atr_14": None, "support_20": 95},
        "signals": [],
        "status": "ready",
    }
    prediction = {
        "forecasts": {
            "30d": {
                "status": "ready",
                "upward_probability": 0.7,
                "expected_price": 110,
                "expected_price_range": {"low": 105, "high": 115},
            }
        }
    }

    equity = stock_analyst._strategy_assessment("equity", 100, technical, fundamentals, prediction)
    equity_without_forecast = stock_analyst._strategy_assessment("equity", 100, technical, fundamentals, None)
    long_term = stock_analyst._strategy_assessment("long_term", 100, technical, fundamentals, prediction)

    assert fundamentals["financial_health"]["status"] == "ready"
    assert fundamentals["financial_health"]["score"] == 100
    assert abs(fundamentals["metrics"]["growth"]["revenue"] - 20) < 0.001
    assert equity["recommendation"] == "BUY"
    assert "Combined screen" in equity["reason"]
    assert equity["market_forecast"]["expected_price_range"]["high"] == 115
    assert equity_without_forecast["recommendation"] == "BUY"
    assert equity_without_forecast["suitability"] == "fundamental_screen_only_forecast_unavailable"
    assert "fundamental screen only" in equity_without_forecast["reason"]
    assert long_term["recommendation"] == "BUY"
    assert long_term["market_forecast"]["status"] == "not_modelled"

    limited_statements = {
        **statement_data,
        "series": {
            name: rows
            for name, rows in statement_data["series"].items()
            if name != "annualEBIT"
        },
    }
    limited_fundamentals = stock_analyst._fundamental_analysis(
        {"epsTrailingTwelveMonths": 5, "bookValue": 40, "marketCap": 2000},
        100,
        limited_statements,
    )
    assert limited_fundamentals["financial_health"]["status"] == "ready"
    assert limited_fundamentals["metrics"]["roce"] is None


def test_intraday_and_swing_signals_are_not_rated_with_stale_daily_history():
    technical = {
        "indicators": {
            "atr_14": 2,
            "intraday_atr_14": 1,
            "intraday_vwap": 99,
            "support_20": 95,
        },
        "signals": [{"id": "trend", "label": "Bullish trend", "polarity": "bullish"}],
        "status": "ready",
    }

    swing = stock_analyst._strategy_assessment(
        "swing", 100, technical, {}, None, daily_history_freshness="stale"
    )
    intraday = stock_analyst._strategy_assessment(
        "intraday", 100, technical, {}, None, daily_history_freshness="stale"
    )

    assert swing["recommendation"] == "NOT RATED"
    assert intraday["recommendation"] == "NOT RATED"
    assert swing["suitability"] == "stale_market_data"


def test_search_returns_active_bse_equities_from_the_instrument_store(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db.database import Base

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    sessions = sessionmaker(autoflush=False, bind=engine)
    db = sessions()
    db.add(
        MarketInstrument(
            symbol="SAMPLE",
            exchange="BSE",
            instrument_type="equity",
            is_active=True,
        )
    )
    db.commit()
    db.close()
    monkeypatch.setattr(stock_analyst, "SessionLocal", sessions)
    monkeypatch.setattr(stock_analyst, "get_nse_equity_catalog", lambda: ([], {}))

    assert stock_analyst.search_analyst_instruments("SAMP") == [
        {"symbol": "SAMPLE", "name": "SAMPLE", "exchange": "BSE"}
    ]


def test_analysis_uses_latest_daily_close_when_live_quote_is_unavailable(monkeypatch):
    instrument = {
        "symbol": "RELIANCE",
        "name": "Reliance Industries",
        "exchange": "NSE",
        "type": "EQUITY",
        "yahoo_symbol": "RELIANCE.NS",
    }
    chart = _daily_chart_result()
    monkeypatch.setattr(stock_analyst, "_resolve_instrument", lambda *_: instrument)
    monkeypatch.setattr(
        stock_analyst,
        "_fetch_quote",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(requests.ConnectionError("provider unavailable")),
    )
    monkeypatch.setattr(stock_analyst, "_fetch_chart_result", lambda *_args, **_kwargs: chart)
    monkeypatch.setattr(stock_analyst, "fetch_yahoo_fundamentals", lambda *_args, **_kwargs: _empty_fundamental_response())
    monkeypatch.setattr(stock_analyst, "_company_news", lambda *_: {
        "status": "no_data",
        "lookback_days": 7,
        "article_count": 0,
        "analyzed_article_count": 0,
        "sentiment_label": "unavailable",
        "sentiment_score": None,
        "sentiment_model": "ProsusAI/finbert",
        "articles": [],
        "message": "No stored articles.",
    })
    monkeypatch.setattr(stock_analyst, "get_stock_direction_prediction", lambda _: {
        "status": "not_trained",
        "validation_status": "not_trained",
        "message": "No validated model is stored.",
    })
    monkeypatch.setattr(stock_analyst, "_grounded_chat_answer", lambda **_: {
        "status": "unavailable",
        "provider": "BharatTradeAI evidence fallback",
        "model": None,
        "answer": "Daily history remains available.",
        "evidence_ids": [],
    })

    response = stock_analyst.analyze_stock(
        symbol="RELIANCE",
        exchange="NSE",
        strategy="swing",
        question="Analyze this stock.",
    )

    assert response["stock_overview"]["price_source"] == "Yahoo Finance latest daily close (not live)"
    assert response["stock_overview"]["daily_change_pct"] is None
    assert response["stock_overview"]["warning"] == "provider unavailable"
    assert response["prediction"]["bullish_probability"] is None


def test_stock_analyst_api_validates_strategy_and_returns_instrument_search(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.stock_analyst.search_analyst_instruments",
        lambda query, limit: [{"symbol": "TCS", "name": "Tata Consultancy Services", "exchange": "NSE"}],
    )
    client = TestClient(app)

    search = client.get("/api/v1/stock-analyst/instruments?query=ta")
    invalid = client.post(
        "/api/v1/stock-analyst/analyze",
        json={"symbol": "TCS", "exchange": "NSE", "strategy": "scalp"},
    )

    assert search.status_code == 200
    assert search.json()["instruments"][0]["symbol"] == "TCS"
    assert invalid.status_code == 422


def test_company_news_question_uses_cited_rag_answer_without_second_model_answer(monkeypatch):
    import app.services.ai_picks.rag as rag

    instrument = {
        "symbol": "RELIANCE",
        "name": "Reliance Industries",
        "exchange": "NSE",
        "type": "EQUITY",
        "yahoo_symbol": "RELIANCE.NS",
    }
    monkeypatch.setattr(stock_analyst, "_resolve_instrument", lambda *_: instrument)
    monkeypatch.setattr(
        stock_analyst,
        "_fetch_quote",
        lambda *_args, **_kwargs: {
            "lastPrice": 150.0,
            "changePct": 1.2,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "timestampStatus": "fresh",
        },
    )
    monkeypatch.setattr(stock_analyst, "_fetch_chart_result", lambda *_args, **_kwargs: _daily_chart_result())
    monkeypatch.setattr(stock_analyst, "fetch_yahoo_fundamentals", lambda *_args, **_kwargs: _empty_fundamental_response())
    monkeypatch.setattr(stock_analyst, "_company_news", lambda *_: {
        "status": "no_data",
        "lookback_days": 7,
        "article_count": 0,
        "analyzed_article_count": 0,
        "sentiment_label": "unavailable",
        "sentiment_score": None,
        "sentiment_model": "ProsusAI/finbert",
        "articles": [],
        "message": "No stored articles.",
    })
    monkeypatch.setattr(stock_analyst, "get_stock_direction_prediction", lambda _: {
        "status": "not_trained",
        "validation_status": "not_trained",
        "message": "No validated model is stored.",
    })
    monkeypatch.setattr(
        rag,
        "answer_company_news_question",
        lambda **_: {
            "evidence_status": "multiple_sources",
            "answer": "The company announced a quarterly result.",
            "citations": [{
                "article_id": "article-1",
                "title": "Quarterly result",
                "source": "Example News",
                "published_at": "2025-01-01T10:00:00+00:00",
                "url": "https://example.com/article",
            }],
            "citation_ids": ["article-1"],
        },
    )
    monkeypatch.setattr(
        stock_analyst,
        "_grounded_chat_answer",
        lambda **_: (_ for _ in ()).throw(AssertionError("News RAG should provide the response directly.")),
    )

    response = stock_analyst.analyze_stock(
        symbol="RELIANCE",
        exchange="NSE",
        strategy="swing",
        question="What are the latest company news?",
    )

    assert response["assistant_message"].startswith("The company announced a quarterly result.")
    assert response["ai_explanation"]["provider"] == "LangChain + Ollama company-news RAG"
    assert response["ai_explanation"]["evidence_ids"] == ["article-1"]
    assert response["news_rag_answer"]["citations"][0]["article_id"] == "article-1"
    assert any(stage["stage"] == "news_rag" for stage in response["analysis_log"]["stages"])
