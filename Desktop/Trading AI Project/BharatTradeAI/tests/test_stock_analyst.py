from datetime import datetime, timedelta, timezone

import requests
from fastapi.testclient import TestClient

from app.db.models import MarketInstrument
from app.main import app
from app.services.ai_picks import stock_analyst


def _daily_chart_result():
    start = datetime(2025, 1, 1, 9, 15, tzinfo=timezone.utc)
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
