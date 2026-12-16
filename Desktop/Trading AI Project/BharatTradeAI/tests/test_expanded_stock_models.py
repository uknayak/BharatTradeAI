from app.services.ai_picks import prediction


def test_saved_catalog_stock_models_are_resolved_as_nse_instruments(monkeypatch, tmp_path):
    model_directory = tmp_path / "models"
    (model_directory / "NEWCO").mkdir(parents=True)
    (model_directory / "NEWCO" / "latest.txt").write_text("v1", encoding="ascii")
    instrument = {
        "symbol": "NEWCO",
        "name": "New Company Limited",
        "exchange": "NSE",
        "type": "EQUITY",
        "yahoo_symbol": "NEWCO.NS",
    }
    monkeypatch.setattr(prediction, "MODEL_DIRECTORY", model_directory)
    monkeypatch.setattr(
        prediction,
        "get_nse_equity_catalog",
        lambda: ([instrument], {}),
    )

    assert prediction.get_trained_model_instruments() == (instrument,)


def test_prediction_status_includes_additional_saved_model_symbols(monkeypatch):
    configured = {
        "symbol": "RELIANCE",
        "name": "Reliance Industries",
        "exchange": "NSE",
        "type": "EQUITY",
        "yahoo_symbol": "RELIANCE.NS",
    }
    extra = {
        "symbol": "NEWCO",
        "name": "New Company Limited",
        "exchange": "NSE",
        "type": "EQUITY",
        "yahoo_symbol": "NEWCO.NS",
    }
    monkeypatch.setattr(prediction, "WATCHLIST", (configured,))
    monkeypatch.setattr(prediction, "get_trained_model_instruments", lambda: (extra,))
    monkeypatch.setattr(
        prediction,
        "get_stock_direction_prediction",
        lambda symbol: {
            "symbol": symbol,
            "exchange": "NSE",
            "status": "not_trained",
            "validation_status": "not_trained",
        },
    )

    response = prediction.get_stock_direction_predictions()

    assert [row["symbol"] for row in response["predictions"]] == ["RELIANCE", "NEWCO"]
    assert response["predictions"][1]["status"] == "not_trained"
