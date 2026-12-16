from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db.models import MarketInstrument
from app.services.market import instrument_catalog


def test_catalog_persistence_adds_nse_equities_without_overwriting_bse_rows(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine, tables=[MarketInstrument.__table__])
    sessions = sessionmaker(autoflush=False, bind=engine)
    db = sessions()
    db.add(
        MarketInstrument(
            symbol="DUAL",
            exchange="BSE",
            instrument_type="equity",
            is_active=True,
        )
    )
    db.commit()
    db.close()
    monkeypatch.setattr(instrument_catalog, "engine", engine)
    monkeypatch.setattr(instrument_catalog, "SessionLocal", sessions)
    instruments = [
        {
            "symbol": "DUAL",
            "name": "Dual Listed Limited",
            "exchange": "NSE",
            "type": "EQUITY",
            "yahoo_symbol": "DUAL.NS",
        },
        {
            "symbol": "NEWCO",
            "name": "New Company Limited",
            "exchange": "NSE",
            "type": "EQUITY",
            "yahoo_symbol": "NEWCO.NS",
        },
    ]

    added, warning = instrument_catalog._persist_nse_equities(instruments)

    db = sessions()
    try:
        rows = {
            row.symbol: row.exchange
            for row in db.query(MarketInstrument).all()
        }
    finally:
        db.close()
    engine.dispose()

    assert warning is not None
    assert "DUAL" in warning or "1 NSE symbols" in warning
    assert added == 1
    assert rows == {"DUAL": "BSE", "NEWCO": "NSE"}
