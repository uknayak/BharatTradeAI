"""Stock Analyst Chat search and grounded analysis endpoints."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from app.services.ai_picks.stock_analyst import (
    STRATEGIES,
    analyze_stock,
    search_analyst_instruments,
)

router = APIRouter(prefix="/api/v1/stock-analyst", tags=["Stock Analyst Chat"])


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1000)


class StockAnalysisRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=50)
    exchange: Literal["NSE", "BSE"]
    strategy: Literal["intraday", "swing", "equity", "long_term"]
    question: str = Field(default="Analyze this stock using the selected strategy.", max_length=500)
    conversation: list[ConversationTurn] = Field(default_factory=list, max_length=8)

    @field_validator("symbol", "question")
    @classmethod
    def require_non_whitespace(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("This field must not be blank.")
        return normalized


@router.get("/instruments")
def analyst_instruments(
    query: str = Query(default="", max_length=100),
    limit: int = Query(default=15, ge=1, le=30),
) -> dict:
    instruments = search_analyst_instruments(query, limit)
    return {
        "status": "ready" if instruments else "no_data",
        "instruments": instruments,
        "notice": "Search covers configured Yahoo Finance equities and active NSE/BSE stock instruments.",
    }


@router.post("/analyze")
def analyze_stock_request(request: StockAnalysisRequest) -> dict:
    """Return one strategy-specific, source-labelled stock analysis."""
    try:
        return analyze_stock(
            symbol=request.symbol,
            exchange=request.exchange,
            strategy=request.strategy,
            question=request.question,
            conversation=[turn.model_dump() for turn in request.conversation],
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


assert set(STRATEGIES) == {"intraday", "swing", "equity", "long_term"}
