# BharatTradeAI

BharatTradeAI is an Indian market intelligence and alert platform focused on options flow, technical structure, market regime, risk controls, and AI-assisted signal generation.

## Iteration 1

This iteration sets up the base environment:
- Python 3.11+
- Virtual environment
- project dependencies
- environment variables
- base folder structure

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a local `.env` file based on `.env` in the project root.

## Production readiness

The application is not yet ready for public multi-user commercial deployment. Production startup intentionally fails until application authentication and per-user authorization are implemented, commercial market/news data rights are confirmed, a unique secret of at least 32 characters is configured, and `DATABASE_URL` points to PostgreSQL with non-default credentials. Do not set `COMMERCIAL_DATA_RIGHTS_CONFIRMED=true` until the provider contracts have been reviewed for the intended commercial use and redistribution.

Development may fall back to a local SQLite database when the configured database is unavailable; the fallback is logged and the health endpoints report the actual database backend. Production never falls back to SQLite. `/api/v1/ready` checks database and Redis connectivity; external market-provider availability is reported as `not_checked` because readiness probes do not make third-party requests.

## News intelligence

`GET /api/v1/news?query=Reliance&limit=25` searches recent article metadata. By default it uses GDELT (past seven days); GDELT permits commercial use with attribution, but may rate-limit requests. For a more reliable local feed, register for NewsData.io's free key and add it to the project `.env`:

```dotenv
NEWS_DATA_API_KEY=your_private_key
```

The NewsData.io free tier provides up to 200 credits/day, returns at most 10 articles per request, and delays coverage by 12 hours. Keep the key private and use NewsData only for personal or internal purposes under its [terms](https://newsdata.io/terms); do not expose this keyed API through a public service.

Headline sentiment describes wording and coverage only; it is not a price forecast, a buy/sell recommendation, or a substitute for market-price analysis. GDELT's terms permit commercial use and require attribution when redistributing its data; see [GDELT terms](https://www.gdeltproject.org/about.html#termsofuse).

## IPO market data

The IPO Market section of the frontend uses Xflot's free public API; no API key or signup is required. The backend proxies and caches these endpoints for 60 seconds. Responses include Xflot provider, last-successful-fetch, provider update time (when supplied), cache age, and fresh/stale status. Fresh/stale describes the backend cache and upstream fetch result; the provider's own update time is shown separately when available. A cached response is explicitly marked stale when the upstream request fails. The directory prioritizes open and upcoming issues. GMP is marked unofficial and may be disputed:

- `GET /api/v1/market/ipos` — issue calendar with status, board, price band, dates, GMP, and subscription summary.
- `GET /api/v1/market/ipos/{slug}` — issue details, GMP history, and category-wise subscription.
- `GET /api/v1/market/deals` — disclosed bulk and block deals.
- `GET /api/v1/market/scoreboard` — GMP-implied versus actual listing performance.

The dashboard attributes the data to [Xflot](https://www.xflot.com/api-docs) and displays the provider's disclaimer. Its listing scoreboard is retrospective GMP-implied versus actual performance; the dashboard does not produce its own future IPO price forecast. GMP is unofficial and may be disputed; it is not investment advice. Keep the provider attribution and disclaimer when reusing the data.

## Stock live quotes

The Stock → Live page fetches NIFTY 50, Bank Nifty, and a starter NSE large-cap watchlist from Yahoo Finance's public chart endpoint. No API key, signup, or broker session is required. The backend proxies and caches the 1-minute chart snapshots for at least 60 seconds; the page displays price, daily change, OHLC, volume, and the provider's quote timestamp.

Yahoo Finance does not document this endpoint as a public API, and it may change, rate-limit requests, or return delayed/stale quotes. This is not a streaming or guaranteed real-time exchange feed. The UI identifies the source, last successful refresh, provider timestamp, approximate quote age, market-open state, and per-quote freshness. Future provider timestamps more than five minutes ahead are marked unverified; the snapshot is still displayed with a warning but is not eligible for AI opportunity screening. Clock-skew differences up to five minutes are flagged and displayed using the server timestamp.

The Stock page also supports a five-day, five-minute intraday chart from the same Yahoo chart endpoint (`GET /api/v1/stocks/intraday/{symbol}?interval=5m`) and a stored daily-history chart. Intraday intervals are limited to 1m, 5m, and 15m; retrieval is bounded and cached for 60 seconds. It does not scrape provider pages or introduce another market-data source.

The Stock → Live page retains the small starter watchlist. AI Stock Picks uses a separately configured 50-symbol NSE large-cap universe, with Yahoo Finance quote snapshots cached for five minutes to limit requests to the public provider. Its cards are based on the 50-symbol model-status response, so a stock remains visible when its quote or prediction is unavailable; unavailable prices are not fabricated. Model probabilities are displayed only when that symbol has sufficient daily history and its own model has passed calibration and chronological out-of-sample evaluation. `GET /api/v1/ai-stock-picks/quotes` returns quotes for the expanded universe, and `GET /api/v1/ai-stock-picks/predictions` returns per-symbol validation states. The tracked constituent list is configured in `app/services/market/live_quotes.py` and should be reviewed when NIFTY 50 membership or Yahoo Finance ticker symbols change.

`GET /api/v1/stocks/history/{symbol}` reads persisted daily OHLCV bars (five-year range) from `market_candles`, including previous closes and the latest market timestamp. `POST /api/v1/stocks/history/sync` refreshes the configured history universe and is rate-limited to one manual sync per 15 minutes. A background job refreshes history on weekdays at 16:15 Asia/Kolkata time and performs a catch-up sync at startup when fewer than 90% of the tracked symbols have a successful sync from the last 24 hours. Sync status is stored per symbol in `market_data_syncs`; the history response marks data stale when its newest market bar is over four days old. The public provider may rate-limit a wide sync; partial results and per-symbol failures are surfaced, and no model probability is shown for missing or stale data.

The Next-session opportunities screen defaults to a strict calibrated upward-probability threshold above 80%; users can choose above 50%, 60%, 65%, 70%, or 80% (`GET /api/v1/ai-stock-picks/opportunities?threshold_percent=50|60|65|70|80`). The selected threshold only filters actual calibrated model outputs; it does not change or generate probabilities. Out-of-sample validation, fresh quote and daily-history checks, complete technical inputs, descending probability ranking, and the requirement that probability be strictly greater than the chosen threshold remain in effect. No qualifying prediction is shown as an empty result rather than replaced with a forced pick.

The history request uses Yahoo's existing chart data endpoint, not HTML-page scraping or a second market-data provider. Yahoo's endpoint is unofficial and subject to its terms, availability, delays, and rate limits. AI Stock Picks builds its stock cards from the 50-symbol model-status response and merges in Yahoo quote rows; all tracked stocks remain visible even when Yahoo cannot return a quote. The quote endpoint fetches the expanded universe concurrently and reports unavailable symbols rather than dropping them. It does not display hard-coded sample picks or sample probabilities. A direction probability is displayed only if a saved model is trained, calibrated, out-of-sample evaluated, and has fresh daily history. The screen refreshes after quote polling and distinguishes current quote context from the daily-bar input cutoff.

News Intelligence shows publication and retrieval times separately, supports company/source/recency filters, and labels provider sentiment, provider tone, and local keyword heuristics separately from FinBERT. The News Intelligence page does not claim that its headline score is FinBERT output.

AI Stock Picks company news is collected only through the configured NewsData.io integration or its existing GDELT fallback. `POST /api/v1/ai-stock-picks/news/sync` queries the existing provider adapter for tracked NSE companies, matches company names/tickers, deduplicates by URL/headline, labels sentiment and event type, and stores the publication timestamp and publisher in `ai_stock_news`. `GET /api/v1/ai-stock-picks/news` returns company-specific sentiment averages and article context from the preceding seven days; an optional timezone-aware ISO 8601 `cutoff` excludes any item published at or after the cutoff. Sync requests are limited to one every 15 minutes. News source failures and stale-cache warnings are surfaced in the AI Stock Picks view. The existing Market Intelligence API and UI behavior are unchanged. FinBERT sentiment is used as a model feature only when analyzed article publication times precede the historical cutoff; sentiment itself is not a stock-return prediction.

### FinBERT financial sentiment

AI Stock Picks analyzes stored company headlines and descriptions with the pretrained `ProsusAI/finbert` model. Install the pinned PyTorch and Transformers dependencies with `pip install -r requirements.txt`; the tokenizer and model weights are loaded lazily on the first analysis and cached in process. The initial model load requires Hugging Face model access and local disk space. Inference defaults to CPU. If dependencies or model access are unavailable, the analyze endpoint returns `503` rather than substituting heuristic sentiment.

- `POST /api/v1/ai-stock-picks/sentiment/analyze` — run FinBERT on up to 10 latest stored news items per stock by default and persist per-article positive, negative, and neutral probabilities. The `limit` query parameter can raise this to 500 items per stock.
- `GET /api/v1/ai-stock-picks/sentiment` — return stored article-level probabilities and stock-level aggregates. Supports optional `symbol`, timezone-aware ISO 8601 `cutoff`, and `limit` query parameters (10 articles per stock by default). For example: `GET /api/v1/ai-stock-picks/sentiment?symbol=TCS&cutoff=2026-11-03T10:00:00%2B00:00`.

The service excludes articles outside the preceding seven days and all articles published at or after the requested cutoff. Company aliases and provider ticker matches associate news with tracked stocks; title matches receive greater relevance than description-only or ticker-only matches. Stock-level probabilities are weighted by this relevance and by an exponential freshness decay with a 48-hour half-life, then normalized to sum to one. The overall sentiment score is `positive_probability - negative_probability` (range -1 to 1). Article inference is cached by symbol, article, and model ID in `ai_stock_article_sentiment`; the model registry and `FinancialSentimentModel` protocol allow another classifier to be added without changing the aggregation API. The AI Stock Picks UI exposes class probabilities, relevance/freshness weights, the cutoff, and the FinBERT model ID. For historical model features, both the article publication and retrieval and its FinBERT analysis must precede the daily-bar cutoff. Sentiment is news tone, not the probability of a stock return.

### LangChain + point-in-time news RAG

The News Intelligence page archives company-matched news snapshots (headline, available description, publisher, provider, URL, publication time, first retrieval time, and symbol). Content revisions are stored as separate immutable snapshots. Historical retrieval requires both publication and retrieval timestamps to be strictly earlier than the requested cutoff, so an old article first collected later cannot appear as evidence for an earlier date. Legacy company-news rows are backfilled with their stored retrieval timestamp; earlier collection history that was never recorded cannot be reconstructed.

The grounded-news question panel uses LangChain `ChatPromptTemplate` and `ChatOllama`, LangChain Ollama embeddings, `RecursiveCharacterTextSplitter`, and a persistent Chroma vector store at `.data/rag/chroma`. Install the configured local embedding model once:

```powershell
ollama pull nomic-embed-text
```

The defaults are `RAG_EMBEDDING_MODEL=nomic-embed-text` and a vector store under the project `.data` directory; both can be overridden in `.env` using `RAG_EMBEDDING_MODEL` and `RAG_VECTOR_STORE_PATH`. Ask a question from News Intelligence or call `POST /api/v1/ai-stock-picks/news/grounded-analysis` with a tracked `symbol`, a question, and optionally a timezone-aware ISO 8601 cutoff. The service indexes archived snapshots on demand, retrieves a bounded number of matching chunks for that symbol and cutoff, and returns source URLs, dates, excerpts, and an evidence-status indicator. The LLM must cite retrieved article IDs; unknown citations are rejected. No retrieved evidence returns an explicit no-evidence answer, and mixed positive/negative provider sentiment labels are flagged as potentially conflicting rather than reconciled away.

RAG improves evidence discovery and explanation, not numerical forecasting by itself. Gemma/LangChain never supplies or changes a stock price, technical indicator, or upward probability. Numerical predictions come from the calibrated, chronologically evaluated multi-model forecast service. FinBERT/news-derived features are eligible only when their archived news was both published and retrieved before each historical candle cutoff. RAG-derived features are not included in numeric predictions; no accuracy improvement is assumed.

`GET /api/v1/ai-stock-picks/models/news-impact/{symbol}` performs a paired expanding-window XGBoost ablation with and without the time-aware FinBERT news inputs. It reports out-of-sample Brier score, expected calibration error, classification metrics, and metric deltas on matched folds; it returns an explicit insufficient-news-history status when the archived news does not cover at least 30 evaluation observations. This audit does not change the production model or add LLM-generated text to prediction features.

### Multi-model AI Stock Picks forecasts

AI Stock Picks uses the stored daily OHLCV history from Yahoo Finance and forecasts the next session, next five sessions, and next 30 sessions. For each horizon it estimates the chance that the future close is above the latest close and an expected closing-price range. An unfinished current-session candle is excluded from model features; its provider timestamp is used only to establish data freshness, so a weekend or market holiday does not incorrectly mark the previous completed candle stale. End-of-day features include OHLCV returns and volume, RSI(14), MACD, EMA(20/50), SMA(200), Bollinger Bands, momentum, ATR, realized volatility, and timestamp-bounded FinBERT/market/sector context. Missing news, sector, or market context is represented as unavailable rather than fabricated. RAG and Gemma are not numeric forecast inputs; RAG supports sourced news analysis, while FinBERT sentiment is used only when it was available before the historical prediction cutoff.

- `POST /api/v1/ai-stock-picks/models/train/{symbol}?lstm_epochs=30` trains and versions the existing XGBoost/LSTM one-session model and the XGBoost, Random Forest, LightGBM, LSTM, and GRU multi-horizon suite; `lstm_epochs` accepts 1–100.
- `POST /api/v1/ai-stock-picks/models/train` queues background training for stocks in the live quote watchlist without a usable validated model. Poll `GET /api/v1/ai-stock-picks/models/train/jobs/{job_id}` for progress and per-stock results; existing validated models are reused, and data/model failures do not produce probabilities.
- `GET /api/v1/ai-stock-picks/predictions` returns the tracked quote-watchlist symbols with a model validation status for each; `GET /api/v1/ai-stock-picks/predictions/{symbol}` returns the latest saved prediction, horizon forecasts, and validation metrics.
- The prediction API returns `not_trained`, `insufficient_data`, `stale_data`, or `forecast_unavailable` rather than a forecast when its data or model output cannot be used safely.
- The horizon suite compares XGBoost, Random Forest, LightGBM, LSTM, and GRU classifiers. Each model is calibrated on a chronological calibration window; ensemble weights are selected on a separate chronological selection window using Brier score, and final metrics use a later untouched test window. Forward-label overlaps are purged between windows. A horizon is marked unvalidated unless it has at least 500 usable observations and sufficient samples in every split.
- Separate XGBoost, Random Forest, and LightGBM return regressors produce price ranges. The nominal interval is 80%, formed from calibration-window residual quantiles; the UI also reports the observed untouched-test coverage and sample count. An 80% nominal range is not a guarantee of 80% future coverage. The legacy one-session XGBoost/LSTM metrics and calibrated expanding-window XGBoost backtest remain available.
- The rule-based evidence label is BUY BIAS when validated five-session probability is at least 65%, 30-session probability at least 55%, risk is not high, and both EMA(20) and SMA(200) trend checks are positive. AVOID is used when five-session probability is at most 40%, or both five- and 30-session probabilities are below 45%; otherwise the label is HOLD. It is NOT RATED unless both required horizons are validated. These are screening rules—not personalized financial advice.
- Probability at or above 80% is only a screening threshold (`probability_threshold_met`); it is not an 80% accuracy claim or a guarantee. Reported quality metrics are historical out-of-sample measurements, not future performance guarantees.
- Versioned artifacts are saved under `model_artifacts/ai_stock_picks/{SYMBOL}` by default; `AI_STOCK_MODEL_DIR` can override the directory. Install the pinned XGBoost, LightGBM, scikit-learn, and PyTorch dependencies using the Quick start instructions. Existing artifacts are flagged for retraining before they can provide the new horizon forecasts.

In the AI Stock Picks detail panel, select a stock and look below its probability for **“What price range does the model estimate?”** and **“Should I buy, hold or avoid?”** Each available range shows the modelled close, approximate low/high, and observed historical test coverage. If an older model has not yet been retrained, its range is explicitly unavailable; use **Train + evaluate model** for the selected stock. The coverage is historical and can be below the 80% target—it is not a promise about future prices.

The model API supports the configured 50-symbol NSE AI universe and additional NSE EQ-series stocks from the official NSE security master. `GET /api/v1/stocks/catalog?query=rel&limit=25` searches that catalog and registers compatible NSE rows in `market_instruments`; `GET /api/v1/stocks/quote/{symbol}` requests a Yahoo Finance quote only for the selected stock. This keeps free-provider requests bounded instead of polling thousands of symbols. The existing instrument table permits only one exchange row per symbol; the catalog reports when an NSE listing conflicts with a stored BSE row, while its NSE quote and analysis lookup remain available. This expanded catalog refresh is NSE-only. The UI lists configured stocks and any additional symbols with saved model files; “not trained,” “insufficient data,” or “unavailable” is a real status—not a prediction. Use `POST /api/v1/stocks/history/{symbol}/sync` before training a newly selected symbol; the existing watchlist sync and training job remain bounded to the configured universe. Additional saved, validated models are included in AI Picks and the shared opportunity screen used by Trading Alerts. Sector returns are derived only when sector metadata and peer history exist; NIFTY 50 history is used for market trend context. Stored FinBERT sentiment contributes only when its article publication timestamp precedes the corresponding Indian-market close cutoff. Historical news may be sparse; the feature's availability flag and API context status expose this limitation.

### Stock Analyst Chat

The Stock Analyst Chat provides autocomplete across the current NSE EQ-series master and active BSE instruments, follow-up questions for the current browser session, and separate Intraday, Swing, Equity, and Long-term views. It reuses the Yahoo Finance chart/quote adapters, local technical indicators, stored company-news/FinBERT data, saved validated prediction models, and the configured Gemma/Ollama + LangChain pipeline. Use `GET /api/v1/stock-analyst/instruments?query=rel` for suggestions and `POST /api/v1/stock-analyst/analyze` with `symbol`, `exchange`, `strategy`, `question`, and optional recent `conversation` turns for analysis.

The report includes the available quote and timestamp, daily and intraday OHLCV history, trend/technical signals, stored news sentiment and linked articles, validated model probabilities and forecasts when available, strategy-specific assessments, all-strategy comparison, and a per-stage analysis log. Questions about news/events use the point-in-time company-news RAG and show its citations. The UI renders recent daily candles on demand; missing provider fields remain unavailable rather than being fabricated.

If AI Prediction says the stock is not trained, use **Train and validate this stock** in that section. Training uses the saved daily candles and can take a few minutes; the report refreshes only after the model training endpoint completes. A model that fails chronological validation still has no probability. Stale or insufficient history remains a data issue: refresh the stored daily history before retrying. Training errors and the model/data status are shown in the report rather than silently replaced with a forecast.

Fundamentals use Yahoo Finance's public fundamentals-timeseries endpoint to retrieve dated annual and quarterly revenue, net income, equity, debt, and cash-flow series. Results are cached in-process for six hours and every displayed row retains its fiscal-period date. Yahoo's endpoint is unofficial and may omit fields, rate-limit, or change; unavailable metrics remain marked as such. Equity trading combines the transparent fundamental screen with an out-of-sample validated 30-session forecast when one is available. Long-term assessment uses multi-year financial history only; the 30-session price model is not presented as a multi-year target. The displayed 0–100 screen is a rule-based summary, not a statistically calibrated return probability, and lacks peer/industry adjustment. "Exact" future prices cannot be guaranteed.

There are important data/model boundaries: Yahoo's public chart endpoint is unofficial and quotes may be delayed or stale; market-open status is estimated from weekdays and session hours without an exchange-holiday calendar. The configured chart metadata does not provide complete quarterly/annual statements or peer fundamentals, so long-term and equity strategies remain **NOT RATED** when those inputs are required. The saved production classifier is calibrated binary direction (bullish/bearish), not a three-class model, so sideways probability is explicitly unavailable. Entry/target/stop values are mechanical ATR reference levels, not validated predictions or personal investment advice. Chat history is held in the active frontend session and is not persisted across browser reloads.

### Validated opportunities and Gemma 3 explanations

`GET /api/v1/ai-stock-picks/opportunities` screens the configured Yahoo Finance quote universe plus any additional stocks with saved model artifacts. It requires a fresh quote (15-minute limit), a daily bar no older than four days, an out-of-sample-evaluated model with the chronological sigmoid calibrator, complete technical history, and an upward probability **strictly greater than the selected threshold** (80% by default). Results are ordered by calibrated probability; per-horizon forecast ranges and observed test coverage are included when those horizons have passed validation. Risk and FinBERT sentiment are analysis context; neither Gemma nor RAG fabricates or overrides model probabilities. Risk is `HIGH` at ATR(14) of at least 4% or 20-session daily volatility of at least 3%, `MEDIUM` at ATR(14) of at least 2% or volatility of at least 1.5%, and `LOW` otherwise. Forecast ranges remain unavailable for legacy artifacts until they are retrained and for any horizon with insufficient history.

The Stock Live and AI Stock Picks screens can search the official NSE EQ-series catalog and fetch a quote for a selected stock. The selected stock can then be added to AI Stock Picks, where its quote, stored history, and model validation status are shown. Expanded stocks are not automatically treated as recommendations: synchronize their history and train/evaluate their own model before they can qualify for AI opportunities or Trading Alerts. The Yahoo Finance endpoint is unofficial and may delay, omit, or reject individual quotes; provider timestamps and unavailable statuses are displayed rather than replaced with estimates.

The endpoint sends the validated prediction, Yahoo quote, historical technical summary, and stored FinBERT aggregates to the configured local Ollama `/api/generate` endpoint using `OLLAMA_BASE_URL` and `OLLAMA_MODEL` (or the legacy `MODEL_NAME`, default `gemma3:latest`). The API and model run locally; no Ollama cloud API key is needed. Gemma explanation generation runs as a background task so slow CPU inference cannot hold the opportunity-screen response open. The UI shows pending/ready/unavailable explanation state; validated ML probabilities and selection are independent of Gemma. The model is constrained to selecting IDs from server-generated bullish, bearish, and risk evidence. The API renders all displayed labels, probabilities, and numerical facts from trusted application data; LLM prose and new numerical claims are not accepted. If Ollama is down or returns invalid evidence IDs, the opportunity remains available with an explicit unavailable explanation status; its ML probability is unaffected. The next-session date uses a weekday estimate because an NSE/BSE holiday calendar is not currently configured. The quote integration is the existing Yahoo public endpoint; it may be delayed or rate-limited, and no new provider or unauthorized scraping is introduced.

Troubleshooting: Yahoo Finance's public chart endpoint used for quotes and history does not require an API key; it is unofficial and may delay, rate-limit, or return 404 for individual tickers (for example, an unavailable `LTIM.NS` symbol). A ticker-specific 404 is not an API-key problem and does not invalidate other symbols. The Angular development proxy targets `http://127.0.0.1:8000`; run FastAPI on that port and restart `npm start` after proxy changes. Database initialization checks use SQLAlchemy's `text("SELECT 1")` statement for SQLAlchemy 2.x compatibility; local development may fall back to SQLite if the configured PostgreSQL service is unavailable.

### Trading Alerts System

The **Trading Alerts System** is a separate dashboard for consent-based daily stock notifications. It reuses the existing validated AI-stock opportunity engine and requires a calibrated upward probability strictly above 60%. Alerts identify this as an upward probability (not model accuracy) and include the chronological holdout sample count and Brier score when available. A prediction snapshot is stored with its trading date, generation time, source-data timestamp, model version, and payload; duplicate snapshots and delivery attempts are prevented by database constraints.

Configure the following environment variables before enabling this module:

- `TRADING_ALERTS_API_KEY`: required admin key for alert-management APIs.
- `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`: Gmail SMTP/App Password settings.
- `SMTP_USE_TLS` or `SMTP_USE_SSL`: transport security controls.
- `TRADING_ALERTS_HOLIDAYS`: optional comma-separated ISO dates such as `2026-01-26,2026-03-03`.
- `TRADING_ALERTS_SCHEDULE_HOUR` and `TRADING_ALERTS_SCHEDULE_MINUTE`: default 08:30 IST.

Email delivery uses standard Gmail SMTP only. WhatsApp uses `wa.me` with a prefilled message and requires the user to press Send; no unofficial WhatsApp automation is used. SMS is intentionally disabled because there is no dependable free automated SMS service. Contact details are encrypted with a key derived from `SECRET_KEY`; authenticated preference responses mask saved email/mobile values, and saving those unchanged masked values preserves the original contacts. Notification APIs require the admin key. A production deployment also requires the application's existing authentication integration; the alert API key is an administrative control, not a substitute for per-user authentication.

The scheduler uses one server-configured time for all recipients, checks weekdays and configured exchange holidays, creates one daily snapshot, and dispatches only consented/active email subscribers. Per-profile notification times are not supported; the dashboard shows the next server-wide execution. Failed email delivery records a 15-minute retry time and will not be retried before that time. The delivery dashboard shows all-time totals and the 100 most recent attempts. `POST /api/v1/trading-alerts/generate` creates or reuses today's snapshot, `POST /api/v1/trading-alerts/run` executes the daily workflow, `POST /api/v1/trading-alerts/email/test` sends a test email, and `GET /api/v1/trading-alerts/whatsapp` prepares the manual WhatsApp URL. The UI is available under **Trading Alerts System**. Stock messages include the required educational disclaimer and never present an ML probability as guaranteed profit.

## Iteration 11

Signal scoring combines the six analysis components into a 0-100 score:

- Technical: 20%
- Options: 20%
- ML: 25%
- Market regime: 15%
- News: 10%
- Fundamental: 10%

Scores are classified as VERY WEAK (0-30), WEAK (31-45), NEUTRAL (46-59), WATCH (60-74), STRONG (75-84), or VERY STRONG (85-100). Missing components are excluded and the remaining weights are renormalized. The defaults are provisional until backtesting supplies calibrated weights; custom weights can be passed as `signal_weights` in the analysis state.

## Iteration 14

Paper trading is simulation-only and must precede live trading. `PaperTradingService` records the AI signal as a paper order, tracks it as OPEN or CLOSED, calculates simulated P&L, and compares the predicted direction with the actual price direction. It does not import or call any broker client and never submits an order.
