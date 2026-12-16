import { HttpClient } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { firstValueFrom } from 'rxjs';

export interface HealthResponse {
  status: string;
  service?: string;
  environment?: string;
}

export interface ReadinessResponse {
  status: string;
  checks: Record<string, { status: string; detail?: string }>;
}

export interface BrokerResponse {
  status: string;
  provider?: string;
  message?: string;
  data?: unknown;
}

export interface NewsArticle {
  id: string;
  title: string;
  url: string;
  source: string;
  published_at: string | null;
  retrieved_at?: string | null;
  companies: string[];
  listings: { symbol: string; name: string; exchanges: string[]; match_type: 'provider' | 'headline' }[];
  unmatched_symbols: string[];
  event: string;
  tone: number | null;
  symbols: string[];
  market_ids: string[];
  sentiment: { label: 'POSITIVE' | 'NEGATIVE' | 'NEUTRAL'; score: number };
  sentiment_source?: 'provider' | 'provider_tone' | 'keyword_heuristic';
}

export interface NewsResponse {
  source: string;
  source_url: string;
  status: string;
  query: string;
  count: number;
  sentiment_counts: { positive: number; negative: number; neutral: number };
  headline_bias: 'POSITIVE' | 'NEGATIVE' | 'MIXED' | 'NEUTRAL';
  articles: NewsArticle[];
  notice: string;
  cache_status?: 'fresh' | 'stale';
  cache_age_seconds?: number;
  retrieved_at?: string | null;
  cache_warning?: string;
  archived_article_count?: number;
  archived_symbols?: string[];
}

export interface GroundedNewsCitation {
  article_id: string;
  title: string;
  source: string;
  provider: string;
  published_at: string;
  retrieved_at: string;
  url: string | null;
  excerpt: string;
  event_category: string;
  provider_sentiment: string;
}

export interface GroundedNewsResponse {
  status: 'ready';
  provider: string;
  embedding_model: string;
  article_count: number;
  indexed_article_count: number;
  indexed_chunk_count: number;
  skipped_article_count: number;
  indexed_at: string;
  symbol: string;
  query: string;
  cutoff: string;
  retrieved_at: string;
  evidence_status: 'no_evidence' | 'limited' | 'mixed_provider_sentiment' | 'multiple_sources';
  citations: GroundedNewsCitation[];
  answer: string;
  citation_ids: string[];
}

export type IpoStatus = 'UPCOMING' | 'OPEN' | 'CLOSED' | 'LISTED';
export type IpoBoard = 'MAINBOARD' | 'SME';

export interface IpoSummary {
  slug: string;
  name: string;
  shortName?: string | null;
  board: IpoBoard;
  status: IpoStatus;
  exchange?: string | null;
  symbol?: string | null;
  sector?: string | null;
  registrar?: string | null;
  priceMin: number | null;
  priceMax: number | null;
  lotSize: number | null;
  issueSizeCr: number | null;
  openDate: string | null;
  closeDate: string | null;
  allotmentDate?: string | null;
  listingDate?: string | null;
  lastGmp: number | null;
  lastGmpPct: number | null;
  gmpSources: number | null;
  gmpSpread: number | null;
  gmpDisputed: boolean;
  lastSubX: number | null;
  issuePrice?: number | null;
  listingPrice?: number | null;
  listingGainPct?: number | null;
  updatedAt?: string | null;
}

export interface IpoGmpEntry {
  observedAt: string;
  gmp: number | null;
  gmpPct: number | null;
  source?: string | null;
  unofficial?: boolean;
}

export interface IpoSubscription {
  category: string;
  timesSub: number | null;
}

export interface IpoDetail extends IpoSummary {
  gmp: IpoGmpEntry[];
  subs: IpoSubscription[];
}

export interface IpoListResponse {
  ok: boolean;
  count: number;
  ipos: IpoSummary[];
  disclaimer: string;
  dataFreshness?: IpoDataFreshness;
}

export interface IpoDataFreshness {
  status: 'fresh' | 'stale';
  provider: string;
  lastSuccessfulFetch: string;
  cacheAgeSeconds: number;
  providerUpdatedAt: string | null;
  warning: string | null;
}

export interface IpoDetailResponse {
  ok: boolean;
  ipo: IpoDetail;
  disclaimer: string;
  dataFreshness?: IpoDataFreshness;
}

export interface MarketDeal {
  symbol: string;
  clientName: string;
  dealType: string;
  kind: string;
  quantity: number | null;
  price: number | null;
  valueCr: number | null;
  exchange: string;
  tradeDate: string;
}

export interface MarketDealsResponse {
  ok: boolean;
  deals: MarketDeal[];
  disclaimer: string;
  dataFreshness?: IpoDataFreshness;
}

export interface IpoScoreboardRow {
  slug: string;
  name: string;
  issuePrice: number | null;
  gmpAtClose: number | null;
  impliedPct: number | null;
  listingPrice: number | null;
  actualPct: number | null;
  errorPp: number | null;
  directionHit: boolean | null;
  listedOn: string;
}

export interface IpoScoreboardResponse {
  ok: boolean;
  summary: { n: number; avgAbsErrorPp: number | null; directionHitPct: number | null };
  rows: IpoScoreboardRow[];
  disclaimer: string;
  dataFreshness?: IpoDataFreshness;
}

export interface LiveStockQuote {
  symbol: string;
  name: string;
  exchange: string;
  type: 'INDEX' | 'EQUITY';
  lastPrice: number | null;
  change: number | null;
  changePct: number | null;
  open: number | null;
  high: number | null;
  low: number | null;
  previousClose: number | null;
  volume: number | null;
  timestamp: string | null;
  providerTimestamp?: string | null;
  timestampStatus?: 'fresh' | 'delayed' | 'stale' | 'unavailable' | 'clock_skew' | 'future_timestamp';
  timestampWarning?: string | null;
}

export interface LiveStockQuotesResponse {
  status: 'ok';
  provider: 'Yahoo Finance';
  refreshedAt: string;
  lastSuccessfulRefresh?: string | null;
  cacheStatus?: 'fresh' | 'stale';
  cacheAgeSeconds?: number;
  providerUrl: string;
  quotes: LiveStockQuote[];
  warnings: string[];
}

export interface StockCatalogInstrument {
  symbol: string;
  name: string;
  exchange: 'NSE';
  type: 'EQUITY';
  yahoo_symbol: string;
}

export interface StockCatalogResponse {
  status: 'ready' | 'no_data';
  source: 'NSE';
  sourceUrl: string;
  updatedAt: string;
  freshness: 'fresh' | 'stale';
  query: string;
  offset: number;
  limit: number;
  total: number;
  instruments: StockCatalogInstrument[];
  warning?: string;
  persistenceWarning?: string | null;
}

export interface StockHistoryCandle {
  timestamp: string | null;
  open: number;
  high: number;
  low: number;
  close: number;
  previousClose: number | null;
  volume: number | null;
}

export interface StockHistoryResponse {
  status: 'ok' | 'no_data';
  provider: 'Yahoo Finance';
  symbol: string;
  exchange: string;
  timeframe: '1d';
  range: '5y';
  count: number;
  lastSyncedAt: string | null;
  latestMarketTime: string | null;
  freshness: 'fresh' | 'stale' | 'unknown';
  syncStatus: 'ok' | 'error' | 'never';
  syncError: string | null;
  candles: StockHistoryCandle[];
}

export interface StockIntradayCandle {
  timestamp: string | null;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number | null;
}

export interface StockIntradayResponse {
  status: 'ok';
  provider: 'Yahoo Finance';
  symbol: string;
  exchange: string;
  interval: '1m' | '5m' | '15m';
  range: '1d' | '5d' | '1mo';
  retrievedAt: string;
  providerTimestamp: string | null;
  freshness: 'fresh' | 'stale' | 'future_timestamp';
  warning: string | null;
  candles: StockIntradayCandle[];
}

export interface StockHistorySyncResponse {
  status: 'ok' | 'partial';
  provider: 'Yahoo Finance';
  timeframe: '1d';
  range: '5y';
  syncedAt: string;
  syncedSymbols: string[];
  warnings: string[];
}

export interface AiStockModelMetrics {
  sample_count: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  brier_score: number | null;
  expected_calibration_error?: number | null;
  method?: string;
  model?: string;
  step?: number;
}

export interface AiStockNewsFeatureImpactResponse {
  symbol: string;
  exchange: string;
  provider: string;
  evaluation: string;
  status: string;
  message?: string | null;
  sample_count?: number;
  news_available_sample_count?: number;
  required_news_sample_count?: number;
  market_data?: { status: string; message: string | null; sample_count: number; latest_market_time: string | null };
  method?: string;
  step?: number;
  without_news?: AiStockModelMetrics;
  with_news?: AiStockModelMetrics;
  metric_delta_with_news_minus_without_news?: {
    brier_score: number | null;
    expected_calibration_error: number | null;
    precision: number | null;
    recall: number | null;
    f1: number | null;
  };
  out_of_sample_window?: { input_start: string; input_end: string; predicted_sessions: number };
}

export interface AiStockDirectionResponse {
  symbol: string;
  company_name?: string;
  exchange: string;
  sector?: string | null;
  status: string;
  validation_status: string;
  message?: string;
  model_version?: string;
  prediction_for?: string;
  prediction_date?: string;
  last_close?: number;
  last_market_time?: string;
  upward_probability?: number;
  downward_probability?: number;
  direction?: 'UP' | 'DOWN';
  trend_classification?: 'BULLISH' | 'BEARISH' | 'SIDEWAYS' | null;
  forecasts?: Record<string, AiStockHorizonForecast>;
  recommendation?: {
    label: 'BUY BIAS' | 'HOLD' | 'AVOID' | 'NOT RATED';
    status: string;
    reason: string;
  };
  forecast_model_suite_version?: number;
  forecast_model_suite_complete?: boolean;
  probability_threshold_met?: boolean;
  threshold?: number;
  probability_note?: string;
  model_probabilities?: {
    xgboost_upward: number;
    lstm_upward: number;
    multi_model_next_session_upward?: number | null;
  };
  ensemble?: { used: boolean; xgboost_weight: number; lstm_weight: number };
  metrics?: {
    xgboost?: AiStockModelMetrics;
    lstm?: AiStockModelMetrics;
    selected?: AiStockModelMetrics;
    walk_forward_xgboost?: AiStockModelMetrics;
  };
  selection?: {
    xgboost_validation_brier: number;
    lstm_validation_brier: number;
    selected_validation_brier: number;
    ensemble_used: boolean;
    xgboost_weight: number;
    lstm_weight: number;
  };
  split_sizes?: { training: number; calibration: number; selection: number; test: number };
  sample_count?: number;
  required_sample_count?: number;
  market_data?: { status: string; message: string | null; sample_count: number; latest_market_time: string | null };
  calibration_status?: string;
  news_context?: string;
  sector_context?: string;
  market_context?: string;
  prediction?: AiStockDirectionResponse;
}

export interface AiStockHorizonForecast {
  status: string;
  validation_status: string;
  message?: string;
  horizon_sessions?: number;
  direction?: 'BULLISH' | 'BEARISH' | 'SIDEWAYS';
  upward_probability?: number;
  downward_probability?: number;
  expected_return_pct?: number;
  expected_price?: number;
  expected_price_range?: {
    low: number;
    high: number;
    coverage: number;
    method: string;
  };
  component_probabilities?: Record<string, number>;
  model_weights?: Record<string, number>;
  direction_metrics?: {
    selected?: AiStockModelMetrics;
    models?: Record<string, { selection: AiStockModelMetrics; out_of_sample: AiStockModelMetrics }>;
  };
  range_metrics?: {
    selected_regressor: string;
    selection_mae_return_pct: number;
    out_of_sample_mae_return_pct: number;
    nominal_coverage: number;
    out_of_sample_coverage: number;
    out_of_sample_sample_count: number;
  };
}

export interface AiStockPredictionsResponse {
  status: 'ready' | 'no_data';
  provider: string;
  updated_at: string;
  predictions: AiStockDirectionResponse[];
  notice: string;
}

export interface AiStockOpportunity {
  company_name: string;
  exchange: string;
  symbol: string;
  current_price: number;
  daily_change_pct: number;
  quote_source: string;
  quote_timestamp: string;
  upward_probability: number;
  predicted_direction: 'UP' | 'DOWN';
  expected_price_range: { low: number; high: number; coverage?: number; method?: string } | null;
  expected_price_range_status: string;
  trend_classification?: 'BULLISH' | 'BEARISH' | 'SIDEWAYS' | null;
  recommendation?: {
    label: 'BUY BIAS' | 'HOLD' | 'AVOID' | 'NOT RATED';
    status: string;
    reason: string;
  };
  news_sentiment: {
    label: string;
    score: number | null;
    article_count: number;
    analyzed_article_count: number;
    probabilities: FinBertProbabilities | null;
  };
  technical_analysis: {
    indicators: Record<string, number>;
    summary: Record<string, string>;
    historical_pattern: Record<string, number>;
    history_candle_count: number | null;
    last_market_time: string;
  };
  risk_classification: { level: 'LOW' | 'MEDIUM' | 'HIGH'; summary: string };
  prediction_timestamp: string;
  next_trading_day: string;
  next_trading_day_is_estimate: boolean;
  calendar_note: string;
  model_version: string;
  validation_status: string;
  historical_test_metrics: AiStockModelMetrics | null;
  gemma_explanation: {
    status: 'ready' | 'pending' | 'unavailable';
    provider: string;
    model: string;
    summary: string;
    bullish_signals?: string[];
    bearish_signals?: string[];
    risks?: string[];
    analysis?: string;
  };
}

export interface AiStockOpportunitiesResponse {
  status: 'ready' | 'no_opportunities';
  provider: string;
  threshold: number;
  threshold_comparison: string;
  generated_at: string;
  evaluated_count: number;
  excluded_count: number;
  exclusion_reasons: { symbol: string; reason: string }[];
  model_statuses: AiStockDirectionResponse[];
  opportunities: AiStockOpportunity[];
  empty_message: string | null;
  notice: string;
}

export interface AiStockModelTrainingJobResponse {
  job_id: string;
  status: 'queued' | 'running' | 'ready' | 'partial' | 'failed';
  completed_count: number;
  total_count: number;
  trained_count: number;
  reused_count: number;
  failed_count: number;
  updated_at: string;
  message: string;
  predictions: (AiStockDirectionResponse & {
    training_action: 'trained' | 'existing_model_reused' | 'not_trained' | 'failed';
    prediction?: AiStockDirectionResponse;
  })[];
}

export interface AiPickNewsArticle {
  id: string;
  title: string;
  description: string | null;
  url: string | null;
  source: string;
  provider: string;
  publishedAt: string;
  retrievedAt: string;
  sentiment: 'POSITIVE' | 'NEGATIVE' | 'NEUTRAL' | 'NO_DATA';
  sentimentScore: number | null;
  event: string;
}

export interface AiPickCompanyNews {
  symbol: string;
  companyName: string;
  sentiment: 'POSITIVE' | 'NEGATIVE' | 'NEUTRAL' | 'NO_DATA';
  sentimentScore: number | null;
  articleCount: number;
  eventCounts: Record<string, number>;
  articles: AiPickNewsArticle[];
}

export interface AiPickNewsResponse {
  status: 'ready' | 'no_data';
  cutoff: string;
  lookbackDays: number;
  provider: string;
  lastSyncedAt: string | null;
  syncStatus: 'ok' | 'partial' | 'error' | 'never';
  syncWarning: string | null;
  companies: AiPickCompanyNews[];
  notice: string;
}

export interface AiPickNewsSyncResponse {
  status: 'ok' | 'partial';
  provider: string;
  syncedAt: string;
  syncedSymbols: string[];
  warnings: string[];
}

export interface FinBertProbabilities {
  positive: number;
  negative: number;
  neutral: number;
}

export interface AiPickFinBertArticle {
  id: string;
  title: string;
  description: string | null;
  url: string | null;
  source: string;
  provider: string;
  publishedAt: string;
  retrievedAt: string;
  event: string;
  relevanceScore: number;
  freshnessWeight: number;
  sentiment: 'POSITIVE' | 'NEGATIVE' | 'NEUTRAL' | null;
  probabilities: FinBertProbabilities | null;
  sentimentScore: number | null;
  analyzedAt: string | null;
}

export interface AiPickFinBertCompany {
  symbol: string;
  companyName: string;
  sentiment: 'POSITIVE' | 'NEGATIVE' | 'NEUTRAL' | 'PENDING' | 'NO_DATA';
  sentimentScore: number | null;
  probabilities: FinBertProbabilities | null;
  articleCount: number;
  analyzedArticleCount: number;
  eventCounts: Record<string, number>;
  articles: AiPickFinBertArticle[];
}

export interface AiPickSentimentResponse {
  status: 'ready' | 'pending' | 'no_data';
  model: string;
  cutoff: string;
  lookbackDays: number;
  freshnessHalfLifeHours: number;
  aggregation: string;
  articleCount: number;
  analyzedArticleCount: number;
  companies: AiPickFinBertCompany[];
  notice: string;
}

export interface StockAnalystInstrument {
  symbol: string;
  name: string;
  exchange: 'NSE' | 'BSE';
}

export interface TradingAlertPreference {
  user_id: string;
  email: string | null;
  mobile_number: string | null;
  email_enabled: boolean;
  whatsapp_enabled: boolean;
  sms_enabled: boolean;
  notification_time: string;
  trading_days_only: boolean;
  consent_given: boolean;
  active: boolean;
  sms_message: string;
}

export interface TradingAlertSnapshotStock {
  company_name: string;
  symbol: string;
  exchange: string;
  current_price: number;
  expected_price_range: { low: number; high: number } | null;
  upward_probability: number;
  holdout_sample_count?: number | null;
  holdout_brier_score?: number | null;
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH';
  gemma_explanation?: { summary?: string };
}

export interface TradingAlertDashboard {
  totals: {
    registered_users: number;
    active_users: number;
    email_sent: number;
    email_failed: number;
    whatsapp_prepared: number;
    sms_disabled: number;
  };
  latest_snapshot: {
    trading_date: string;
    generated_at: string;
    data_timestamp: string;
    status: string;
    stocks: TradingAlertSnapshotStock[];
  } | null;
  scheduler: {
    last_execution: string | null;
    last_status: string | null;
    next_execution: string;
  };
  history: {
    id: number;
    user_id: string;
    trading_date: string;
    email_address: string | null;
    whatsapp_number: string | null;
    channel: string;
    status: string;
    prediction_reference_id: number | null;
    created_at: string | null;
    sent_at: string | null;
    failure_reason: string | null;
  }[];
}

export interface TradingAlertWhatsApp {
  status: string;
  message: string;
  url: string;
  notice: string;
}

export interface StockAnalystInstrumentSearchResponse {
  status: 'ready' | 'no_data';
  instruments: StockAnalystInstrument[];
  notice: string;
}

export type StockAnalystStrategy = 'intraday' | 'swing' | 'equity' | 'long_term';

export interface StockAnalystChatTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface StockAnalystAnalysisResponse {
  analysis_id: string;
  analyzed_at: string;
  question: string;
  instrument: StockAnalystInstrument;
  strategy: {
    strategy: StockAnalystStrategy;
    label: string;
    suitability: string;
    recommendation: string;
    reason: string;
    expected_holding_period: string;
    technical_reference_plan: {
      type: string;
      entry_range: { low: number; high: number };
      target_range: { low: number; high: number };
      stop_loss_reference: number;
      risk_reward_reference: number | null;
      expected_upside_pct_reference: number;
      expected_downside_pct_reference: number;
      disclaimer: string;
    } | null;
    market_forecast: {
      status: string;
      horizon: string;
      upward_probability?: number;
      expected_price?: number;
      expected_price_range?: { low: number; high: number; coverage: number; method: string } | null;
      message?: string | null;
    } | null;
    supporting_signals: { id: string; label: string; polarity: string }[];
  };
  stock_overview: {
    current_price: number | null;
    price_source: string;
    daily_change_pct: number | null;
    market_status: { status: string; as_of: string; note: string };
    data_source: string;
    price_timestamp: string | null;
    quote_timestamp_status: string;
    warning: string | null;
    historical_data_freshness: string;
  };
  technical_analysis: {
    status: string;
    message: string | null;
    daily_candle_count: number;
    latest_daily_bar: string | null;
    trend: string;
    indicators: {
      rsi_14: number | null;
      macd: number | null;
      macd_signal: number | null;
      macd_histogram: number | null;
      sma: Record<string, number | null>;
      ema: Record<string, number | null>;
      bollinger: { upper: number | null; middle: number | null; lower: number | null };
      atr_14: number | null;
      adx_14: number | null;
      support_20: number | null;
      resistance_20: number | null;
      intraday_vwap: number | null;
      intraday_atr_14: number | null;
      volume_latest: number;
      volume_average_20: number;
      volume_ratio_20: number | null;
      volatility_20_daily_pct: number | null;
      momentum_5d_pct: number | null;
      momentum_20d_pct: number | null;
    };
    signals: { id: string; label: string; polarity: string }[];
  };
  historical_data: {
    provider: string;
    daily_timeframe: string;
    daily_bars_available: number;
    recent_daily_ohlcv: { timestamp: string; open: number; high: number; low: number; close: number; volume: number | null }[];
    intraday_interval: string;
    intraday_bars_available: number;
    intraday_last_bar_at: string | null;
    intraday_recent_ohlcv: { timestamp: string; open: number; high: number; low: number; close: number; volume: number | null }[];
    intraday_warning: string | null;
  };
  fundamental_analysis: {
    status: string;
    source: string;
    available_metrics: string[];
    metrics: {
      revenue: number | null;
      profit: number | null;
      eps: number | null;
      roe: number | null;
      roce: number | null;
      debt: number | null;
      debt_to_equity: number | null;
      margins: { net: number | null; operating: number | null; ebitda: number | null };
      valuation: { pe: number | null; pb: number | null };
      operating_cash_flow: number | null;
      growth?: { revenue: number | null; profit: number | null; eps: number | null };
    };
    financial_health: {
      status: string;
      score: number | null;
      label: string;
      recommendation: string;
      score_components: Record<string, { score: number | null; maximum: number; value: number | null }>;
      annual_periods_available: number;
      quarterly_periods_available: number;
      latest_annual_period: string | null;
      latest_quarter_period: string | null;
      rationale: string;
      method: string;
    };
    annual_history: { period: string; revenue: number | null; net_profit: number | null }[];
    quarterly_history: { period: string; revenue: number | null; net_profit: number | null }[];
    quarterly_change: { revenue: number | null; profit: number | null; eps: number | null } | null;
    provider_status: string;
    retrieved_at: string | null;
    missing_metrics: string[];
    message: string | null;
  };
  market_news: {
    status: string;
    lookback_days: number;
    article_count: number;
    analyzed_article_count: number;
    sentiment_label: string;
    sentiment_score: number | null;
    sentiment_model: string;
    articles: {
      title: string;
      summary: string | null;
      source: string;
      url: string | null;
      published_at: string;
      event: string;
      finbert_label: string | null;
      finbert_score: number | null;
    }[];
    message: string | null;
  };
  prediction: {
    status: string;
    model_status?: string;
    market_data?: {
      status: string;
      message: string | null;
      sample_count: number;
      required_sample_count?: number;
      latest_market_time: string | null;
    } | null;
    bullish_probability: number | null;
    bearish_probability: number | null;
    sideways_probability: number | null;
    sideways_status: string;
    model_version?: string;
    validation_status?: string;
    calibration_status?: string;
    out_of_sample_metrics?: Record<string, unknown> | null;
    forecasts?: Record<string, AiStockHorizonForecast>;
    limitations?: string;
    message?: string;
  };
  final_decision: { label: string; reason: string; risk_factors: string[] };
  strategy_comparison: StockAnalystAnalysisResponse['strategy'][];
  ai_explanation: { status: string; provider: string; model: string | null; summary: string; evidence_ids: string[] };
  assistant_message: string;
  news_rag_answer: {
    evidence_status: string;
    answer: string;
    citations: { article_id: string; title: string; source: string; published_at: string; url: string | null }[];
  } | null;
  analysis_log: {
    analysis_id: string;
    started_at: string;
    completed_at: string;
    stages: { stage: string; status: string; duration_ms: number; message: string | null }[];
  };
  disclaimer: string;
}

export type BrokerResource = 'profile' | 'funds' | 'holdings' | 'positions' | 'orders' | 'instruments';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);

  getHealth(): Promise<HealthResponse> {
    return firstValueFrom(this.http.get<HealthResponse>('/api/v1/health'));
  }

  getReadiness(): Promise<ReadinessResponse> {
    return firstValueFrom(this.http.get<ReadinessResponse>('/api/v1/ready'));
  }

  getBrokerResource(resource: BrokerResource): Promise<BrokerResponse> {
    return firstValueFrom(this.http.get<BrokerResponse>(`/api/v1/broker/${resource}`));
  }

  getNews(query: string): Promise<NewsResponse> {
    return firstValueFrom(this.http.get<NewsResponse>('/api/v1/news', {
      params: { query, limit: 25 }
    }));
  }

  askGroundedNewsQuestion(request: {
    symbol: string;
    question: string;
    cutoff?: string;
  }): Promise<GroundedNewsResponse> {
    return firstValueFrom(this.http.post<GroundedNewsResponse>(
      '/api/v1/ai-stock-picks/news/grounded-analysis',
      request
    ));
  }

  getIpos(): Promise<IpoListResponse> {
    return firstValueFrom(this.http.get<IpoListResponse>('/api/v1/market/ipos'));
  }

  getIpo(slug: string): Promise<IpoDetailResponse> {
    return firstValueFrom(this.http.get<IpoDetailResponse>(`/api/v1/market/ipos/${encodeURIComponent(slug)}`));
  }

  getMarketDeals(): Promise<MarketDealsResponse> {
    return firstValueFrom(this.http.get<MarketDealsResponse>('/api/v1/market/deals'));
  }

  getIpoScoreboard(): Promise<IpoScoreboardResponse> {
    return firstValueFrom(this.http.get<IpoScoreboardResponse>('/api/v1/market/scoreboard'));
  }

  getLiveStockQuotes(): Promise<LiveStockQuotesResponse> {
    return firstValueFrom(this.http.get<LiveStockQuotesResponse>('/api/v1/stocks/live'));
  }

  searchStockCatalog(query: string, limit = 20): Promise<StockCatalogResponse> {
    return firstValueFrom(this.http.get<StockCatalogResponse>(
      '/api/v1/stocks/catalog',
      { params: { query, limit } }
    ));
  }

  getStockQuote(symbol: string): Promise<LiveStockQuote> {
    return firstValueFrom(this.http.get<LiveStockQuote>(
      `/api/v1/stocks/quote/${encodeURIComponent(symbol)}`
    ));
  }

  getAiStockQuotes(): Promise<LiveStockQuotesResponse> {
    return firstValueFrom(this.http.get<LiveStockQuotesResponse>('/api/v1/ai-stock-picks/quotes'));
  }

  getStockHistory(symbol: string, limit = 120): Promise<StockHistoryResponse> {
    return firstValueFrom(this.http.get<StockHistoryResponse>(
      `/api/v1/stocks/history/${encodeURIComponent(symbol)}`,
      { params: { limit } }
    ));
  }

  getStockIntraday(symbol: string, interval: '1m' | '5m' | '15m' = '5m'): Promise<StockIntradayResponse> {
    return firstValueFrom(this.http.get<StockIntradayResponse>(
      `/api/v1/stocks/intraday/${encodeURIComponent(symbol)}`,
      { params: { interval } }
    ));
  }

  syncStockHistory(): Promise<StockHistorySyncResponse> {
    return firstValueFrom(this.http.post<StockHistorySyncResponse>('/api/v1/stocks/history/sync', {}));
  }

  syncStockHistoryForSymbol(symbol: string): Promise<StockHistorySyncResponse> {
    return firstValueFrom(this.http.post<StockHistorySyncResponse>(
      `/api/v1/stocks/history/${encodeURIComponent(symbol)}/sync`,
      {}
    ));
  }

  getAiStockPrediction(symbol: string): Promise<AiStockDirectionResponse> {
    return firstValueFrom(this.http.get<AiStockDirectionResponse>(
      `/api/v1/ai-stock-picks/predictions/${encodeURIComponent(symbol)}`
    ));
  }

  getAiStockPredictions(): Promise<AiStockPredictionsResponse> {
    return firstValueFrom(this.http.get<AiStockPredictionsResponse>(
      '/api/v1/ai-stock-picks/predictions'
    ));
  }

  getAiStockOpportunities(thresholdPercent: 50 | 60 | 65 | 70 | 80 = 80): Promise<AiStockOpportunitiesResponse> {
    return firstValueFrom(this.http.get<AiStockOpportunitiesResponse>(
      '/api/v1/ai-stock-picks/opportunities',
      { params: { threshold_percent: thresholdPercent } }
    ));
  }

  trainAiStockModel(symbol: string): Promise<AiStockDirectionResponse> {
    return firstValueFrom(this.http.post<AiStockDirectionResponse>(
      `/api/v1/ai-stock-picks/models/train/${encodeURIComponent(symbol)}`,
      {}
    ));
  }

  getAiStockNewsFeatureImpact(symbol: string, step = 60): Promise<AiStockNewsFeatureImpactResponse> {
    return firstValueFrom(this.http.get<AiStockNewsFeatureImpactResponse>(
      `/api/v1/ai-stock-picks/models/news-impact/${encodeURIComponent(symbol)}`,
      { params: { step } }
    ));
  }

  trainAiStockModels(): Promise<AiStockModelTrainingJobResponse> {
    return firstValueFrom(this.http.post<AiStockModelTrainingJobResponse>(
      '/api/v1/ai-stock-picks/models/train',
      {}
    ));
  }

  getAiStockModelTrainingJob(jobId: string): Promise<AiStockModelTrainingJobResponse> {
    return firstValueFrom(this.http.get<AiStockModelTrainingJobResponse>(
      `/api/v1/ai-stock-picks/models/train/jobs/${encodeURIComponent(jobId)}`
    ));
  }

  getAiPickNews(): Promise<AiPickNewsResponse> {
    return firstValueFrom(this.http.get<AiPickNewsResponse>('/api/v1/ai-stock-picks/news'));
  }

  syncAiPickNews(): Promise<AiPickNewsSyncResponse> {
    return firstValueFrom(this.http.post<AiPickNewsSyncResponse>('/api/v1/ai-stock-picks/news/sync', {}));
  }

  getAiPickSentiment(cutoff?: string): Promise<AiPickSentimentResponse> {
    return firstValueFrom(this.http.get<AiPickSentimentResponse>('/api/v1/ai-stock-picks/sentiment', {
      params: cutoff ? { cutoff } : {}
    }));
  }

  analyzeAiPickSentiment(cutoff?: string): Promise<AiPickSentimentResponse> {
    return firstValueFrom(this.http.post<AiPickSentimentResponse>(
      '/api/v1/ai-stock-picks/sentiment/analyze',
      {},
      { params: cutoff ? { cutoff } : {} }
    ));
  }

  searchStockAnalystInstruments(query: string): Promise<StockAnalystInstrumentSearchResponse> {
    return firstValueFrom(this.http.get<StockAnalystInstrumentSearchResponse>(
      '/api/v1/stock-analyst/instruments',
      { params: { query, limit: 12 } }
    ));
  }

  analyzeStockForChat(
    request: {
      symbol: string;
      exchange: 'NSE' | 'BSE';
      strategy: StockAnalystStrategy;
      question: string;
      conversation: StockAnalystChatTurn[];
    }
  ): Promise<StockAnalystAnalysisResponse> {
    return firstValueFrom(this.http.post<StockAnalystAnalysisResponse>(
      '/api/v1/stock-analyst/analyze',
      request
    ));
  }

  private tradingAlertsHeaders(apiKey: string) {
    return { headers: { 'X-Admin-API-Key': apiKey } };
  }

  getTradingAlertsDashboard(apiKey: string): Promise<TradingAlertDashboard> {
    return firstValueFrom(this.http.get<TradingAlertDashboard>(
      '/api/v1/trading-alerts/dashboard',
      this.tradingAlertsHeaders(apiKey)
    ));
  }

  getTradingAlertPreferences(apiKey: string): Promise<{ admin_user_id: string; preferences: TradingAlertPreference[] }> {
    return firstValueFrom(this.http.get<{ admin_user_id: string; preferences: TradingAlertPreference[] }>(
      '/api/v1/trading-alerts/preferences',
      this.tradingAlertsHeaders(apiKey)
    ));
  }

  saveTradingAlertPreferences(
    apiKey: string,
    request: Omit<TradingAlertPreference, 'user_id' | 'sms_message'>
  ): Promise<TradingAlertPreference> {
    return firstValueFrom(this.http.put<TradingAlertPreference>(
      '/api/v1/trading-alerts/preferences',
      request,
      this.tradingAlertsHeaders(apiKey)
    ));
  }

  generateTradingAlertPredictions(apiKey: string): Promise<{
    id: number;
    trading_date: string;
    generated_at: string;
    data_timestamp: string;
    status: string;
    stocks: TradingAlertSnapshotStock[];
  }> {
    return firstValueFrom(this.http.post<{
      id: number;
      trading_date: string;
      generated_at: string;
      data_timestamp: string;
      status: string;
      stocks: TradingAlertSnapshotStock[];
    }>(
      '/api/v1/trading-alerts/generate',
      {},
      this.tradingAlertsHeaders(apiKey)
    ));
  }

  runTradingAlerts(apiKey: string): Promise<{ status: string; run_id: number; detail: string | null }> {
    return firstValueFrom(this.http.post<{ status: string; run_id: number; detail: string | null }>(
      '/api/v1/trading-alerts/run',
      {},
      this.tradingAlertsHeaders(apiKey)
    ));
  }

  testTradingAlertEmail(apiKey: string): Promise<{ status: string; recipient: string }> {
    return firstValueFrom(this.http.post<{ status: string; recipient: string }>(
      '/api/v1/trading-alerts/email/test',
      {},
      this.tradingAlertsHeaders(apiKey)
    ));
  }

  getTradingAlertWhatsApp(apiKey: string): Promise<TradingAlertWhatsApp> {
    return firstValueFrom(this.http.get<TradingAlertWhatsApp>(
      '/api/v1/trading-alerts/whatsapp',
      this.tradingAlertsHeaders(apiKey)
    ));
  }
}