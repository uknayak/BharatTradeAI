import { Component, OnDestroy, OnInit, inject, signal } from '@angular/core';
import { CurrencyPipe, DatePipe, DecimalPipe, KeyValuePipe, TitleCasePipe } from '@angular/common';
import { HttpErrorResponse } from '@angular/common/http';
import {
  ApiService,
  AiStockDirectionResponse,
  AiStockModelTrainingJobResponse,
  AiStockOpportunitiesResponse,
  AiStockPredictionsResponse,
  AiStockNewsFeatureImpactResponse,
  AiPickFinBertCompany,
  AiPickSentimentResponse,
  GroundedNewsResponse,
  BrokerResource,
  BrokerResponse,
  HealthResponse,
  IpoBoard,
  IpoDetail,
  IpoDetailResponse,
  IpoListResponse,
  IpoScoreboardResponse,
  IpoStatus,
  LiveStockQuote,
  LiveStockQuotesResponse,
  MarketDealsResponse,
  NewsArticle,
  NewsResponse,
  ReadinessResponse,
  StockCatalogInstrument,
  StockHistoryCandle,
  StockHistoryResponse,
  StockIntradayCandle,
  StockIntradayResponse,
  StockAnalystAnalysisResponse,
  StockAnalystChatTurn,
  StockAnalystInstrument,
  StockAnalystStrategy,
  TradingAlertDashboard,
  TradingAlertPreference,
  TradingAlertWhatsApp
} from './core/api.service';

type Section = 'overview' | 'news' | 'stock' | 'ai-picks' | 'analyst-chat' | 'trading-alerts' | 'ipos' | 'account' | 'system';
type BrokerRow = Record<string, unknown>;
type IpoStatusFilter = 'ALL' | IpoStatus;
type IpoBoardFilter = 'ALL' | IpoBoard;
type AiPickExchange = 'ALL' | 'NSE' | 'BSE';
type NewsRecency = 'ALL' | '24H' | '7D';
type StockChartView = 'intraday' | 'daily';

interface StockAnalystConversationMessage extends StockAnalystChatTurn {
  createdAt: Date;
}

interface AiStockPick {
  id: string;
  companyName: string;
  symbol: string;
  exchange: Exclude<AiPickExchange, 'ALL'>;
  sector: string | null;
}

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CurrencyPipe, DatePipe, DecimalPipe, KeyValuePipe, TitleCasePipe],
  templateUrl: './app.component.html',
  styleUrl: './app.component.scss'
})
export class AppComponent implements OnInit, OnDestroy {
  private readonly api = inject(ApiService);
  private newsRequestId = 0;

  readonly section = signal<Section>('overview');
  readonly health = signal<HealthResponse | null>(null);
  readonly readiness = signal<ReadinessResponse | null>(null);
  readonly statusLoading = signal(true);
  readonly statusError = signal('');
  readonly lastUpdated = signal<Date | null>(null);
  readonly activeResource = signal<BrokerResource>('funds');
  readonly brokerResponse = signal<BrokerResponse | null>(null);
  readonly brokerLoading = signal(false);
  readonly brokerError = signal('');
  readonly newsQuery = signal('India business stocks');
  readonly newsResponse = signal<NewsResponse | null>(null);
  readonly newsLoading = signal(false);
  readonly newsError = signal('');
  readonly newsSourceFilter = signal('ALL');
  readonly newsCompanyFilter = signal('ALL');
  readonly newsRecencyFilter = signal<NewsRecency>('ALL');
  readonly groundedNewsSymbol = signal('RELIANCE');
  readonly groundedNewsQuestion = signal('');
  readonly groundedNewsResponse = signal<GroundedNewsResponse | null>(null);
  readonly groundedNewsLoading = signal(false);
  readonly groundedNewsError = signal('');
  readonly ragNewsStocks = [
    { symbol: 'RELIANCE', name: 'Reliance Industries' },
    { symbol: 'HDFCBANK', name: 'HDFC Bank' },
    { symbol: 'TCS', name: 'Tata Consultancy Services' },
    { symbol: 'INFY', name: 'Infosys' },
    { symbol: 'ICICIBANK', name: 'ICICI Bank' },
    { symbol: 'SBIN', name: 'State Bank of India' },
    { symbol: 'ITC', name: 'ITC' },
    { symbol: 'LT', name: 'Larsen & Toubro' },
    { symbol: 'BHARTIARTL', name: 'Bharti Airtel' },
    { symbol: 'AXISBANK', name: 'Axis Bank' }
  ];
  readonly ipoLoading = signal(false);
  readonly ipoError = signal('');
  readonly ipoList = signal<IpoListResponse | null>(null);
  readonly ipoDeals = signal<MarketDealsResponse | null>(null);
  readonly ipoScoreboard = signal<IpoScoreboardResponse | null>(null);
  readonly ipoDisclaimer = signal('');
  readonly selectedIpoSlug = signal('');
  readonly ipoDetailResponse = signal<IpoDetailResponse | null>(null);
  readonly ipoDetailLoading = signal(false);
  readonly ipoDetailError = signal('');
  readonly ipoDealsError = signal('');
  readonly ipoScoreboardError = signal('');
  readonly ipoStatusFilter = signal<IpoStatusFilter>('ALL');
  readonly ipoBoardFilter = signal<IpoBoardFilter>('ALL');
  readonly ipoSearchQuery = signal('');
  private ipoLoaded = false;
  readonly stockQuotes = signal<LiveStockQuotesResponse | null>(null);
  readonly stockLoading = signal(false);
  readonly stockError = signal('');
  readonly stockSearch = signal('');
  readonly stockCatalogResults = signal<StockCatalogInstrument[]>([]);
  readonly stockCatalogTotal = signal(0);
  readonly stockCatalogLoading = signal(false);
  readonly stockCatalogError = signal('');
  readonly stockCatalogNotice = signal('');
  readonly expandedStockQuotes = signal<Record<string, LiveStockQuote>>({});
  readonly stockQuoteLoadingSymbol = signal('');
  private stockCatalogSearchTimer: ReturnType<typeof setTimeout> | null = null;
  private stockCatalogRequestId = 0;
  readonly selectedStockSymbol = signal('');
  readonly stockChartView = signal<StockChartView>('intraday');
  readonly stockIntraday = signal<StockIntradayResponse | null>(null);
  readonly stockDailyHistory = signal<StockHistoryResponse | null>(null);
  readonly stockChartLoading = signal(false);
  readonly stockChartError = signal('');
  private stockChartRequestId = 0;
  private stockRefreshTimer: ReturnType<typeof setInterval> | null = null;
  private stockQuoteMode: 'stock' | 'ai-picks' | null = null;
  private stockQuoteReloadPending = false;
  private gemmaExplanationRefreshTimer: ReturnType<typeof setTimeout> | null = null;
  readonly aiPickExchange = signal<AiPickExchange>('ALL');
  readonly aiPickSector = signal('ALL');
  readonly aiPickMinProbability = signal(0);
  readonly selectedAiPickId = signal('');
  readonly aiUniverseSearchQuery = signal('');
  readonly aiUniverseSearchResults = signal<StockCatalogInstrument[]>([]);
  readonly aiUniverseSearchLoading = signal(false);
  readonly aiUniverseSearchError = signal('');
  readonly aiUniverseSearchNotice = signal('');
  readonly expandedAiStockPicks = signal<AiStockPick[]>([]);
  private aiUniverseSearchTimer: ReturnType<typeof setTimeout> | null = null;
  private aiUniverseSearchRequestId = 0;
  readonly aiStockHistory = signal<StockHistoryResponse | null>(null);
  readonly aiHistoryLoading = signal(false);
  readonly aiHistorySyncing = signal(false);
  readonly aiHistoryError = signal('');
  readonly aiHistoryNotice = signal('');
  private aiHistoryRequestId = 0;
  readonly aiStockPredictions = signal<Record<string, AiStockDirectionResponse>>({});
  readonly aiPredictionLoading = signal(false);
  readonly aiPredictionList = signal<AiStockPredictionsResponse | null>(null);
  readonly aiStockOpportunities = signal<AiStockOpportunitiesResponse | null>(null);
  readonly aiOpportunitiesLoading = signal(false);
  readonly aiOpportunitiesError = signal('');
  readonly aiOpportunityThresholdPercent = signal<50 | 60 | 65 | 70 | 80>(80);
  readonly forecastHorizons = [
    { key: '1d', label: 'Next trading session' },
    { key: '5d', label: 'Next 5 trading days' },
    { key: '30d', label: 'Next 30 trading days' }
  ] as const;
  readonly aiModelTraining = signal(false);
  readonly aiModelTrainingNotice = signal('');
  readonly aiPredictionError = signal('');
  private aiPredictionRequestId = 0;
  readonly aiPickSentiment = signal<AiPickSentimentResponse | null>(null);
  readonly aiPickSentimentLoading = signal(false);
  readonly aiPickSentimentAnalyzing = signal(false);
  readonly aiPickSentimentError = signal('');
  readonly aiPickNewsImpact = signal<AiStockNewsFeatureImpactResponse | null>(null);
  readonly aiPickNewsImpactLoading = signal(false);
  readonly aiPickNewsImpactError = signal('');
  readonly aiPickNewsSyncing = signal(false);
  readonly aiPickNewsError = signal('');
  readonly aiPickNewsNotice = signal('');
  readonly stockAnalystSymbol = signal('');
  readonly stockAnalystExchange = signal<'NSE' | 'BSE'>('NSE');
  readonly stockAnalystStrategy = signal<StockAnalystStrategy>('swing');
  readonly stockAnalystQuestion = signal('');
  readonly stockAnalystSearchResults = signal<StockAnalystInstrument[]>([]);
  readonly stockAnalystConversation = signal<StockAnalystConversationMessage[]>([]);
  readonly stockAnalystAnalysis = signal<StockAnalystAnalysisResponse | null>(null);
  readonly stockAnalystLoading = signal(false);
  readonly stockAnalystTraining = signal(false);
  readonly stockAnalystTrainingNotice = signal('');
  readonly stockAnalystError = signal('');
  private stockAnalystSearchTimer: ReturnType<typeof setTimeout> | null = null;
  private stockAnalystSearchRequestId = 0;
  readonly tradingAlertsApiKey = signal('');
  readonly tradingAlertsPreference = signal<TradingAlertPreference | null>(null);
  readonly tradingAlertsDashboard = signal<TradingAlertDashboard | null>(null);
  readonly tradingAlertsWhatsApp = signal<TradingAlertWhatsApp | null>(null);
  readonly tradingAlertsLoading = signal(false);
  readonly tradingAlertsError = signal('');
  readonly tradingAlertsNotice = signal('');

  readonly resources: { id: BrokerResource; label: string }[] = [
    { id: 'funds', label: 'Funds' },
    { id: 'holdings', label: 'Holdings' },
    { id: 'positions', label: 'Positions' },
    { id: 'orders', label: 'Orders' },
    { id: 'profile', label: 'Profile' },
    { id: 'instruments', label: 'Instruments' }
  ];

  ngOnInit(): void {
    void this.refreshStatus();
  }

  ngOnDestroy(): void {
    this.stopStockRefresh();
    this.stopGemmaExplanationRefresh();
    if (this.stockAnalystSearchTimer) clearTimeout(this.stockAnalystSearchTimer);
    if (this.stockCatalogSearchTimer) clearTimeout(this.stockCatalogSearchTimer);
    if (this.aiUniverseSearchTimer) clearTimeout(this.aiUniverseSearchTimer);
  }

  async refreshStatus(): Promise<void> {
    this.statusLoading.set(true);
    this.statusError.set('');

    const [healthResult, readinessResult] = await Promise.allSettled([
      this.api.getHealth(),
      this.api.getReadiness()
    ]);

    if (healthResult.status === 'fulfilled') {
      this.health.set(healthResult.value);
    } else {
      this.statusError.set('Could not reach the API. Confirm that the FastAPI server is running.');
    }

    if (readinessResult.status === 'fulfilled') {
      this.readiness.set(readinessResult.value);
    } else if (!this.statusError()) {
      this.statusError.set('Readiness check failed. The API may still be starting.');
    }

    this.lastUpdated.set(new Date());
    this.statusLoading.set(false);
  }

  setSection(section: Section): void {
    this.section.set(section);
    if (section === 'stock' || section === 'ai-picks') {
      if (!this.stockRefreshTimer) {
        this.stockRefreshTimer = setInterval(() => void this.loadStockQuotes(), 60_000);
      }
      void this.loadStockQuotes();
    } else {
      this.stopStockRefresh();
      this.stopGemmaExplanationRefresh();
    }
    if (section === 'ai-picks') {
      void this.loadAiStockOpportunities();
      this.refreshSelectedAiPickHistory();
      if (!this.aiPickSentiment() && !this.aiPickSentimentLoading()) {
        void this.loadAiPickSentiment();
      }
    }
    if (section === 'account' && !this.brokerResponse() && !this.brokerLoading()) {
      void this.loadResource(this.activeResource());
    }
    if (section === 'news' && !this.newsResponse() && !this.newsLoading()) {
      void this.searchNews();
    }
    if (section === 'ipos' && !this.ipoLoaded && !this.ipoLoading()) {
      void this.loadIpoDashboard();
    }
    if (section === 'trading-alerts' && !this.tradingAlertsDashboard() && !this.tradingAlertsLoading()) {
      this.ensureTradingAlertPreference();
      this.tradingAlertsNotice.set('Enter the configured TRADING_ALERTS_API_KEY to open the management dashboard.');
    }
  }

  async loadTradingAlertsDashboard(preserveNotice = false): Promise<void> {
    if (!this.tradingAlertsApiKey().trim()) {
      this.tradingAlertsError.set('Enter the configured Trading Alerts admin API key.');
      return;
    }
    this.tradingAlertsLoading.set(true);
    this.tradingAlertsError.set('');
    try {
      const apiKey = this.tradingAlertsApiKey().trim();
      const [dashboard, preferences] = await Promise.all([
        this.api.getTradingAlertsDashboard(apiKey),
        this.api.getTradingAlertPreferences(apiKey)
      ]);
      this.tradingAlertsDashboard.set(dashboard);
      const preference = preferences.preferences.find(item => item.user_id === preferences.admin_user_id);
      if (preference) this.tradingAlertsPreference.set(preference);
      else this.ensureTradingAlertPreference();
      if (!preserveNotice) this.tradingAlertsNotice.set('');
    } catch (error: unknown) {
      this.tradingAlertsError.set(this.apiErrorMessage(error, 'The Trading Alerts dashboard could not be opened.'));
    } finally {
      this.tradingAlertsLoading.set(false);
    }
  }

  async saveTradingAlertsPreferences(): Promise<void> {
    const current = this.tradingAlertsPreference();
    if (!current) return;
    this.tradingAlertsLoading.set(true);
    this.tradingAlertsError.set('');
    try {
      const { user_id: _userId, sms_message: _smsMessage, ...request } = current;
      const saved = await this.api.saveTradingAlertPreferences(this.tradingAlertsApiKey().trim(), request);
      this.tradingAlertsPreference.set(saved);
      this.tradingAlertsNotice.set('Notification preferences saved. Email delivery requires explicit consent.');
      await this.loadTradingAlertsDashboard(true);
    } catch (error: unknown) {
      this.tradingAlertsError.set(this.apiErrorMessage(error, 'Notification preferences could not be saved.'));
    } finally {
      this.tradingAlertsLoading.set(false);
    }
  }

  updateTradingAlertPreference(field: keyof TradingAlertPreference, value: string | boolean): void {
    const current = this.tradingAlertsPreference();
    if (!current) return;
    this.tradingAlertsPreference.set({ ...current, [field]: value } as TradingAlertPreference);
  }

  ensureTradingAlertPreference(): void {
    if (!this.tradingAlertsPreference()) {
      this.tradingAlertsPreference.set({
        user_id: 'local-admin',
        email: null,
        mobile_number: null,
        email_enabled: false,
        whatsapp_enabled: false,
        sms_enabled: false,
        notification_time: '08:45',
        trading_days_only: true,
        consent_given: false,
        active: true,
        sms_message: 'Automated SMS delivery is currently unavailable under the free messaging policy.'
      });
    }
  }

  async generateTradingAlertPredictions(): Promise<void> {
    await this.runTradingAlertAction('generate');
  }

  async runTradingAlerts(): Promise<void> {
    await this.runTradingAlertAction('run');
  }

  async testTradingAlertEmail(): Promise<void> {
    await this.runTradingAlertAction('email');
  }

  async prepareTradingAlertWhatsApp(): Promise<void> {
    if (!this.tradingAlertsApiKey().trim()) {
      this.tradingAlertsError.set('Enter the configured Trading Alerts admin API key.');
      return;
    }
    this.tradingAlertsLoading.set(true);
    this.tradingAlertsError.set('');
    try {
      const result = await this.api.getTradingAlertWhatsApp(this.tradingAlertsApiKey().trim());
      this.tradingAlertsWhatsApp.set(result);
      this.tradingAlertsNotice.set(result.notice);
      window.open(result.url, '_blank', 'noopener,noreferrer');
      await this.loadTradingAlertsDashboard(true);
    } catch (error: unknown) {
      this.tradingAlertsError.set(this.apiErrorMessage(error, 'WhatsApp message could not be prepared.'));
    } finally {
      this.tradingAlertsLoading.set(false);
    }
  }

  private async runTradingAlertAction(action: 'generate' | 'run' | 'email'): Promise<void> {
    if (!this.tradingAlertsApiKey().trim()) {
      this.tradingAlertsError.set('Enter the configured Trading Alerts admin API key.');
      return;
    }
    this.tradingAlertsLoading.set(true);
    this.tradingAlertsError.set('');
    try {
      if (action === 'generate') {
        await this.api.generateTradingAlertPredictions(this.tradingAlertsApiKey().trim());
        this.tradingAlertsNotice.set('A fresh snapshot for calibrated upward probabilities strictly above 60% was generated.');
      } else if (action === 'run') {
        const result = await this.api.runTradingAlerts(this.tradingAlertsApiKey().trim());
        this.tradingAlertsNotice.set(`Scheduler run finished with status: ${result.status}.`);
      } else {
        const result = await this.api.testTradingAlertEmail(this.tradingAlertsApiKey().trim());
        this.tradingAlertsNotice.set(`Test email sent to ${result.recipient}.`);
      }
      await this.loadTradingAlertsDashboard(true);
    } catch (error: unknown) {
      this.tradingAlertsError.set(this.apiErrorMessage(error, 'The Trading Alerts action could not be completed.'));
    } finally {
      this.tradingAlertsLoading.set(false);
    }
  }

  private apiErrorMessage(error: unknown, fallback: string): string {
    return error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
      ? error.error.detail
      : fallback;
  }

  searchStockAnalystInstruments(query: string): void {
    if (query.trim().toUpperCase() !== this.stockAnalystSymbol().trim().toUpperCase()) {
      this.clearStockAnalystContext();
    }
    this.stockAnalystSymbol.set(query);
    if (this.stockAnalystSearchTimer) clearTimeout(this.stockAnalystSearchTimer);
    this.stockAnalystSearchResults.set([]);
    const normalized = query.trim();
    const requestId = ++this.stockAnalystSearchRequestId;
    if (normalized.length < 2) {
      this.stockAnalystSearchResults.set([]);
      return;
    }
    this.stockAnalystSearchTimer = setTimeout(() => {
      void this.api.searchStockAnalystInstruments(normalized)
        .then(response => {
          if (requestId === this.stockAnalystSearchRequestId && this.stockAnalystSymbol().trim() === normalized) {
            this.stockAnalystSearchResults.set(response.instruments);
          }
        })
        .catch((error: unknown) => {
          if (requestId === this.stockAnalystSearchRequestId) this.stockAnalystSearchResults.set([]);
          if (requestId === this.stockAnalystSearchRequestId && error instanceof HttpErrorResponse) {
            this.stockAnalystError.set('Stock suggestions are temporarily unavailable. You can still enter a supported symbol.');
          }
        });
    }, 250);
  }

  selectStockAnalystInstrument(instrument: StockAnalystInstrument): void {
    if (
      this.stockAnalystSymbol().trim().toUpperCase() !== instrument.symbol ||
      this.stockAnalystExchange() !== instrument.exchange
    ) {
      this.clearStockAnalystContext();
    }
    this.stockAnalystSymbol.set(instrument.symbol);
    this.stockAnalystExchange.set(instrument.exchange);
    this.stockAnalystSearchResults.set([]);
    this.stockAnalystError.set('');
    this.stockAnalystTrainingNotice.set('');
  }

  setStockAnalystStrategy(value: string): void {
    if (value === 'intraday' || value === 'swing' || value === 'equity' || value === 'long_term') {
      if (value !== this.stockAnalystStrategy()) {
        this.stockAnalystAnalysis.set(null);
        this.stockAnalystError.set('');
        this.stockAnalystTrainingNotice.set('');
      }
      this.stockAnalystStrategy.set(value);
    }
  }

  setStockAnalystExchange(value: string): void {
    if (value !== 'NSE' && value !== 'BSE') return;
    if (value !== this.stockAnalystExchange()) this.clearStockAnalystContext();
    this.stockAnalystExchange.set(value);
  }

  private clearStockAnalystContext(): void {
    this.stockAnalystConversation.set([]);
    this.stockAnalystAnalysis.set(null);
    this.stockAnalystError.set('');
    this.stockAnalystTrainingNotice.set('');
  }

  selectAndAnalyzeStockStrategy(value: string): void {
    if (this.stockAnalystLoading()) return;
    this.setStockAnalystStrategy(value);
    if (this.stockAnalystSymbol().trim()) {
      this.stockAnalystQuestion.set(`Reassess this stock for the ${value.replace('_', ' ')} strategy.`);
      void this.submitStockAnalystQuestion();
    }
  }

  async submitStockAnalystQuestion(): Promise<void> {
    if (this.stockAnalystLoading() || this.stockAnalystTraining()) return;
    const symbol = this.stockAnalystSymbol().trim().toUpperCase();
    const question = this.stockAnalystQuestion().trim() || 'Analyze this stock using the selected strategy.';
    if (!symbol) {
      this.stockAnalystError.set('Enter or choose an NSE/BSE stock before starting the analysis.');
      return;
    }
    const previousTurns = this.stockAnalystConversation()
      .slice(-8)
      .map(({ role, content }) => ({ role, content }));
    this.stockAnalystConversation.update(messages => [
      ...messages,
      { role: 'user', content: question, createdAt: new Date() }
    ]);
    this.stockAnalystQuestion.set('');
    this.stockAnalystError.set('');
    this.stockAnalystTrainingNotice.set('');
    this.stockAnalystLoading.set(true);
    try {
      const analysis = await this.api.analyzeStockForChat({
        symbol,
        exchange: this.stockAnalystExchange(),
        strategy: this.stockAnalystStrategy(),
        question,
        conversation: previousTurns
      });
      this.stockAnalystAnalysis.set(analysis);
      this.stockAnalystConversation.update(messages => [
        ...messages,
        { role: 'assistant', content: analysis.assistant_message, createdAt: new Date(analysis.analyzed_at) }
      ]);
    } catch (error: unknown) {
      const message = error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
        ? error.error.detail
        : 'The analysis could not be completed. Check the API and market-data connection, then try again.';
      this.stockAnalystError.set(message);
      this.stockAnalystConversation.update(messages => [
        ...messages,
        { role: 'assistant', content: message, createdAt: new Date() }
      ]);
    } finally {
      this.stockAnalystLoading.set(false);
    }
  }

  async trainStockAnalystModel(): Promise<void> {
    const analysis = this.stockAnalystAnalysis();
    if (!analysis || this.stockAnalystLoading() || this.stockAnalystTraining()) return;

    this.stockAnalystTraining.set(true);
    this.stockAnalystTrainingNotice.set('Training and validating this stock model. This may take a few minutes.');
    this.stockAnalystError.set('');
    try {
      const result = await this.api.trainAiStockModel(analysis.instrument.symbol);
      if (result.status !== 'ready') {
        this.stockAnalystTrainingNotice.set(
          result.message || `Model training did not pass validation (${result.validation_status || result.status}).`
        );
        return;
      }

      const refreshed = await this.api.analyzeStockForChat({
        symbol: analysis.instrument.symbol,
        exchange: analysis.instrument.exchange,
        strategy: analysis.strategy.strategy,
        question: analysis.question || 'Analyze this stock using the selected strategy.',
        conversation: this.stockAnalystConversation()
          .slice(-8)
          .map(({ role, content }) => ({ role, content }))
      });
      this.stockAnalystAnalysis.set(refreshed);
      this.stockAnalystConversation.update(messages => {
        const assistantOffset = [...messages].reverse().findIndex(message => message.role === 'assistant');
        if (assistantOffset < 0) return messages;
        const assistantIndex = messages.length - 1 - assistantOffset;
        return messages.map((message, index) => index === assistantIndex
          ? { ...message, content: refreshed.assistant_message }
          : message);
      });
      this.stockAnalystTrainingNotice.set(
        refreshed.prediction.bullish_probability === null
          ? `Training completed, but this model did not produce a validated probability: ${refreshed.prediction.message || refreshed.prediction.model_status || 'validation unavailable'}.`
          : 'Model passed validation. The analysis and prediction have been refreshed.'
      );
    } catch (error: unknown) {
      this.stockAnalystTrainingNotice.set(
        error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
          ? error.error.detail
          : 'Model training could not complete. Check the API logs and stored daily market history, then retry.'
      );
    } finally {
      this.stockAnalystTraining.set(false);
    }
  }

  setAiPickExchange(value: string): void {
    if (value === 'ALL' || value === 'NSE' || value === 'BSE') {
      this.aiPickExchange.set(value);
      this.refreshSelectedAiPickHistory();
    }
  }

  setAiPickSector(value: string): void {
    if (value === 'ALL' || this.aiPickSectors.includes(value)) {
      this.aiPickSector.set(value);
      this.refreshSelectedAiPickHistory();
    }
  }

  setAiPickMinProbability(value: string): void {
    const probability = Number(value);
    if ([0, 60, 65, 70, 80].includes(probability)) {
      this.aiPickMinProbability.set(probability);
      this.refreshSelectedAiPickHistory();
    }
  }

  resetAiPickFilters(): void {
    this.aiPickExchange.set('ALL');
    this.aiPickSector.set('ALL');
    this.aiPickMinProbability.set(0);
    this.refreshSelectedAiPickHistory();
  }

  get filteredAiStockPicks(): AiStockPick[] {
    return this.aiStockPicks.filter(pick =>
      (this.aiPickExchange() === 'ALL' || pick.exchange === this.aiPickExchange()) &&
      (this.aiPickSector() === 'ALL' || pick.sector === this.aiPickSector()) &&
      (this.aiPickMinProbability() === 0 ||
        (this.aiPickPrediction(pick.symbol)?.status === 'ready' &&
          (this.aiPickPrediction(pick.symbol)?.upward_probability ?? 0) * 100 >= this.aiPickMinProbability()))
    ).sort((left, right) => {
      const leftPrediction = this.aiPickPrediction(left.symbol);
      const rightPrediction = this.aiPickPrediction(right.symbol);
      const leftReady = leftPrediction?.status === 'ready';
      const rightReady = rightPrediction?.status === 'ready';
      if (leftReady !== rightReady) return leftReady ? -1 : 1;
      if (leftReady && rightReady) {
        return (rightPrediction?.upward_probability ?? 0) - (leftPrediction?.upward_probability ?? 0);
      }
      return left.companyName.localeCompare(right.companyName);
    });
  }

  get aiStockPicks(): AiStockPick[] {
    const predictions = this.aiPredictionList()?.predictions ?? [];
    const picks = new Map<string, AiStockPick>();
    for (const prediction of predictions) {
      picks.set(prediction.symbol, {
        id: prediction.symbol,
        companyName: prediction.company_name ?? prediction.symbol,
        symbol: prediction.symbol,
        exchange: prediction.exchange === 'BSE' ? 'BSE' : 'NSE',
        sector: prediction.sector ?? null
      });
    }
    for (const quote of this.stockRows) {
      if (!picks.has(quote.symbol)) {
        picks.set(quote.symbol, {
          id: quote.symbol,
          companyName: quote.name,
          symbol: quote.symbol,
          exchange: quote.exchange === 'BSE' ? 'BSE' : 'NSE',
          sector: this.aiPickPrediction(quote.symbol)?.sector ?? null
        });
      }
    }
    for (const pick of this.expandedAiStockPicks()) {
      picks.set(pick.symbol, pick);
    }
    return [...picks.values()];
  }

  get aiQuotesWithPriceCount(): number {
    return this.stockRows.filter(quote => typeof quote.lastPrice === 'number' && Number.isFinite(quote.lastPrice)).length;
  }

  get aiPickSectors(): string[] {
    return [...new Set(this.aiStockPicks.map(pick => pick.sector).filter((sector): sector is string => !!sector))].sort();
  }

  get selectedAiStockPick(): AiStockPick | null {
    const picks = this.filteredAiStockPicks;
    return picks.find(pick => pick.id === this.selectedAiPickId()) ?? picks[0] ?? null;
  }

  selectAiStockPick(id: string): void {
    if (this.filteredAiStockPicks.some(pick => pick.id === id)) {
      this.selectedAiPickId.set(id);
      void this.loadAiStockHistory(id);
    }
  }

  aiPickPrediction(symbol: string): AiStockDirectionResponse | null {
    return this.aiStockPredictions()[symbol] ?? null;
  }

  aiPickForecastLabel(prediction: AiStockDirectionResponse | null): string {
    if (prediction?.trend_classification) {
      return `5-session trend: ${prediction.trend_classification}`;
    }
    if (prediction?.status === 'ready') {
      return `Next-session direction: ${prediction.direction ?? 'unavailable'}`;
    }
    return prediction ? 'Trend forecast unavailable' : 'Forecast loading';
  }

  async loadAiStockPrediction(symbol: string): Promise<void> {
    const requestId = ++this.aiPredictionRequestId;
    this.aiPredictionLoading.set(true);
    this.aiPredictionError.set('');
    try {
      const result = await this.api.getAiStockPrediction(symbol);
      if (requestId === this.aiPredictionRequestId) {
        this.aiStockPredictions.update(current => ({ ...current, [symbol]: result }));
      }
    } catch (error: unknown) {
      if (requestId === this.aiPredictionRequestId) {
        this.aiPredictionError.set(
          error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
            ? error.error.detail
            : 'The validated stock prediction could not be loaded. Check the API connection.'
        );
      }
    } finally {
      if (requestId === this.aiPredictionRequestId) this.aiPredictionLoading.set(false);
    }
  }

  async loadAiStockPredictions(): Promise<void> {
    if (this.aiPredictionLoading()) return;
    this.aiPredictionLoading.set(true);
    this.aiPredictionError.set('');
    try {
      const response = await this.api.getAiStockPredictions();
      this.aiPredictionList.set(response);
      this.aiStockPredictions.set(
        Object.fromEntries(response.predictions.map(prediction => [prediction.symbol, prediction]))
      );
    } catch (error: unknown) {
      this.aiPredictionError.set(
        error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
          ? error.error.detail
          : 'Validated stock-model statuses could not be loaded. Check the API connection.'
      );
    } finally {
      this.aiPredictionLoading.set(false);
    }
  }

  async refreshAiStockAnalysis(): Promise<void> {
    await Promise.all([
      this.loadStockQuotes(),
      this.loadAiStockOpportunities(),
      this.loadAiPickSentiment()
    ]);
    this.refreshSelectedAiPickHistory();
  }

  async loadAiStockOpportunities(): Promise<void> {
    if (this.aiOpportunitiesLoading()) return;
    const requestedThreshold = this.aiOpportunityThresholdPercent();
    this.aiOpportunitiesLoading.set(true);
    this.aiOpportunitiesError.set('');
    try {
      const response = await this.api.getAiStockOpportunities(requestedThreshold);
      if (this.aiOpportunityThresholdPercent() === requestedThreshold) {
        this.aiStockOpportunities.set(response);
        this.scheduleGemmaExplanationRefresh(response);
        this.aiPredictionList.set({
          status: response.model_statuses.length ? 'ready' : 'no_data',
          provider: response.provider,
          updated_at: response.generated_at,
          predictions: response.model_statuses,
          notice: response.notice
        });
        this.aiStockPredictions.set(
          Object.fromEntries(response.model_statuses.map(prediction => [prediction.symbol, prediction]))
        );
      }
    } catch (error: unknown) {
      if (this.aiOpportunityThresholdPercent() === requestedThreshold) {
        this.aiStockOpportunities.set(null);
        this.aiOpportunitiesError.set(
          error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
            ? error.error.detail
            : 'Validated stock opportunities could not be calculated. Check the market-data and prediction services.'
        );
      }
    } finally {
      this.aiOpportunitiesLoading.set(false);
      if (this.aiOpportunityThresholdPercent() !== requestedThreshold) {
        void this.loadAiStockOpportunities();
      }
    }
  }

  aiOpportunityExclusionSummary(): { label: string; count: number }[] {
    const screening = this.aiStockOpportunities();
    if (!screening) return [];

    const thresholdPercent = Math.round(screening.threshold * 100);
    const labels: Record<string, string> = {
      model_not_validated: 'No calibrated, out-of-sample validated model',
      [`below_strict_${thresholdPercent}_percent_threshold`]: `Probability did not exceed ${thresholdPercent}%`,
      daily_history_stale_or_invalid: 'Daily history is stale or invalid',
      live_quote_stale_or_incomplete: 'Live quote is stale or incomplete',
      technical_history_incomplete: 'Technical history is incomplete'
    };
    const modelStatusLabels: Record<string, string> = {
      not_trained: 'Model has not been trained and validated',
      stale_data: 'Daily market history is stale',
      insufficient_data: 'Daily market history is insufficient or unavailable',
      unavailable: 'Model service is unavailable'
    };
    const statusesBySymbol = new Map(
      screening.model_statuses.map(prediction => [prediction.symbol, prediction.status])
    );
    const counts = new Map<string, number>();
    for (const exclusion of screening.exclusion_reasons) {
      const label = exclusion.reason === 'model_not_validated'
        ? modelStatusLabels[statusesBySymbol.get(exclusion.symbol) ?? ''] ?? labels[exclusion.reason]
        : labels[exclusion.reason] ?? 'Other validation checks';
      counts.set(label, (counts.get(label) ?? 0) + 1);
    }

    return Array.from(counts, ([label, count]) => ({ label, count }));
  }

  aiOpportunityNeedsHistorySync(): boolean {
    return this.aiStockOpportunities()?.model_statuses.some(
      prediction => prediction.status === 'stale_data'
    ) ?? false;
  }

  setAiOpportunityThreshold(value: string): void {
    const threshold = Number(value);
    if (threshold === 50 || threshold === 60 || threshold === 65 || threshold === 70 || threshold === 80) {
      this.aiOpportunityThresholdPercent.set(threshold);
      this.aiStockOpportunities.set(null);
      void this.loadAiStockOpportunities();
    }
  }

  private scheduleGemmaExplanationRefresh(response: AiStockOpportunitiesResponse): void {
    this.stopGemmaExplanationRefresh();
    if (
      this.section() !== 'ai-picks' ||
      !response.opportunities.some(item => item.gemma_explanation.status === 'pending')
    ) {
      return;
    }
    this.gemmaExplanationRefreshTimer = setTimeout(() => {
      this.gemmaExplanationRefreshTimer = null;
      void this.loadAiStockOpportunities();
    }, 15_000);
  }

  private stopGemmaExplanationRefresh(): void {
    if (this.gemmaExplanationRefreshTimer) {
      clearTimeout(this.gemmaExplanationRefreshTimer);
      this.gemmaExplanationRefreshTimer = null;
    }
  }

  async trainAiStockModel(): Promise<void> {
    if (this.aiHistorySyncing()) return;
    const pick = this.selectedAiStockPick;
    if (!pick || this.aiModelTraining()) return;
    this.aiPredictionRequestId += 1;
    this.aiPredictionLoading.set(false);
    this.aiModelTraining.set(true);
    this.aiPredictionError.set('');
    this.aiModelTrainingNotice.set('');
    try {
      const result = await this.api.trainAiStockModel(pick.symbol);
      const prediction = result.prediction ?? result;
      this.aiStockPredictions.update(current => ({ ...current, [pick.symbol]: prediction }));
      await this.loadAiStockOpportunities();
    } catch (error: unknown) {
      this.aiPredictionError.set(
        error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
          ? error.error.detail
          : 'Model training failed. Confirm the model dependencies and stored history, then retry.'
      );
    } finally {
      this.aiModelTraining.set(false);
    }
  }

  async trainAiStockModels(): Promise<void> {
    if (this.aiModelTraining() || this.aiHistorySyncing()) return;
    this.aiPredictionRequestId += 1;
    this.aiPredictionLoading.set(false);
    this.aiModelTraining.set(true);
    this.aiPredictionError.set('');
    this.aiModelTrainingNotice.set('');
    try {
      let job: AiStockModelTrainingJobResponse = await this.api.trainAiStockModels();
      while (job.status === 'queued' || job.status === 'running') {
        this.updateAiStockTrainingResults(job);
        this.aiModelTrainingNotice.set(
          `Training and validating stock models: ${job.completed_count} / ${job.total_count} complete.`
        );
        await new Promise(resolve => setTimeout(resolve, 2000));
        job = await this.api.getAiStockModelTrainingJob(job.job_id);
      }
      this.updateAiStockTrainingResults(job);
      if (job.status === 'failed') {
        this.aiPredictionError.set(job.message || 'Watchlist model training failed.');
      } else {
        const blocked = job.predictions.filter(item => item.status !== 'ready');
        const summary = `${job.trained_count} model(s) trained; ${job.reused_count} validated model(s) reused.`;
        this.aiModelTrainingNotice.set(blocked.length
          ? `${summary} No probability is shown for: ${blocked.map(item => `${item.symbol} (${item.status})`).join(', ')}.`
          : summary);
        await this.loadAiStockOpportunities();
      }
    } catch (error: unknown) {
      this.aiPredictionError.set(
        error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
          ? error.error.detail
          : 'Watchlist training failed. Confirm the model dependencies and stored history, then retry.'
      );
    } finally {
      this.aiModelTraining.set(false);
    }
  }

  private updateAiStockTrainingResults(job: AiStockModelTrainingJobResponse): void {
    if (job.predictions.length) {
      const updates = Object.fromEntries(
          job.predictions.map(item => [item.symbol, item.prediction ?? item])
      );
      this.aiStockPredictions.update(current => ({ ...current, ...updates }));
    }
  }

  aiPickCompanyNews(symbol: string): AiPickFinBertCompany | null {
    return this.aiPickSentiment()?.companies.find(company => company.symbol === symbol) ?? null;
  }

  aiPickNewsImpactFor(symbol: string): AiStockNewsFeatureImpactResponse | null {
    const result = this.aiPickNewsImpact();
    return result?.symbol === symbol ? result : null;
  }

  async evaluateAiPickNewsImpact(symbol: string): Promise<void> {
    if (this.aiPickNewsImpactLoading()) return;
    this.aiPickNewsImpactLoading.set(true);
    this.aiPickNewsImpactError.set('');
    this.aiPickNewsImpact.set(null);
    try {
      this.aiPickNewsImpact.set(await this.api.getAiStockNewsFeatureImpact(symbol));
    } catch (error: unknown) {
      this.aiPickNewsImpactError.set(
        error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
          ? error.error.detail
          : 'The news-feature comparison could not be completed. Check the API and stored market data.'
      );
    } finally {
      this.aiPickNewsImpactLoading.set(false);
    }
  }

  async loadAiPickSentiment(): Promise<void> {
    if (this.aiPickSentimentLoading()) return;
    this.aiPickSentimentLoading.set(true);
    this.aiPickSentimentError.set('');
    try {
      this.aiPickSentiment.set(await this.api.getAiPickSentiment());
    } catch (error: unknown) {
      if (error instanceof HttpErrorResponse && typeof error.error?.detail === 'string') {
        this.aiPickSentimentError.set(error.error.detail);
      } else {
        this.aiPickSentimentError.set('Stored FinBERT sentiment could not be loaded. Check the API connection.');
      }
    } finally {
      this.aiPickSentimentLoading.set(false);
    }
  }

  async analyzeAiPickSentiment(): Promise<void> {
    if (this.aiPickSentimentAnalyzing()) return;
    this.aiPickSentimentAnalyzing.set(true);
    this.aiPickSentimentError.set('');
    try {
      this.aiPickSentiment.set(await this.api.analyzeAiPickSentiment());
    } catch (error: unknown) {
      if (error instanceof HttpErrorResponse && typeof error.error?.detail === 'string') {
        this.aiPickSentimentError.set(error.error.detail);
      } else {
        this.aiPickSentimentError.set('FinBERT analysis could not be completed. Check model dependencies and try again.');
      }
    } finally {
      this.aiPickSentimentAnalyzing.set(false);
    }
    await this.loadAiStockOpportunities();
  }

  async syncAiPickNews(): Promise<void> {
    if (this.aiPickNewsSyncing()) return;
    this.aiPickNewsSyncing.set(true);
    this.aiPickNewsError.set('');
    this.aiPickNewsNotice.set('');
    try {
      const result = await this.api.syncAiPickNews();
      this.aiPickNewsNotice.set(result.status === 'ok'
        ? `Company news refreshed for ${result.syncedSymbols.length} symbols from ${result.provider}.`
        : `Company news refreshed with warnings: ${result.warnings.join(' · ')}`);
    } catch (error: unknown) {
      if (error instanceof HttpErrorResponse && typeof error.error?.detail === 'string') {
        this.aiPickNewsError.set(error.error.detail);
      } else {
        this.aiPickNewsError.set('Configured news sources could not be reached. Check the API connection and retry later.');
      }
    } finally {
      this.aiPickNewsSyncing.set(false);
    }
    await this.analyzeAiPickSentiment();
  }

  aiPickLiveQuote(pick: AiStockPick): LiveStockQuote | null {
    return this.expandedStockQuotes()[pick.symbol]
      ?? this.stockQuotes()?.quotes.find(quote => quote.symbol === pick.symbol)
      ?? null;
  }

  searchAiUniverse(value: string): void {
    this.aiUniverseSearchQuery.set(value);
    if (this.aiUniverseSearchTimer) clearTimeout(this.aiUniverseSearchTimer);
    const query = value.trim();
    const requestId = ++this.aiUniverseSearchRequestId;
    this.aiUniverseSearchError.set('');
    this.aiUniverseSearchNotice.set('');
    if (query.length < 2) {
      this.aiUniverseSearchResults.set([]);
      this.aiUniverseSearchLoading.set(false);
      return;
    }
    this.aiUniverseSearchLoading.set(true);
    this.aiUniverseSearchTimer = setTimeout(() => {
      void this.api.searchStockCatalog(query, 12)
        .then(response => {
          if (requestId === this.aiUniverseSearchRequestId && this.aiUniverseSearchQuery().trim() === query) {
            this.aiUniverseSearchResults.set(response.instruments);
            this.aiUniverseSearchNotice.set(
              [response.warning, response.persistenceWarning].filter((item): item is string => !!item).join(' ')
            );
          }
        })
        .catch((error: unknown) => {
          if (requestId === this.aiUniverseSearchRequestId) {
            this.aiUniverseSearchResults.set([]);
            this.aiUniverseSearchError.set(this.apiErrorMessage(error, 'The expanded NSE universe could not be searched.'));
          }
        })
        .finally(() => {
          if (requestId === this.aiUniverseSearchRequestId) this.aiUniverseSearchLoading.set(false);
        });
    }, 250);
  }

  async addAiUniverseStock(instrument: StockCatalogInstrument): Promise<void> {
    const pick: AiStockPick = {
      id: instrument.symbol,
      companyName: instrument.name,
      symbol: instrument.symbol,
      exchange: 'NSE',
      sector: null
    };
    this.expandedAiStockPicks.update(current =>
      current.some(item => item.symbol === pick.symbol) ? current : [...current, pick]
    );
    this.selectedAiPickId.set(pick.id);
    this.aiUniverseSearchError.set('');

    const quoteRequest = this.api.getStockQuote(pick.symbol)
      .then(quote => this.expandedStockQuotes.update(current => ({ ...current, [quote.symbol]: quote })))
      .catch((error: unknown) => {
        this.aiUniverseSearchError.set(this.apiErrorMessage(error, `A live quote is unavailable for ${pick.symbol}.`));
      });
    await Promise.all([quoteRequest, this.loadAiStockPrediction(pick.symbol)]);
    void this.loadAiStockHistory(pick.id);
  }

  get aiPickHistoryRows(): StockHistoryCandle[] {
    return [...(this.aiStockHistory()?.candles ?? [])].reverse().slice(0, 30);
  }

  async syncAiStockHistory(): Promise<void> {
    if (
      this.aiHistorySyncing()
      || this.aiModelTraining()
      || this.aiPredictionLoading()
      || this.aiOpportunitiesLoading()
      || this.stockLoading()
    ) return;
    this.aiHistorySyncing.set(true);
    this.aiHistoryError.set('');
    this.aiHistoryNotice.set('');
    this.aiModelTrainingNotice.set('');
    try {
      const selectedSymbol = this.selectedAiStockPick?.symbol;
      const isExpandedStock = !!selectedSymbol
        && this.expandedAiStockPicks().some(pick => pick.symbol === selectedSymbol);
      const result = isExpandedStock && selectedSymbol
        ? await this.api.syncStockHistoryForSymbol(selectedSymbol)
        : await this.api.syncStockHistory();
      this.aiHistoryNotice.set(result.status === 'ok'
        ? `Daily history updated for ${result.syncedSymbols.length} symbols.`
        : `History updated with warnings: ${result.warnings.join(' · ')}`);
      const refreshes: Promise<unknown>[] = [
        this.loadStockQuotes(),
        this.loadAiStockOpportunities()
      ];
      if (selectedSymbol) {
        refreshes.push(this.loadAiStockHistory(selectedSymbol));
        if (isExpandedStock) refreshes.push(this.loadAiStockPrediction(selectedSymbol));
      }
      await Promise.all(refreshes);
      this.aiModelTrainingNotice.set(
        'History was refreshed and model statuses were rechecked. This sync does not train models automatically.'
      );
    } catch (error: unknown) {
      if (error instanceof HttpErrorResponse && typeof error.error?.detail === 'string') {
        this.aiHistoryError.set(error.error.detail);
      } else {
        this.aiHistoryError.set('Yahoo Finance history sync could not be completed. Check the API connection and retry later.');
      }
    } finally {
      this.aiHistorySyncing.set(false);
    }
  }

  private refreshSelectedAiPickHistory(): void {
    const selected = this.selectedAiStockPick;
    if (selected && this.selectedAiPickId() !== selected.id) {
      this.selectedAiPickId.set(selected.id);
    }
    if (selected) {
      void this.loadAiStockHistory(selected.id);
    } else {
      this.aiStockHistory.set(null);
    }
  }

  private async loadAiStockHistory(id: string): Promise<void> {
    const pick = this.aiStockPicks.find(item => item.id === id);
    if (!pick) return;
    const requestId = ++this.aiHistoryRequestId;
    this.aiHistoryLoading.set(true);
    this.aiHistoryError.set('');
    try {
      const history = await this.api.getStockHistory(pick.symbol);
      if (this.selectedAiPickId() === id && requestId === this.aiHistoryRequestId) {
        this.aiStockHistory.set(history);
      }
    } catch (error: unknown) {
      if (this.selectedAiPickId() === id && requestId === this.aiHistoryRequestId) {
        if (error instanceof HttpErrorResponse && typeof error.error?.detail === 'string') {
          this.aiHistoryError.set(error.error.detail);
        } else {
          this.aiHistoryError.set('Stored daily market history could not be loaded. Check the API connection.');
        }
        this.aiStockHistory.set(null);
      }
    } finally {
      if (requestId === this.aiHistoryRequestId) {
        this.aiHistoryLoading.set(false);
      }
    }
  }

  async loadStockQuotes(): Promise<void> {
    const requestedMode = this.section() === 'ai-picks' ? 'ai-picks' : 'stock';
    if (this.stockLoading()) {
      if (this.stockQuoteMode !== requestedMode) this.stockQuoteReloadPending = true;
      return;
    }

    this.stockLoading.set(true);
    this.stockQuoteMode = requestedMode;
    this.stockError.set('');
    try {
      const quotes = requestedMode === 'ai-picks'
        ? await this.api.getAiStockQuotes()
        : await this.api.getLiveStockQuotes();
      this.stockQuotes.set(quotes);
      if (this.section() === 'stock') {
        const equities = quotes.quotes.filter(quote => quote.type === 'EQUITY');
        if (!equities.some(quote => quote.symbol === this.selectedStockSymbol())) {
          this.selectedStockSymbol.set(equities[0]?.symbol ?? '');
        }
        if (this.selectedStockSymbol()) void this.loadStockChart();
      }
      if (this.section() === 'ai-picks' && !this.aiHistorySyncing()) {
        void this.loadAiStockOpportunities();
      }
      if (this.section() === 'ai-picks' && !this.selectedAiPickId() && this.aiStockPicks.length) {
        this.selectedAiPickId.set(this.aiStockPicks[0].id);
        this.refreshSelectedAiPickHistory();
      }
    } catch (error: unknown) {
      this.stockQuotes.update(current => current ? { ...current, cacheStatus: 'stale' } : null);
      if (error instanceof HttpErrorResponse && typeof error.error?.detail === 'string') {
        this.stockError.set(error.error.detail);
      } else {
        this.stockError.set('Public Yahoo Finance quotes could not be loaded. Check the API connection and retry.');
      }
    } finally {
      this.stockLoading.set(false);
      if (this.stockQuoteReloadPending) {
        this.stockQuoteReloadPending = false;
        if (this.stockQuoteMode !== (this.section() === 'ai-picks' ? 'ai-picks' : 'stock')) {
          void this.loadStockQuotes();
        }
      }
    }
  }

  get stockIndices(): LiveStockQuote[] {
    return (this.stockQuotes()?.quotes ?? []).filter(quote => quote.type === 'INDEX');
  }

  get stockRows(): LiveStockQuote[] {
    const quotes = new Map(
      (this.stockQuotes()?.quotes ?? [])
        .filter(quote => quote.type === 'EQUITY')
        .map(quote => [quote.symbol, quote])
    );
    for (const quote of Object.values(this.expandedStockQuotes())) quotes.set(quote.symbol, quote);
    return [...quotes.values()];
  }

  get filteredStockRows(): LiveStockQuote[] {
    const query = this.stockSearch().trim().toLowerCase();
    return this.stockRows.filter(quote =>
      !query || `${quote.symbol} ${quote.name}`.toLowerCase().includes(query)
    );
  }

  get selectedStockQuote(): LiveStockQuote | null {
    return this.stockRows.find(quote => quote.symbol === this.selectedStockSymbol()) ?? null;
  }

  get stockChartCandles(): (StockIntradayCandle | StockHistoryCandle)[] {
    return this.stockChartView() === 'intraday'
      ? this.stockIntraday()?.candles ?? []
      : this.stockDailyHistory()?.candles ?? [];
  }

  get stockChartPolyline(): string {
    const candles = this.stockChartCandles.filter(candle => Number.isFinite(candle.close));
    if (candles.length < 2) return '';
    const prices = candles.map(candle => candle.close);
    const min = Math.min(...prices);
    const max = Math.max(...prices);
    const spread = max - min || 1;
    return prices.map((price, index) => {
      const x = 8 + (index / (prices.length - 1)) * 784;
      const y = 12 + ((max - price) / spread) * 176;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  }

  get stockChartRangeStats(): { low: number; high: number; changePct: number | null } | null {
    const closes = this.stockChartCandles
      .map(candle => candle.close)
      .filter(price => Number.isFinite(price));
    if (!closes.length) return null;
    const first = closes[0];
    const last = closes[closes.length - 1];
    return {
      low: Math.min(...closes),
      high: Math.max(...closes),
      changePct: first > 0 ? ((last - first) / first) * 100 : null
    };
  }

  get stockChartLastTime(): string | null {
    const candles = this.stockChartCandles;
    return candles.length ? candles[candles.length - 1].timestamp : null;
  }

  get stockChartFreshness(): string {
    return this.stockChartView() === 'intraday'
      ? this.stockIntraday()?.freshness ?? 'unavailable'
      : this.stockDailyHistory()?.freshness ?? 'unavailable';
  }

  quoteAgeSeconds(quote: LiveStockQuote): number | null {
    if (!quote.timestamp) return null;
    const timestamp = Date.parse(quote.timestamp);
    return Number.isFinite(timestamp) ? Math.max(0, Math.floor((Date.now() - timestamp) / 1000)) : null;
  }

  get isWithinIndianTradingHours(): boolean {
    const parts = new Intl.DateTimeFormat('en-GB', {
      timeZone: 'Asia/Kolkata',
      weekday: 'short',
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23'
    }).formatToParts(new Date());
    const values = Object.fromEntries(parts.map(part => [part.type, part.value]));
    const minuteOfDay = Number(values['hour']) * 60 + Number(values['minute']);
    return ['Mon', 'Tue', 'Wed', 'Thu', 'Fri'].includes(values['weekday']) &&
      minuteOfDay >= 9 * 60 + 15 && minuteOfDay < 15 * 60 + 30;
  }

  openStockAnalystForSelectedStock(): void {
    const quote = this.selectedStockQuote;
    if (!quote || quote.type !== 'EQUITY') return;
    this.stockAnalystSymbol.set(quote.symbol);
    this.stockAnalystExchange.set(quote.exchange === 'BSE' ? 'BSE' : 'NSE');
    this.stockAnalystQuestion.set('Analyze this stock using the selected strategy.');
    this.clearStockAnalystContext();
    this.setSection('analyst-chat');
  }

  updateStockSearch(value: string): void {
    this.stockSearch.set(value);
    if (this.stockCatalogSearchTimer) clearTimeout(this.stockCatalogSearchTimer);
    const query = value.trim();
    const requestId = ++this.stockCatalogRequestId;
    if (query.length < 2) {
      this.stockCatalogResults.set([]);
      this.stockCatalogTotal.set(0);
      this.stockCatalogError.set('');
      this.stockCatalogNotice.set('');
      this.stockCatalogLoading.set(false);
      return;
    }
    this.stockCatalogLoading.set(true);
    this.stockCatalogTotal.set(0);
    this.stockCatalogError.set('');
    this.stockCatalogNotice.set('');
    this.stockCatalogSearchTimer = setTimeout(() => {
      void this.api.searchStockCatalog(query, 20)
        .then(response => {
          if (requestId !== this.stockCatalogRequestId || this.stockSearch().trim() !== query) return;
          this.stockCatalogResults.set(response.instruments);
          this.stockCatalogTotal.set(response.total);
          this.stockCatalogNotice.set(
            [response.warning, response.persistenceWarning].filter((item): item is string => !!item).join(' ')
          );
        })
        .catch((error: unknown) => {
          if (requestId !== this.stockCatalogRequestId) return;
          this.stockCatalogResults.set([]);
          this.stockCatalogError.set(this.apiErrorMessage(error, 'The NSE stock catalog could not be loaded.'));
        })
        .finally(() => {
          if (requestId === this.stockCatalogRequestId) this.stockCatalogLoading.set(false);
        });
    }, 250);
  }

  async loadCatalogStockQuote(instrument: StockCatalogInstrument): Promise<void> {
    this.stockQuoteLoadingSymbol.set(instrument.symbol);
    this.stockError.set('');
    try {
      const quote = await this.api.getStockQuote(instrument.symbol);
      this.expandedStockQuotes.update(current => ({ ...current, [quote.symbol]: quote }));
      this.setSelectedStockSymbol(quote.symbol);
    } catch (error: unknown) {
      this.stockError.set(this.apiErrorMessage(error, `A live Yahoo Finance quote is unavailable for ${instrument.symbol}.`));
    } finally {
      this.stockQuoteLoadingSymbol.set('');
    }
  }

  setSelectedStockSymbol(symbol: string): void {
    if (this.stockRows.some(quote => quote.symbol === symbol)) {
      if (symbol !== this.selectedStockSymbol()) {
        this.stockIntraday.set(null);
        this.stockDailyHistory.set(null);
      }
      this.selectedStockSymbol.set(symbol);
      void this.loadStockChart();
    }
  }

  setStockChartView(view: string): void {
    if (view === 'intraday' || view === 'daily') {
      this.stockChartView.set(view);
      void this.loadStockChart();
    }
  }

  async loadStockChart(): Promise<void> {
    const symbol = this.selectedStockSymbol();
    if (!symbol) return;
    const requestId = ++this.stockChartRequestId;
    this.stockChartLoading.set(true);
    this.stockChartError.set('');
    try {
      if (this.stockChartView() === 'intraday') {
        const result = await this.api.getStockIntraday(symbol, '5m');
        if (requestId === this.stockChartRequestId) this.stockIntraday.set(result);
      } else {
        const result = await this.api.getStockHistory(symbol, 500);
        if (requestId === this.stockChartRequestId) this.stockDailyHistory.set(result);
      }
    } catch (error: unknown) {
      if (requestId === this.stockChartRequestId) {
        if (this.stockChartView() === 'intraday') {
          this.stockIntraday.update(current => current ? {
            ...current,
            freshness: 'stale',
            warning: 'The latest intraday refresh failed; showing the previous bars.'
          } : null);
        } else {
          this.stockDailyHistory.update(current => current ? { ...current, freshness: 'stale' } : null);
        }
        this.stockChartError.set(error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
          ? error.error.detail
          : `Yahoo Finance ${this.stockChartView()} bars could not be loaded.`);
      }
    } finally {
      if (requestId === this.stockChartRequestId) this.stockChartLoading.set(false);
    }
  }

  private stopStockRefresh(): void {
    if (this.stockRefreshTimer) {
      clearInterval(this.stockRefreshTimer);
      this.stockRefreshTimer = null;
    }
  }

  async loadIpoDashboard(): Promise<void> {
    this.ipoLoading.set(true);
    this.ipoError.set('');
    this.ipoDealsError.set('');
    this.ipoScoreboardError.set('');

    const [iposResult, dealsResult, scoreboardResult] = await Promise.allSettled([
      this.api.getIpos(),
      this.api.getMarketDeals(),
      this.api.getIpoScoreboard()
    ]);

    if (iposResult.status === 'fulfilled') {
      this.ipoList.set(iposResult.value);
      this.ipoDisclaimer.set(iposResult.value.disclaimer);
      const selectedSlug = this.selectedIpoSlug();
      if (!selectedSlug || !iposResult.value.ipos.some(ipo => ipo.slug === selectedSlug)) {
        this.selectedIpoSlug.set(iposResult.value.ipos[0]?.slug ?? '');
      }
    } else {
      this.ipoError.set('IPO listings could not be loaded. Check the API connection and try again.');
    }

    if (dealsResult.status === 'fulfilled') {
      this.ipoDeals.set(dealsResult.value);
      if (!this.ipoDisclaimer()) this.ipoDisclaimer.set(dealsResult.value.disclaimer);
    } else {
      this.ipoDealsError.set('Bulk and block deals could not be loaded.');
    }

    if (scoreboardResult.status === 'fulfilled') {
      this.ipoScoreboard.set(scoreboardResult.value);
      if (!this.ipoDisclaimer()) this.ipoDisclaimer.set(scoreboardResult.value.disclaimer);
    } else {
      this.ipoScoreboardError.set('The IPO listing-performance scoreboard could not be loaded.');
    }

    this.ipoLoaded = iposResult.status === 'fulfilled';
    this.ipoLoading.set(false);

    const selectedSlug = this.selectedIpoSlug();
    if (selectedSlug) {
      await this.loadIpoDetail(selectedSlug);
    }
  }

  async selectIpo(slug: string): Promise<void> {
    this.selectedIpoSlug.set(slug);
    await this.loadIpoDetail(slug);
  }

  async loadIpoDetail(slug: string): Promise<void> {
    if (!slug) {
      this.ipoDetailResponse.set(null);
      return;
    }

    this.ipoDetailLoading.set(true);
    this.ipoDetailError.set('');
    this.ipoDetailResponse.set(null);
    try {
      const response = await this.api.getIpo(slug);
      if (this.selectedIpoSlug() !== slug) return;
      this.ipoDetailResponse.set(response);
      if (!this.ipoDisclaimer()) this.ipoDisclaimer.set(response.disclaimer);
    } catch {
      if (this.selectedIpoSlug() === slug) {
        this.ipoDetailError.set('IPO details could not be loaded. Try again in a minute.');
      }
    } finally {
      if (this.selectedIpoSlug() === slug) this.ipoDetailLoading.set(false);
    }
  }

  setIpoStatusFilter(value: string): void {
    switch (value) {
      case 'ALL':
      case 'UPCOMING':
      case 'OPEN':
      case 'CLOSED':
      case 'LISTED':
        this.ipoStatusFilter.set(value);
        break;
    }
  }

  setIpoBoardFilter(value: string): void {
    if (value === 'ALL' || value === 'MAINBOARD' || value === 'SME') {
      this.ipoBoardFilter.set(value);
    }
  }

  updateIpoSearchQuery(value: string): void {
    this.ipoSearchQuery.set(value);
  }

  get filteredIpos() {
    const statusPriority: Record<IpoStatus, number> = { OPEN: 0, UPCOMING: 1, CLOSED: 2, LISTED: 3 };
    return (this.ipoList()?.ipos ?? []).filter(ipo =>
      (this.ipoStatusFilter() === 'ALL' || ipo.status === this.ipoStatusFilter()) &&
      (this.ipoBoardFilter() === 'ALL' || ipo.board === this.ipoBoardFilter()) &&
      [ipo.name, ipo.slug, ipo.symbol ?? '', ipo.sector ?? '']
        .some(value => value.toLowerCase().includes(this.ipoSearchQuery().trim().toLowerCase()))
    ).sort((left, right) => statusPriority[left.status] - statusPriority[right.status] ||
      (left.openDate ?? '').localeCompare(right.openDate ?? ''));
  }

  get selectedIpo(): IpoDetail | null {
    const detail = this.ipoDetailResponse()?.ipo;
    return detail?.slug === this.selectedIpoSlug() ? detail : null;
  }

  get ipoStatusCounts(): Record<IpoStatus, number> {
    const ipos = this.ipoList()?.ipos ?? [];
    return {
      UPCOMING: ipos.filter(ipo => ipo.status === 'UPCOMING').length,
      OPEN: ipos.filter(ipo => ipo.status === 'OPEN').length,
      CLOSED: ipos.filter(ipo => ipo.status === 'CLOSED').length,
      LISTED: ipos.filter(ipo => ipo.status === 'LISTED').length
    };
  }

  formatMarketDate(value: string | null | undefined, includeTime = false): string {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return '—';
    return new Intl.DateTimeFormat('en-IN', {
      timeZone: 'Asia/Kolkata',
      day: '2-digit',
      month: 'short',
      year: 'numeric',
      ...(includeTime ? { hour: '2-digit', minute: '2-digit' } : {})
    }).format(date);
  }

  async searchNews(): Promise<void> {
    const requestId = ++this.newsRequestId;
    this.newsLoading.set(true);
    this.newsError.set('');

    try {
      const response = await this.api.getNews(this.newsQuery().trim());
      if (requestId !== this.newsRequestId) return;
      this.newsResponse.set(response);
      if (this.newsSourceFilter() !== 'ALL' &&
        !response.articles.some(article => article.source === this.newsSourceFilter())) {
        this.newsSourceFilter.set('ALL');
      }
      if (this.newsCompanyFilter() !== 'ALL' &&
        !response.articles.some(article =>
          article.listings.some(listing => listing.symbol === this.newsCompanyFilter())
        )) {
        this.newsCompanyFilter.set('ALL');
      }
    } catch (error: unknown) {
      if (requestId !== this.newsRequestId) return;
      if (error instanceof HttpErrorResponse && error.status === 503) {
        this.newsError.set(typeof error.error?.detail === 'string' ? error.error.detail : 'The free news provider is rate-limiting searches. Wait before trying again.');
      } else if (error instanceof HttpErrorResponse && error.status === 502) {
        this.newsError.set(typeof error.error?.detail === 'string' ? error.error.detail : 'The current news provider did not respond. Try again later.');
      } else {
        this.newsError.set('The free news service could not be reached. Check your internet connection and try again.');
      }

    } finally {
      if (requestId === this.newsRequestId) this.newsLoading.set(false);
    }
  }

  setGroundedNewsSymbol(value: string): void {
    if (this.ragNewsStocks.some(stock => stock.symbol === value)) {
      this.groundedNewsSymbol.set(value);
      this.groundedNewsResponse.set(null);
    }
  }

  openGroundedNewsForAiPick(symbol: string): void {
    if (!this.ragNewsStocks.some(stock => stock.symbol === symbol)) return;
    this.setGroundedNewsSymbol(symbol);
    this.updateGroundedNewsQuestion(
      `Summarize recent news about ${symbol}, including positive and negative developments.`
    );
    this.setSection('news');
  }

  updateGroundedNewsQuestion(value: string): void {
    this.groundedNewsQuestion.set(value);
    this.groundedNewsResponse.set(null);
  }

  async askGroundedNewsQuestion(): Promise<void> {
    const question = this.groundedNewsQuestion().trim();
    if (!question || this.groundedNewsLoading()) return;
    this.groundedNewsLoading.set(true);
    this.groundedNewsError.set('');
    this.groundedNewsResponse.set(null);
    try {
      this.groundedNewsResponse.set(await this.api.askGroundedNewsQuestion({
        symbol: this.groundedNewsSymbol(),
        question
      }));
    } catch (error: unknown) {
      this.groundedNewsError.set(
        error instanceof HttpErrorResponse && typeof error.error?.detail === 'string'
          ? error.error.detail
          : 'Grounded news analysis could not be completed. Check the API, Ollama, and embedding-model setup.'
      );
    } finally {
      this.groundedNewsLoading.set(false);
    }
  }

  updateNewsQuery(value: string): void {
    this.newsQuery.set(value);
  }

  setNewsSource(value: string): void {
    this.newsSourceFilter.set(value);
  }

  setNewsCompany(value: string): void {
    this.newsCompanyFilter.set(value);
  }

  setNewsRecency(value: string): void {
    if (value === 'ALL' || value === '24H' || value === '7D') {
      this.newsRecencyFilter.set(value);
    }
  }

  get newsSources(): string[] {
    return [...new Set((this.newsResponse()?.articles ?? [])
      .map(article => article.source)
      .filter((source): source is string => Boolean(source)))].sort();
  }

  get newsCompanies(): { symbol: string; name: string }[] {
    const companies = new Map<string, string>();
    for (const article of this.newsResponse()?.articles ?? []) {
      for (const listing of article.listings) companies.set(listing.symbol, listing.name);
    }
    return [...companies].map(([symbol, name]) => ({ symbol, name }))
      .sort((left, right) => left.name.localeCompare(right.name));
  }

  get newsEvidenceStats(): {
    publisherCount: number;
    providerLabelCount: number;
    providerToneCount: number;
    keywordEstimateCount: number;
  } {
    const articles = this.newsResponse()?.articles ?? [];
    return {
      publisherCount: new Set(
        articles.map(article => article.source.trim().toLocaleLowerCase()).filter(Boolean)
      ).size,
      providerLabelCount: articles.filter(article => article.sentiment_source === 'provider').length,
      providerToneCount: articles.filter(article => article.sentiment_source === 'provider_tone').length,
      keywordEstimateCount: articles.filter(article => article.sentiment_source === 'keyword_heuristic').length
    };
  }

  get filteredNewsArticles() {
    const cutoff = this.newsRecencyFilter() === '24H'
      ? Date.now() - 24 * 60 * 60 * 1000
      : this.newsRecencyFilter() === '7D' ? Date.now() - 7 * 24 * 60 * 60 * 1000 : null;
    return (this.newsResponse()?.articles ?? []).filter(article => {
      const matchesSource = this.newsSourceFilter() === 'ALL' || article.source === this.newsSourceFilter();
      const matchesCompany = this.newsCompanyFilter() === 'ALL' ||
        article.listings.some(listing => listing.symbol === this.newsCompanyFilter());
      if (!matchesSource || !matchesCompany) return false;
      if (cutoff === null) return true;
      const published = article.published_at ? Date.parse(article.published_at) : NaN;
      return Number.isFinite(published) && published >= cutoff;
    });
  }

  newsWhyItMatters(article: NewsArticle): string | null {
    const companyNames = article.listings.map(listing => listing.name);
    const subjects = [...new Set(companyNames)].join(', ');
    if (!subjects || article.event === 'GENERAL') return null;
    const eventContext: Record<string, string> = {
      EARNINGS: 'results-related coverage; check the original report for reported figures.',
      MERGER_ACQUISITION: 'merger or acquisition-related coverage; review the source for transaction details.',
      REGULATORY: 'regulatory coverage that may warrant review of the original announcement.',
      CONTRACT: 'contract or partnership-related coverage; confirm details in the original source.',
      MACRO: 'macro or policy coverage that may affect broader market context.',
      DIVIDEND: 'corporate action-related coverage; verify dates and terms in the source.',
      LITIGATION: 'legal or investigation-related coverage; refer to the original source for status.',
      MANAGEMENT: 'management-related coverage; verify the reported change in the original source.'
    };
    const context = eventContext[article.event];
    return context ? `${subjects}: ${context}` : null;
  }

  async loadResource(resource: BrokerResource): Promise<void> {
    this.activeResource.set(resource);
    this.brokerLoading.set(true);
    this.brokerError.set('');
    this.brokerResponse.set(null);

    try {
      this.brokerResponse.set(await this.api.getBrokerResource(resource));
    } catch {
      this.brokerError.set('Unable to load broker data. Check the API and broker configuration.');
    } finally {
      this.brokerLoading.set(false);
    }
  }

  get readinessChecks(): { name: string; status: string; detail: string }[] {
    return Object.entries(this.readiness()?.checks ?? {}).map(([name, check]) => ({
      name: name.replaceAll('_', ' '),
      status: check.status,
      detail: check.detail ?? ''
    }));
  }

  get brokerRows(): BrokerRow[] {
    let value: unknown = this.brokerResponse()?.data;

    while (this.isRecord(value) && Object.hasOwn(value, 'data')) {
      value = value['data'];
    }

    if (Array.isArray(value)) {
      return value.filter((item): item is BrokerRow => this.isRecord(item));
    }

    if (this.isRecord(value)) {
      return Object.entries(value).map(([field, fieldValue]) => ({ field, value: fieldValue }));
    }

    return value === undefined || value === null ? [] : [{ value }];
  }

  get brokerColumns(): string[] {
    if (this.brokerRows.length === 0) {
      return [];
    }

    return Object.hasOwn(this.brokerRows[0], 'field')
      ? ['field', 'value']
      : Object.keys(this.brokerRows[0]).slice(0, 6);
  }

  formatValue(value: unknown): string {
    if (value === null || value === undefined || value === '') {
      return '—';
    }

    return typeof value === 'object' ? JSON.stringify(value) : String(value);
  }

  private isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
  }
}