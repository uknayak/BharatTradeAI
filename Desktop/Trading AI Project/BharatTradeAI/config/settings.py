from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "BharatTradeAI"
    environment: str = "development"
    log_level: str = "INFO"

    postgres_db: str = "bharattradeai"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_url: str = "postgresql://postgres:postgres@localhost:5432/bharattradeai"

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    nse_base_url: str = "https://www.nseindia.com"
    bse_base_url: str = "https://www.bseindia.com"
    news_data_api_key: str = ""
    trading_alerts_api_key: str = ""
    trading_alerts_admin_user_id: str = "local-admin"
    trading_alerts_schedule_hour: int = 8
    trading_alerts_schedule_minute: int = 30
    trading_alerts_holidays: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from_email: str = ""
    smtp_use_tls: bool = True
    smtp_use_ssl: bool = False

    discord_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    broker_provider: str = "upstox"
    upstox_api_key: str = ""
    upstox_api_secret: str = ""
    upstox_redirect_uri: str = ""
    upstox_code: str = ""
    upstox_access_token: str = ""

    llm_provider: str = "ollama"
    model_name: str = Field(
        default="gemma3:latest",
        validation_alias=AliasChoices("OLLAMA_MODEL", "MODEL_NAME"),
    )
    ollama_base_url: str = "http://localhost:11434"
    rag_embedding_model: str = "nomic-embed-text"
    rag_vector_store_path: Path = BASE_DIR / ".data" / "rag" / "chroma"

    secret_key: str = "change-me-in-production"
    commercial_data_rights_confirmed: bool = False

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        extra="ignore",
        protected_namespaces=("settings_",),
    )


settings = Settings()


AUTHENTICATION_INTEGRATION_READY = False
DEFAULT_SECRET_KEY = "change-me-in-production"
DEFAULT_DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/bharattradeai"


def production_configuration_errors(config: Settings = settings) -> list[str]:
    if config.environment.strip().casefold() not in {"prod", "production"}:
        return []

    errors = []
    if not AUTHENTICATION_INTEGRATION_READY:
        errors.append("application authentication and per-user authorization are not implemented")
    if not config.commercial_data_rights_confirmed:
        errors.append("commercial market/news data rights have not been confirmed")
    if (
        config.secret_key == DEFAULT_SECRET_KEY
        or len(config.secret_key) < 32
    ):
        errors.append("SECRET_KEY must be replaced with a unique value of at least 32 characters")
    if not config.database_url.casefold().startswith(("postgresql://", "postgresql+")):
        errors.append("DATABASE_URL must use PostgreSQL in production")
    elif config.database_url == DEFAULT_DATABASE_URL:
        errors.append("DATABASE_URL must not use the development default credentials")
    return errors


def validate_production_configuration(config: Settings = settings) -> None:
    errors = production_configuration_errors(config)
    if errors:
        raise RuntimeError(
            "Production startup blocked: " + "; ".join(errors) + "."
        )
