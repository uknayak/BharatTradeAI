import pytest

from config.settings import settings
from config.settings import (
    Settings,
    production_configuration_errors,
    validate_production_configuration,
)


def test_settings_loads():
    assert settings.app_name == "BharatTradeAI"


def test_ollama_model_setting_accepts_ollama_model_and_legacy_name():
    preferred_name = Settings(_env_file=None, OLLAMA_MODEL="gemma3:latest")
    legacy_name = Settings(_env_file=None, MODEL_NAME="gemma3:latest")

    assert preferred_name.model_name == "gemma3:latest"
    assert legacy_name.model_name == "gemma3:latest"


def test_non_production_configuration_does_not_apply_commercial_release_gate():
    local_settings = Settings(_env_file=None, environment="development")

    assert production_configuration_errors(local_settings) == []
    validate_production_configuration(local_settings)


def test_production_configuration_fails_closed_until_auth_and_data_rights_are_ready():
    production_settings = Settings(
        _env_file=None,
        environment="production",
        database_url="postgresql://app:password@localhost:5432/bharattradeai",
        secret_key="a-unique-production-secret-with-more-than-32-characters",
        commercial_data_rights_confirmed=True,
    )

    errors = production_configuration_errors(production_settings)

    assert errors == [
        "application authentication and per-user authorization are not implemented"
    ]
    with pytest.raises(RuntimeError, match="Production startup blocked"):
        validate_production_configuration(production_settings)


def test_production_configuration_reports_unconfirmed_release_requirements():
    production_settings = Settings(_env_file=None, environment="production")

    errors = production_configuration_errors(production_settings)

    assert any("data rights" in error for error in errors)
    assert any("SECRET_KEY" in error for error in errors)
    assert any("DATABASE_URL" in error for error in errors)
    assert any("authentication" in error for error in errors)
