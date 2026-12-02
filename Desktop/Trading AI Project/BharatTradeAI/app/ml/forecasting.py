"""Chronological multi-horizon direction and price-range forecasts."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error

from app.ml.ensemble import (
    MIN_CALIBRATION_SAMPLES,
    MIN_SELECTION_SAMPLES,
    MIN_TEST_SAMPLES,
    _calibrate,
    _fit_probability_calibrator,
    _metrics,
    _split_sizes,
)
from app.ml.lstm import (
    build_ohlcv_sequences,
    predict_gru_probabilities,
    predict_lstm_probabilities,
    train_gru_model,
    train_lstm_model,
)
from app.ml.train import _estimator, _matrix

HORIZONS = (1, 5, 30)
MIN_HORIZON_SAMPLES = 500
RANGE_COVERAGE = 0.8
SEQUENCE_LENGTH = 30
_CLASSIFIERS = ("xgboost", "random_forest", "lightgbm", "lstm", "gru")
_REGRESSORS = ("xgboost", "random_forest", "lightgbm")


def _regressor(model_name: str) -> Any:
    if model_name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1,
            tree_method="hist",
        )
    if model_name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=120,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=160,
            learning_rate=0.05,
            objective="regression",
            random_state=42,
            verbosity=-1,
            n_jobs=1,
        )
    raise ValueError(f"Unsupported return regressor: {model_name}.")


def _forecast_samples(
    features: Sequence[dict[str, float]],
    candles: list[dict[str, Any]],
    indices: Sequence[int],
    horizon: int,
) -> tuple[list[int], list[int], list[float]]:
    usable_indices = []
    labels = []
    returns = []
    for index in indices:
        target_index = index + horizon
        if target_index >= len(candles):
            continue
        row = features[index]
        start = float(candles[index]["close"])
        end = float(candles[target_index]["close"])
        if (
            start <= 0
            or end <= 0
            or not all(np.isfinite(value) for value in row.values())
        ):
            continue
        forward_return = end / start - 1
        usable_indices.append(index)
        returns.append(float(forward_return))
        labels.append(int(forward_return > 0))
    return usable_indices, labels, returns


def _split_positions(sample_count: int, horizon: int) -> dict[str, list[int]]:
    train_end, calibration_end, selection_end = _split_sizes(sample_count)
    return {
        "train": list(range(max(0, train_end - horizon))),
        "calibration": list(range(train_end, max(train_end, calibration_end - horizon))),
        "selection": list(range(calibration_end, max(calibration_end, selection_end - horizon))),
        "test": list(range(selection_end, sample_count)),
    }


def _predict_classifier(
    model_name: str,
    model_data: dict[str, Any],
    matrix: Any,
    sequences: Any,
) -> np.ndarray:
    if model_name in {"lstm", "gru"}:
        predictor = predict_lstm_probabilities if model_name == "lstm" else predict_gru_probabilities
        raw = predictor(model_data["model"], sequences)
    else:
        raw = model_data["model"].predict_proba(matrix)[:, 1]
    return _calibrate(model_data["calibrator"], raw)


def _fit_horizon(
    *,
    features: Sequence[dict[str, float]],
    candles: list[dict[str, Any]],
    indices: Sequence[int],
    horizon: int,
    epochs: int,
) -> dict[str, Any]:
    sample_indices, labels, forward_returns = _forecast_samples(
        features, candles, indices, horizon
    )
    count = len(sample_indices)
    splits = _split_positions(count, horizon)
    required_sizes = {
        "training": len(splits["train"]),
        "calibration": len(splits["calibration"]),
        "selection": len(splits["selection"]),
        "test": len(splits["test"]),
    }
    if (
        count < MIN_HORIZON_SAMPLES
        or required_sizes["training"] < 120
        or required_sizes["calibration"] < MIN_CALIBRATION_SAMPLES
        or required_sizes["selection"] < MIN_SELECTION_SAMPLES
        or required_sizes["test"] < MIN_TEST_SAMPLES
    ):
        return {
            "status": "insufficient_data",
            "validation_status": "insufficient_data",
            "message": (
                f"The {horizon}-session forecast needs at least {MIN_HORIZON_SAMPLES} "
                "usable observations for purged chronological training, calibration, "
                "selection, and test windows."
            ),
            "sample_count": count,
            "required_sample_count": MIN_HORIZON_SAMPLES,
            "split_sizes": required_sizes,
        }

    y = np.asarray(labels, dtype=int)
    returns = np.asarray(forward_returns, dtype=float)
    train = np.asarray(splits["train"], dtype=int)
    calibration = np.asarray(splits["calibration"], dtype=int)
    selection = np.asarray(splits["selection"], dtype=int)
    test = np.asarray(splits["test"], dtype=int)
    if len(set(y[train])) < 2 or len(set(y[calibration])) < 2:
        return {
            "status": "insufficient_class_history",
            "validation_status": "insufficient_class_history",
            "message": (
                f"The {horizon}-session training and calibration windows must each "
                "contain both positive and negative outcomes."
            ),
            "sample_count": count,
            "required_sample_count": MIN_HORIZON_SAMPLES,
            "split_sizes": required_sizes,
        }

    feature_names = list(features[sample_indices[0]].keys())
    feature_rows = [features[index] for index in sample_indices]
    matrix = _matrix(feature_rows)
    sequences = build_ohlcv_sequences(
        candles,
        sample_indices,
        sequence_length=SEQUENCE_LENGTH,
    )
    classifiers: dict[str, dict[str, Any]] = {}
    selection_probabilities: dict[str, np.ndarray] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    model_metrics: dict[str, Any] = {}
    sequence_epochs = max(1, min(epochs, 8))

    for model_name in _CLASSIFIERS:
        if model_name in {"lstm", "gru"}:
            trainer = train_lstm_model if model_name == "lstm" else train_gru_model
            model = trainer(
                sequences[train],
                y[train].tolist(),
                epochs=sequence_epochs,
            )
            raw_calibration = (
                predict_lstm_probabilities(model, sequences[calibration])
                if model_name == "lstm"
                else predict_gru_probabilities(model, sequences[calibration])
            )
        else:
            model = _estimator(model_name)
            model.fit(matrix[train], y[train])
            raw_calibration = model.predict_proba(matrix[calibration])[:, 1]

        calibrator = _fit_probability_calibrator(raw_calibration, y[calibration])
        model_data = {"model": model, "calibrator": calibrator}
        selection_scores = _predict_classifier(
            model_name, model_data, matrix[selection], sequences[selection]
        )
        test_scores = _predict_classifier(
            model_name, model_data, matrix[test], sequences[test]
        )
        classifiers[model_name] = model_data
        selection_probabilities[model_name] = selection_scores
        test_probabilities[model_name] = test_scores
        model_metrics[model_name] = {
            "selection": _metrics(y[selection], selection_scores),
            "out_of_sample": _metrics(y[test], test_scores),
        }

    selection_brier = {
        name: model_metrics[name]["selection"]["brier_score"]
        for name in _CLASSIFIERS
    }
    best_model = min(selection_brier, key=selection_brier.__getitem__)
    equal_weighted_selection = np.mean(
        [selection_probabilities[name] for name in _CLASSIFIERS],
        axis=0,
    )
    if _metrics(y[selection], equal_weighted_selection)["brier_score"] < selection_brier[best_model]:
        weights = {name: 1 / len(_CLASSIFIERS) for name in _CLASSIFIERS}
    else:
        weights = {name: float(name == best_model) for name in _CLASSIFIERS}

    test_ensemble = sum(
        weights[name] * test_probabilities[name] for name in _CLASSIFIERS
    )
    test_metrics = _metrics(y[test], test_ensemble)
    latest_features = features[-1]
    latest_matrix = _matrix([{name: latest_features[name] for name in feature_names}])
    latest_sequence = build_ohlcv_sequences(
        candles,
        [len(candles) - 1],
        sequence_length=SEQUENCE_LENGTH,
    )
    component_probabilities = {
        name: float(
            _predict_classifier(
                name,
                classifiers[name],
                latest_matrix,
                latest_sequence,
            )[0]
        )
        for name in _CLASSIFIERS
    }
    upward_probability = sum(
        weights[name] * component_probabilities[name] for name in _CLASSIFIERS
    )

    regressors: dict[str, Any] = {}
    selection_mae: dict[str, float] = {}
    test_predictions: dict[str, np.ndarray] = {}
    for model_name in _REGRESSORS:
        model = _regressor(model_name)
        model.fit(matrix[train], returns[train])
        calibration_prediction = model.predict(matrix[calibration])
        selection_prediction = model.predict(matrix[selection])
        regressors[model_name] = {
            "model": model,
            "calibration_residuals": returns[calibration] - calibration_prediction,
        }
        selection_mae[model_name] = float(
            mean_absolute_error(returns[selection], selection_prediction)
        )
        test_predictions[model_name] = model.predict(matrix[test])
    selected_regressor = min(selection_mae, key=selection_mae.__getitem__)
    regression_data = regressors[selected_regressor]
    calibration_residuals = regression_data["calibration_residuals"]
    tail_probability = (1 - RANGE_COVERAGE) / 2
    residual_quantiles = np.quantile(
        calibration_residuals,
        [tail_probability, 1 - tail_probability],
    )
    test_point = test_predictions[selected_regressor]
    test_lower = test_point + residual_quantiles[0]
    test_upper = test_point + residual_quantiles[1]
    empirical_coverage = float(
        np.mean((returns[test] >= test_lower) & (returns[test] <= test_upper))
    )
    latest_expected_return = float(
        regression_data["model"].predict(latest_matrix)[0]
    )
    latest_close = float(candles[-1]["close"])
    price_range = {
        "low": max(
            0.01,
            latest_close * (1 + latest_expected_return + float(residual_quantiles[0])),
        ),
        "high": latest_close
        * (1 + latest_expected_return + float(residual_quantiles[1])),
        "coverage": RANGE_COVERAGE,
        "method": "chronological_calibration_residual_quantiles",
    }
    if (
        not np.isfinite(price_range["low"])
        or not np.isfinite(price_range["high"])
        or price_range["high"] < price_range["low"]
    ):
        return {
            "status": "forecast_unavailable",
            "validation_status": "forecast_unavailable",
            "message": f"The {horizon}-session price interval was not finite and ordered.",
            "sample_count": count,
            "required_sample_count": MIN_HORIZON_SAMPLES,
            "split_sizes": required_sizes,
        }

    direction = (
        "BULLISH"
        if upward_probability >= 0.55
        else "BEARISH"
        if upward_probability <= 0.45
        else "SIDEWAYS"
    )
    artifact = {
        "horizon": horizon,
        "feature_names": feature_names,
        "classifiers": classifiers,
        "classifier_weights": weights,
        "regressors": regressors,
        "selected_regressor": selected_regressor,
        "residual_quantiles": residual_quantiles,
        "sequence_length": SEQUENCE_LENGTH,
        "range_coverage": RANGE_COVERAGE,
    }
    return {
        "status": "ready",
        "validation_status": "chronological_out_of_sample_evaluated",
        "horizon_sessions": horizon,
        "sample_count": count,
        "split_sizes": required_sizes,
        "direction": direction,
        "upward_probability": upward_probability,
        "downward_probability": 1 - upward_probability,
        "expected_return_pct": latest_expected_return * 100,
        "expected_price": latest_close * (1 + latest_expected_return),
        "expected_price_range": price_range,
        "model_weights": weights,
        "component_probabilities": component_probabilities,
        "direction_metrics": {
            "selected": test_metrics,
            "models": model_metrics,
        },
        "range_metrics": {
            "selected_regressor": selected_regressor,
            "selection_mae_return_pct": selection_mae[selected_regressor] * 100,
            "out_of_sample_mae_return_pct": float(
                mean_absolute_error(returns[test], test_point) * 100
            ),
            "nominal_coverage": RANGE_COVERAGE,
            "out_of_sample_coverage": empirical_coverage,
            "out_of_sample_sample_count": len(test),
        },
        "artifacts": artifact,
    }


def train_multi_horizon_forecasts(
    features: Sequence[dict[str, float]],
    candles: list[dict[str, Any]],
    indices: Sequence[int],
    *,
    epochs: int = 8,
) -> dict[str, Any]:
    """Train and validate direction and price forecasts for 1, 5, and 30 sessions."""
    forecasts: dict[str, dict[str, Any]] = {}
    artifacts: dict[str, dict[str, Any]] = {}
    for horizon in HORIZONS:
        result = _fit_horizon(
            features=features,
            candles=candles,
            indices=indices,
            horizon=horizon,
            epochs=epochs,
        )
        key = f"{horizon}d"
        artifact = result.pop("artifacts", {})
        if artifact:
            artifact["direction_metrics"] = result["direction_metrics"]
            artifact["range_metrics"] = result["range_metrics"]
            artifact["sample_count"] = result["sample_count"]
            artifact["split_sizes"] = result["split_sizes"]
        artifacts[key] = artifact
        forecasts[key] = result
    return {
        "status": "ready" if all(row["status"] == "ready" for row in forecasts.values()) else "partial",
        "range_coverage": RANGE_COVERAGE,
        "forecasts": forecasts,
        "artifacts": artifacts,
    }


def predict_multi_horizon_forecasts(
    model_data: dict[str, Any],
    features: dict[str, float],
    candles: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Infer latest horizon probabilities and price bands from trained artifacts."""
    forecasts = {}
    for key, artifact in model_data.items():
        if not artifact:
            forecasts[key] = {
                "status": "insufficient_data",
                "validation_status": "insufficient_data",
                "message": "This horizon has no validated forecast model.",
            }
            continue
        matrix = _matrix(
            [{name: features[name] for name in artifact["feature_names"]}]
        )
        sequences = build_ohlcv_sequences(
            candles,
            [len(candles) - 1],
            sequence_length=artifact["sequence_length"],
        )
        component_probabilities = {
            name: float(
                _predict_classifier(
                    name,
                    classifier,
                    matrix,
                    sequences,
                )[0]
            )
            for name, classifier in artifact["classifiers"].items()
        }
        probability = sum(
            artifact["classifier_weights"].get(name, 0) * value
            for name, value in component_probabilities.items()
        )
        regressor = artifact["regressors"][artifact["selected_regressor"]]
        expected_return = float(regressor["model"].predict(matrix)[0])
        lower_residual, upper_residual = artifact["residual_quantiles"]
        latest_close = float(candles[-1]["close"])
        price_range = {
            "low": max(0.01, latest_close * (1 + expected_return + float(lower_residual))),
            "high": latest_close * (1 + expected_return + float(upper_residual)),
            "coverage": artifact["range_coverage"],
            "method": "chronological_calibration_residual_quantiles",
        }
        expected_price = latest_close * (1 + expected_return)
        if (
            not np.isfinite(probability)
            or not 0 <= probability <= 1
            or not np.isfinite(expected_price)
            or expected_price <= 0
            or not np.isfinite(price_range["low"])
            or not np.isfinite(price_range["high"])
            or price_range["high"] < price_range["low"]
        ):
            forecasts[key] = {
                "status": "forecast_unavailable",
                "validation_status": "forecast_unavailable",
                "message": "Current model output did not produce a finite, ordered price forecast.",
            }
            continue
        forecasts[key] = {
            "status": "ready",
            "validation_status": "chronological_out_of_sample_evaluated",
            "horizon_sessions": artifact["horizon"],
            "direction": (
                "BULLISH"
                if probability >= 0.55
                else "BEARISH"
                if probability <= 0.45
                else "SIDEWAYS"
            ),
            "upward_probability": probability,
            "downward_probability": 1 - probability,
            "expected_return_pct": expected_return * 100,
            "expected_price": expected_price,
            "expected_price_range": price_range,
            "model_weights": artifact["classifier_weights"],
            "component_probabilities": component_probabilities,
            "selected_regressor": artifact["selected_regressor"],
            "direction_metrics": artifact["direction_metrics"],
            "range_metrics": artifact["range_metrics"],
            "sample_count": artifact["sample_count"],
            "split_sizes": artifact["split_sizes"],
        }
    return forecasts
