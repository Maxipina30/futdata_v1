"""Evaluación cronológica y generación del ranking de scouting."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .dataset import CATEGORIES, FEATURES, NUMERIC, SUPPLEMENTAL, unique
from .sofascore import CONTEXT_COLUMNS
from .season_panel import SEASON_CONTEXT_NUMERIC, SEASON_NUMERIC

MARKET_FEATURES = ("age", "log_value", "previous_return", "valuation_age_days")
RANK_ORDERS = ("probability", "estimated_return", "estimated_gain_eur")
DATASET_COLUMNS = (
    "player_id", "name", "team", "cutoff", "horizon", "current_eur", "future_eur", "return",
    "target", "threshold", "horizon_months", *FEATURES,
)


def read_dataset(path):
    data = pd.read_csv(path, dtype={"player_id": str}, parse_dates=["cutoff", "horizon"])
    missing = set(DATASET_COLUMNS) - set(data.columns)
    optional = set(SUPPLEMENTAL)
    if "completed_on" in data and "season_minutes" in data:
        optional.update(set(NUMERIC) - set(MARKET_FEATURES))
        completed = pd.to_datetime(data["completed_on"], format="%Y-%m-%d", errors="raise")
        if completed.isna().any() or completed.gt(data["cutoff"]).any():
            raise ValueError("El panel incluye una temporada que todavía no había terminado al corte")
    required_missing = missing - optional
    if required_missing:
        raise ValueError(f"Dataset incompleto: {', '.join(sorted(required_missing))}")
    data = data.reindex(columns=[*data.columns, *sorted(missing)])
    unique(data, ("player_id", "cutoff"), "dataset")
    if any(data[field].isna().any() or data[field].nunique() != 1 for field in ("threshold", "horizon_months")):
        raise ValueError("El dataset debe usar un único umbral y un único horizonte")
    return data


def make_model(estimator, numeric):
    transform = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True), list(numeric)),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORIES)),
    ])
    return Pipeline([("features", transform), ("model", estimator)])


def split_temporal(data, test_from):
    labeled = data.dropna(subset=["target", "return", "future_eur"])
    # Los resultados de entrenamiento tienen que estar disponibles antes de la prueba.
    train = labeled.loc[labeled["cutoff"].lt(test_from) & labeled["horizon"].lt(test_from)]
    test = labeled.loc[labeled["cutoff"].ge(test_from)]
    if train.empty or test.empty:
        raise ValueError("Faltan filas etiquetadas para entrenar o evaluar con este corte temporal")
    if train["target"].nunique() != 2:
        raise ValueError("El tramo de entrenamiento debe contener ejemplos de ambas clases")
    return train, test


def evaluate_ranking(test, scores, k):
    ranked = test[["cutoff", "player_id", "target"]].assign(score=scores).sort_values(
        ["cutoff", "score", "player_id"], ascending=[True, False, True],
    )
    top_by_cut = ranked.groupby("cutoff", sort=True).head(k).groupby("cutoff")["target"].mean()
    prevalence = float(test["target"].mean())
    precision = float(top_by_cut.mean())
    return {
        "average_precision": float(average_precision_score(test["target"], scores))
        if test["target"].nunique() == 2 else None,
        "prevalence": prevalence,
        "mean_precision_at_k": precision,
        "cutoffs": {date.date().isoformat(): float(value) for date, value in top_by_cut.items()},
    }


def train_and_evaluate(data, test_from, k=20):
    if k < 1:
        raise ValueError("k debe ser positivo")
    test_from = pd.to_datetime(test_from, format="%Y-%m-%d", errors="raise")
    train, test = split_temporal(data, test_from)
    market = make_model(HistGradientBoostingClassifier(random_state=42), MARKET_FEATURES)
    available = [column for column in (*NUMERIC, *SEASON_NUMERIC) if column in train and train[column].notna().any()]
    context_columns = {*CONTEXT_COLUMNS, *SEASON_CONTEXT_NUMERIC}
    performance_only = [column for column in available if column not in context_columns]
    combined = make_model(HistGradientBoostingClassifier(random_state=42), available)
    regressor = make_model(HistGradientBoostingRegressor(random_state=42), available)
    for model in (market, combined):
        model.fit(train, train["target"].astype(int))
    regressor.fit(train, np.log1p(train["return"]))
    combined_prob = combined.predict_proba(test)[:, 1]
    market_prob = market.predict_proba(test)[:, 1]
    momentum = test["previous_return"].fillna(0).to_numpy()
    predicted_return = np.expm1(regressor.predict(test))
    predicted_value = test["current_eur"] * (1 + predicted_return)
    metrics = {
        "test_from": test_from.date().isoformat(), "k": k,
        "train_rows": len(train), "test_rows": len(test),
        "purged_rows": int((data["target"].notna() & data["cutoff"].lt(test_from)
                            & data["horizon"].ge(test_from)).sum()),
        "train_players": int(train["player_id"].nunique()),
        "test_players": int(test["player_id"].nunique()),
        "unseen_test_players": int(test.loc[~test["player_id"].isin(train["player_id"]), "player_id"].nunique()),
        "momentum": evaluate_ranking(test, momentum, k),
        "market_only": evaluate_ranking(test, market_prob, k),
        "market_and_performance": evaluate_ranking(test, combined_prob, k),
        "brier_market_only": float(brier_score_loss(test["target"], market_prob)),
        "brier_market_and_performance": float(brier_score_loss(test["target"], combined_prob)),
        "mae_eur": float(mean_absolute_error(test["future_eur"], predicted_value)),
        "mae_eur_no_change": float(mean_absolute_error(test["future_eur"], test["current_eur"])),
    }
    if set(available) & context_columns:
        sofa_only = make_model(HistGradientBoostingClassifier(random_state=42), performance_only)
        sofa_only.fit(train, train["target"].astype(int))
        metrics["market_and_sofascore_without_context"] = evaluate_ranking(
            test, sofa_only.predict_proba(test)[:, 1], k,
        )
        metrics["market_sofascore_and_context"] = metrics.pop("market_and_performance")
        metrics["brier_market_sofascore_and_context"] = metrics.pop("brier_market_and_performance")
    metrics["available_numeric_features"] = available
    model = {
        "classifier": combined, "regressor": regressor, "threshold": float(data["threshold"].iloc[0]),
        "horizon_months": int(data["horizon_months"].iloc[0]), "valid_from": test_from,
    }
    return model, metrics


def rank_players(data, model_path, cutoff=None, *, order="probability", limit=20):
    if limit < 1:
        raise ValueError("limit debe ser positivo")
    if order not in RANK_ORDERS:
        raise ValueError(f"order debe ser uno de: {', '.join(RANK_ORDERS)}")
    model = joblib.load(model_path)
    if (not np.isclose(data["threshold"].iloc[0], model["threshold"])
            or data["horizon_months"].iloc[0] != model["horizon_months"]):
        raise ValueError("El umbral y el horizonte del dataset deben coincidir con los del modelo")
    cutoff = data["cutoff"].max() if cutoff is None else pd.to_datetime(cutoff, format="%Y-%m-%d", errors="raise")
    if cutoff < model["valid_from"]:
        raise ValueError("Ese corte es anterior al período de uso del modelo")
    snapshot = data.loc[data["cutoff"].eq(cutoff)]
    if snapshot.empty:
        raise ValueError("El dataset no contiene el corte solicitado")
    result = snapshot[["player_id", "name", "team", "league", "position", "cutoff", "horizon", "current_eur"]].copy()
    result["probability"] = model["classifier"].predict_proba(snapshot)[:, 1]
    result["estimated_return"] = np.expm1(model["regressor"].predict(snapshot))
    result["estimated_gain_eur"] = result["current_eur"] * result["estimated_return"]
    return result.sort_values([order, "player_id"], ascending=[False, True]).head(limit)
