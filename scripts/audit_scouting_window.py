"""Compare scouting inputs and objectives on the same dated samples."""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from futval.annual_model import point_scores, train_slice

ROOT = Path(__file__).resolve().parents[1]
EUROPE = ["ES1", "FR1", "GB1", "IT1", "L1", "NL1", "PO1"]
MARKET = ["age", "log_value", "momentum"]
SPORT = ["matches_12m", "minutes_12m", "goals_per90_12m", "assists_per90_12m"]
OBJECTIVES = {
    "mediana_log": ("absolute_error", np.log1p, np.expm1),
    "media_log": ("squared_error", np.log1p, np.expm1),
    "media_ratio": ("poisson", lambda change: 1 + change, lambda ratio: ratio - 1),
}
THRESHOLDS = {"50": .5, "100": 1.}


def windows(cutoffs):
    return pd.DataFrame({
        "opening": [cut - pd.DateOffset(months=12) for cut in cutoffs],
        "cutoff": cutoffs,
    })


def rolling_features(database, sample):
    dates = windows(sorted(sample.cutoff.unique()))
    with duckdb.connect(str(database), read_only=True) as connection:
        connection.register("windows", dates)
        connection.register("sample", sample[["cutoff", "player_id"]])
        connection.register("competitions", pd.DataFrame({"league": EUROPE}))
        stats = connection.sql("""
            SELECT s.cutoff, s.player_id, count(*) AS matches_12m,
                   sum(a.minutes_played) AS minutes_12m,
                   sum(a.goals) * 90.0 / sum(a.minutes_played) AS goals_per90_12m,
                   sum(a.assists) * 90.0 / sum(a.minutes_played) AS assists_per90_12m
            FROM sample s JOIN windows w USING (cutoff)
            JOIN appearances a ON a.player_id=s.player_id AND a.date>=w.opening AND a.date<w.cutoff
            JOIN competitions c ON a.competition_id=c.league
            WHERE a.minutes_played>0
            GROUP BY s.cutoff, s.player_id
        """).df()
        coverage = connection.sql("""
            SELECT w.cutoff, c.league, min(a.date) AS first_match,
                   max(a.date) AS last_match, count(DISTINCT a.game_id) AS matches
            FROM windows w CROSS JOIN competitions c
            LEFT JOIN appearances a ON a.competition_id=c.league
                 AND a.date>=w.opening AND a.date<w.cutoff AND a.minutes_played>0
            GROUP BY w.cutoff, c.league ORDER BY w.cutoff, c.league
        """).df()
    result = sample.merge(stats, on=["cutoff", "player_id"], how="left", validate="one_to_one")
    # Limited to observed first-division appearances across the seven covered competitions.
    result[["matches_12m", "minutes_12m"]] = result[["matches_12m", "minutes_12m"]].fillna(0)
    result.loc[result.position.isin(["G", "Unknown"]), SPORT[2:]] = np.nan
    return result, coverage


def forecast(train, test, variables, objective):
    loss, transform, inverse = OBJECTIVES[objective]
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(add_indicator=True, keep_empty_features=True), variables),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["league", "position"]),
    ])
    model = make_pipeline(preprocessing, HistGradientBoostingRegressor(
        loss=loss, max_iter=150, max_leaf_nodes=9, learning_rate=.05, random_state=42,
    ))
    model.fit(train, transform(train["return"]))
    return inverse(model.predict(test))


def summarize(test, prediction):
    actual = test["return"].to_numpy()
    price = test.current_eur.to_numpy()
    top = np.argsort(-prediction, kind="stable")[:20]
    metrics = point_scores(test, prediction)
    metrics["bias_pp"] = float(100 * (prediction - actual).mean())
    metrics["value_bias_pct"] = float(100 * np.sum(price * (prediction - actual)) / np.sum(test.future_eur))
    metrics["portfolio_wape_pct"] = float(100 * np.sum(price * np.abs(prediction - actual)) / np.sum(test.future_eur))
    metrics["max_pp"] = float(100 * prediction.max())
    for key, threshold in THRESHOLDS.items():
        alerts = prediction >= threshold
        positive = actual >= threshold
        metrics[f"predicted_{key}"] = int(alerts.sum())
        metrics[f"actual_{key}"] = int(positive.sum())
        metrics[f"correct_{key}"] = int((alerts & positive).sum())
        metrics[f"top20_{key}"] = int(positive[top].sum())
    return metrics


def run(path, current, database, output):
    live = pd.read_csv(current)
    report = json.loads((current.parent / "current_summary.json").read_text(encoding="utf-8"))
    if path is None:
        schedule = report.get("schedule", "december")
        path = current.parent / f"{schedule}_panel.csv"
    historical = pd.read_csv(path, parse_dates=["cutoff", "horizon"])
    training_dates = report.get("trainingCuts", historical.cutoff.dt.strftime("%Y-%m-%d").unique())
    live_cut = pd.Timestamp(report["cutoff"])
    _, live_coverage = rolling_features(database, live.loc[live.league.isin(EUROPE)].assign(cutoff=live_cut))
    european, historical_coverage = rolling_features(database, historical.loc[historical.league.isin(EUROPE)])
    rows = []
    for cutoff in map(pd.Timestamp, sorted(report["tests"])):
        for scope, panel, configurations in (
            ("13_ligas", historical, {"mercado": MARKET}),
            ("7_ligas_europeas", european, {"mercado": MARKET, "partidos_12m": MARKET + SPORT}),
        ):
            training = panel.loc[panel.cutoff.dt.strftime("%Y-%m-%d").isin(training_dates)]
            train = train_slice(training, cutoff)
            test = panel.loc[panel.cutoff.eq(cutoff)]
            for features, variables in configurations.items():
                for objective in OBJECTIVES:
                    prediction = forecast(train, test, variables, objective)
                    rows.append({"cutoff": cutoff, "scope": scope, "features": features,
                                 "objective": objective, **summarize(test, prediction)})
    comparisons = pd.DataFrame(rows)
    live_rows = []
    for objective in OBJECTIVES:
        training = historical.loc[historical.cutoff.dt.strftime("%Y-%m-%d").isin(training_dates)]
        prediction = forecast(train_slice(training, live_cut), live, MARKET, objective)
        for league in ("todas", "CHL1"):
            selected = live.league.notna() if league == "todas" else live.league.eq(league)
            values = prediction[selected]
            missing = live.loc[selected, "momentum"].isna().to_numpy()
            live_rows.append({"league": league, "objective": objective, "rows": len(values),
                              "max_pp": float(100 * values.max()), "missing_momentum": int(missing.sum()),
                              **{f"predicted_{key}": int((values >= threshold).sum())
                                 for key, threshold in THRESHOLDS.items()},
                              "predicted_100_without_momentum": int(((values >= 1) & missing).sum())})
    output.mkdir(parents=True, exist_ok=True)
    comparisons.to_csv(output / "comparacion.csv", index=False)
    pd.DataFrame(live_rows).to_csv(output / "comparacion_vigente.csv", index=False)
    pd.concat([historical_coverage, live_coverage], ignore_index=True).to_csv(output / "cobertura.csv", index=False)
    display = comparisons.assign(cutoff=comparisons.cutoff.dt.date.astype(str))
    print(display[["cutoff", "scope", "features", "objective", "rows", "mae_pp", "max_pp",
                       "predicted_50", "correct_50", "predicted_100", "correct_100"]].round(2).to_string(index=False))
    print(pd.DataFrame(live_rows).round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, help="Usa por defecto el panel del modelo publicado")
    parser.add_argument("--current", type=Path, default=ROOT / "artifacts/scouting-current/current.csv")
    parser.add_argument("--database", type=Path, default=ROOT / "data/sources/transfermarkt-datasets.duckdb")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/scouting-window-audit")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.panel, args.current, args.database, args.output)
