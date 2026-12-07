"""Evaluate how inputs and objectives affect strong increases on the same scouting cuts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from futval.annual_model import train_slice
from futval.scouting_form import FORM_FEATURES

ROOT = Path(__file__).resolve().parents[1]
MARKET = ["age", "log_value", "momentum"]
FEATURE_SETS = {
    "todo": [*MARKET, *FORM_FEATURES],
    "sin_edad": [*MARKET[1:], *FORM_FEATURES],
    "sin_rendimiento": MARKET,
    "sin_historial_valor": [*MARKET[:2], *FORM_FEATURES],
}
LOSSES = {"mediana": "absolute_error", "media_log": "squared_error", "media_log_robusta": "squared_error"}
THRESHOLDS = {"25": .25, "50": .50, "100": 1.}


def predict(train, test, features, objective):
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(add_indicator=True, keep_empty_features=True), features),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["position", "league"]),
    ])
    model = make_pipeline(preprocessing, HistGradientBoostingRegressor(
        loss=LOSSES[objective], max_iter=150, max_leaf_nodes=9, learning_rate=.05, random_state=42,
    ))
    target = train["return"]
    if objective == "media_log_robusta":
        target = target.clip(upper=target.quantile(.98))
    model.fit(train, np.log1p(target))
    return np.expm1(model.predict(test))


def metrics(frame, estimates, observed):
    top = np.argsort(-estimates, kind="stable")[:20]
    result = {"n": len(frame), "max": float(estimates.max()), "top20_age": float(frame.iloc[top].age.mean())}
    if observed:
        actual = frame["return"].to_numpy()
        delta = abs(estimates - actual)
        result["mae"] = float(100 * delta.mean())
        result["wape"] = float(100 * (delta * frame.current_eur).sum() / frame.future_eur.sum())
    for label, cutoff in THRESHOLDS.items():
        marked = estimates >= cutoff
        result[f"pred{label}"] = int(marked.sum())
        if observed:
            raised = actual >= cutoff
            result[f"actual{label}"] = int(raised.sum())
            result[f"hit{label}"] = int((raised & marked).sum())
            result[f"top{label}"] = int(raised[top].sum())
            result[f"ap{label}"] = float(average_precision_score(raised, estimates))
    return result


def run(directory, output):
    report = json.loads((directory / "current_summary.json").read_text(encoding="utf-8"))
    panel = pd.read_csv(directory / "semiannual_panel.csv", parse_dates=["cutoff", "horizon"])
    current = pd.read_csv(directory / "current.csv")
    training = panel.loc[panel.cutoff.isin(pd.to_datetime(report["trainingCuts"]))]
    rows = []
    for date in [*report["tests"], report["cutoff"]]:
        observed = date != report["cutoff"]
        cut = pd.Timestamp(date)
        train = train_slice(training, cut)
        test = panel.loc[panel.cutoff.eq(cut)] if observed else current
        groups = {
            "all": np.ones(len(test), dtype=bool),
            "CHL1": test.league.eq("CHL1").to_numpy(),
            "with_stats": test.matches_12m.notna().to_numpy(),
        }
        for name, features in FEATURE_SETS.items():
            for objective in LOSSES:
                estimates = predict(train, test, features, objective)
                for scope, selected in groups.items():
                    rows.append({"date": date, "features": name, "objective": objective, "scope": scope,
                                 **metrics(test.loc[selected], estimates[selected], observed)})
        print(date, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scouting", type=Path, default=ROOT / "artifacts/scouting-current")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/scouting-magnitude-audit/comparacion.csv")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.scouting, args.output)
