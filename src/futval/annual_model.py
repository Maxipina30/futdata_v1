"""Comparación de regresores y evaluación anual fuera de muestra."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .annual_features import INJURY_FEATURES, PLUS_MINUS_FEATURES
from .model import MARKET_FEATURES, read_dataset
from .research import RolePercentiles, percentile_columns
from .research_data import mask_by_role, model_columns


THRESHOLDS = {"rise": 0., "rise_25": .25, "rise_50": .5, "rise_100": 1.}
MODES = ("full", "without_league", "without_injuries_or_pm")


def estimator_grid():
    return {
        "ridge": {"alpha": [1.,20.,100.]},
        "random_forest": {"max_depth": [6,12], "min_samples_leaf": [10,30]},
        "hist_gradient": {"learning_rate": [.04,.10], "max_leaf_nodes": [7,15]},
        "xgboost": {"learning_rate": [.04,.10], "max_depth": [2,4], "min_child_weight": [5,15]},
    }


def annual_pipeline(family, params, numbers, use_league):
    categorical = ["league", "position"] if use_league else ["position"]
    number_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if family == "ridge":
        number_steps.append(("scale", StandardScaler()))
        regressor = Ridge(**params)
    elif family == "random_forest":
        regressor = RandomForestRegressor(n_estimators=140, n_jobs=2, random_state=42, **params)
    elif family == "hist_gradient":
        regressor = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150,
                                                   early_stopping=False, random_state=42, **params)
    elif family == "xgboost":
        from xgboost import XGBRegressor
        regressor = XGBRegressor(n_estimators=160, n_jobs=2, objective="reg:absoluteerror", tree_method="hist",
                                  random_state=42, subsample=.85, colsample_bytree=.85, **params)
    else:
        raise ValueError(f"Regresor desconocido: {family}")
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline(number_steps), numbers),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    return Pipeline([
        ("role", RolePercentiles(percentile_columns(numbers))),
        ("features", preprocessor), ("regressor", regressor),
    ])


def train_slice(labeled, cutoff):
    return labeled.loc[labeled.cutoff.lt(cutoff) & labeled.horizon.le(cutoff)]


def features_for(training, mode):
    if mode == "market":
        return list(MARKET_FEATURES)
    features = model_columns(mask_by_role(training))
    if "prior_valuation_age_days" in training and training.prior_valuation_age_days.nunique() > 1:
        features.append("prior_valuation_age_days")
    if mode != "without_injuries_or_pm":
        features += [name for name in (*INJURY_FEATURES, *PLUS_MINUS_FEATURES)
                     if name in training and training[name].count() >= 30 and training[name].nunique() > 1]
    return features


def pipeline_input(data):
    return data.assign(previous_return=np.log1p(data.previous_return))


def pick_grid(trials, available_cuts):
    keys = ["family", "mode", "params"]
    return (trials.loc[trials.cutoff.isin(available_cuts)].groupby(keys, as_index=False)
            .agg(mean_mae_pp=("mae_pp","mean"), mean_log_mae=("log_mae","mean"))
            .sort_values(["mean_mae_pp","mean_log_mae","family","mode","params"],kind="stable"))


def point_scores(rows, prediction):
    actual = rows["return"].to_numpy(float)
    errors = 100 * np.abs(actual - prediction)
    return {"rows":len(rows), "mae_pp":float(errors.mean()), "median_ae_pp":float(np.median(errors)),
            "mae_eur":float(np.mean(np.abs(actual-prediction)*rows.current_eur.to_numpy(float))),
            "log_mae":float(np.mean(np.abs(np.log1p(actual)-np.log1p(prediction))))}


class ResidualDistribution:
    """Intervalos y probabilidades empíricas con residuos de predicciones temporales."""
    def __init__(self, prediction, actual):
        self.bounds = np.unique(np.quantile(prediction, [.25,.5,.75]))
        groups = np.searchsorted(self.bounds, prediction, side="right")
        errors = actual - prediction
        self.errors = {i: np.sort(errors[groups == i]) if (groups == i).sum() >= 50 else np.sort(errors)
                       for i in range(len(self.bounds) + 1)}

    def forecast(self, point):
        groups = np.searchsorted(self.bounds, point, side="right")
        result = {"estimated_return":np.expm1(point)}
        for q in (.1, .9):
            shifts = np.array([np.quantile(self.errors[i], q) for i in groups])
            result[f"return_p{int(q*100)}"] = np.expm1(point + shifts)
        for name, value in THRESHOLDS.items():
            limit = np.log1p(value)
            result["prob_" + name] = np.array([
                1 - np.searchsorted(self.errors[i], limit - estimate, side="right" if value == 0 else "left")
                / len(self.errors[i]) for estimate, i in zip(point, groups)
            ])
        return pd.DataFrame(result)


def probability_threshold(actual, score, threshold):
    from sklearn.metrics import precision_recall_curve
    truth = actual > 0 if threshold == 0 else actual >= threshold
    precision, recall, grid = precision_recall_curve(truth, score)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom>0)
    return float(grid[np.flatnonzero(f1 == f1.max())[-1]]) if len(grid) else 1.


def forecast_metrics(rows, thresholds):
    report = point_scores(rows, rows.estimated_return.to_numpy())
    truth = rows["return"].to_numpy()
    low, high = rows["return_p10"].to_numpy(), rows["return_p90"].to_numpy()
    report["interval_80_coverage"] = float(np.mean((truth>=low) & (truth<=high)))
    report["interval_median_width_pp"] = float(100*np.median(high-low))
    report["realized_direction_accuracy"] = float(np.mean((truth>0)==(rows.estimated_return.to_numpy()>0)))
    report["events"] = {}
    for name, level in THRESHOLDS.items():
        actual = truth > 0 if level == 0 else truth >= level
        score = rows["prob_" + name].to_numpy()
        marked = score >= thresholds[name]
        found = int((actual & marked).sum())
        losses = truth[marked & (truth < 0)]
        report["events"][name] = {
            "cutoff_probability":thresholds[name], "selected":int(marked.sum()), "actual":int(actual.sum()),
            "found":found, "missed":int(actual.sum())-found, "lost_value_among_selected":len(losses),
            "share_lost_value":float(len(losses)/marked.sum()) if marked.any() else None,
            "median_loss_pp":float(100*np.median(losses)) if len(losses) else None,
            "recovered":float(found/actual.sum()) if actual.any() else None,
            "precision":float(found/marked.sum()) if marked.any() else None,
            "brier":float(brier_score_loss(actual, score)),
            "ap":float(average_precision_score(actual, score)) if actual.any() else None,
        }
    return report


def evaluate_annual(path, output, test_from):
    panel = read_dataset(path)
    if not panel.horizon_months.eq(12).all():
        raise ValueError("Se requiere un panel de horizontes de 12 meses")
    labeled = panel.dropna(subset=["return","future_eur"]).copy()
    labeled["log_return"] = np.log1p(labeled["return"])
    labeled = pipeline_input(labeled)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dates = sorted(labeled.cutoff.unique())
    boundary = pd.Timestamp(test_from)
    specs = [(family, mode, json.dumps(params, sort_keys=True))
             for family, grid in estimator_grid().items() for params in ParameterGrid(grid) for mode in MODES]
    specs.append(("ridge", "market", json.dumps({"alpha":20.},sort_keys=True)))
    folds = {}
    metrics = []
    predictions = {}
    for cutoff in dates:
        fit = train_slice(labeled, cutoff)
        test = labeled.loc[labeled.cutoff.eq(cutoff)].copy()
        if len(fit) < 200 or len(test)<100:
            continue
        folds[cutoff] = (fit, test)
        keys = {mode:features_for(fit, mode) for mode in (*MODES, "market")}
        for family, mode, param_key in specs:
            reg = annual_pipeline(family,json.loads(param_key),keys[mode],mode!="without_league")
            reg.fit(fit,fit.log_return)
            log_pred = reg.predict(test)
            predictions[cutoff,family,mode,param_key] = log_pred
            metrics.append({"cutoff":cutoff,"family":family,"mode":mode,"params":param_key,
                            **point_scores(test,np.expm1(log_pred))})
        print(f"Regresores ajustados para el corte {cutoff.date()}: {len(fit)} train / {len(test)} prueba",flush=True)
    report = {}
    dossiers = []
    ranking_reports = []
    metric_frame = pd.DataFrame(metrics)
    if metric_frame.empty:
        raise ValueError("Faltan cortes anuales con cobertura para validar")
    metric_frame.to_csv(output / "grid.csv",index=False)
    for cutoff, (fit, test) in folds.items():
        candidate_dates = [d for d,(prior_fit, prior) in folds.items()
                           if d < cutoff and prior.horizon.max() <= cutoff]
        if cutoff < boundary or not candidate_dates:
            continue
        ranking = pick_grid(metric_frame, candidate_dates)
        ranking = ranking.assign(test_cutoff=cutoff)
        ranking_reports.append(ranking)
        mode_reports = {}
        by_league_variants = []
        for mode in (*MODES, "market"):
            candidate = ranking.loc[ranking["mode"].eq(mode)].iloc[0]
            variant_prediction = np.expm1(predictions[cutoff,candidate.family,mode,candidate.params])
            mode_reports[mode] = {"family":candidate.family, "params":candidate.params,
                "validation_mean_mae_pp":float(candidate.mean_mae_pp), **point_scores(test,variant_prediction)}
            variant = test.assign(variant_return=variant_prediction)
            for league, group in variant.groupby("league"):
                by_league_variants.append({"mode":mode,"family":candidate.family,"league":league,
                                           **point_scores(group,group.variant_return.to_numpy())})
        pd.DataFrame(by_league_variants).to_csv(output/f"variants-by-league-{cutoff.date()}.csv",index=False)
        best = ranking.loc[ranking["mode"].isin(MODES)].iloc[0]
        family, mode, params = best.family, best["mode"], best.params
        residual_prediction = np.concatenate([predictions[d,family,mode,params] for d in candidate_dates])
        residual_actual = np.concatenate([folds[d][1].log_return.to_numpy() for d in candidate_dates])
        distribution = ResidualDistribution(residual_prediction,residual_actual)
        calibrate = distribution.forecast(residual_prediction)
        thresholds = {name:probability_threshold(np.expm1(residual_actual),calibrate["prob_"+name].to_numpy(),level)
                      for name,level in THRESHOLDS.items()}
        selected = distribution.forecast(predictions[cutoff,family,mode,params]).set_axis(test.index)
        keep = ["player_id","name","team","league","position","cutoff","horizon","current_eur","future_eur","return"]
        keep += [name for name in ("valuation_age_days","valuation_updated_in_horizon") if name in test]
        scored = test[keep].join(selected).assign(
            estimated_eur=lambda x:x.current_eur*(1+x.estimated_return),
            value_p10_eur=lambda x:x.current_eur*(1+x.return_p10),
            value_p90_eur=lambda x:x.current_eur*(1+x.return_p90))
        dossiers.append(scored)
        numbers = features_for(fit,mode)
        final_model = annual_pipeline(family,json.loads(params),numbers,mode!="without_league").fit(fit,fit.log_return)
        joblib.dump({"estimator":final_model,"distribution":distribution,"thresholds":thresholds},
                    output/f"model-{cutoff.date()}.joblib")
        report[str(cutoff.date())] = {
            "train_rows":len(fit),"train_players":int(fit.player_id.nunique()),
            "test_rows":len(test),"test_players":int(test.player_id.nunique()),
            "selected":{"family":family,"mode":mode,"params":json.loads(params),"numeric_features":numbers},
            "validation_cuts":[str(d.date()) for d in candidate_dates],
            "no_change":point_scores(test,np.zeros(len(test))), "variants":mode_reports,
            "selected_test":forecast_metrics(scored,thresholds),
        }
        splits = []
        for key in ("league","position"):
            for category, subset in scored.groupby(key):
                result = point_scores(subset,subset.estimated_return.to_numpy())
                splits.append({"dimension":key,"category":category,**result,
                               "interval_80_coverage":float(subset["return"].between(subset.return_p10,subset.return_p90).mean())})
        pd.DataFrame(splits).to_csv(output/f"groups-{cutoff.date()}.csv",index=False)
    if not dossiers:
        raise ValueError("El tramo de prueba requiere un corte previo de validación")
    pd.concat(dossiers).to_csv(output/"predictions.csv",index=False)
    pd.concat(ranking_reports).to_csv(output/"validation.csv",index=False)
    coverage = []
    for (cutoff,league), rows in panel.groupby(["cutoff","league"]):
        coverage.append({"cutoff":cutoff,"league":league,"players":len(rows),
                         "labeled":int(rows["return"].count()),
                         "injury_history":int(rows.injury_any_365d.count()),
                         "injury_games":int(rows.injury_games_completed_365d.count()),
                         "plus_minus":int(rows.pm_per90_365d.count()),
                         "plus_minus_adjusted":int(rows.pm_form_residual_per90_365d.count()),
                         "known_positions":int(rows.position.ne("Unknown").sum())})
    pd.DataFrame(coverage).to_csv(output/"coverage.csv",index=False)
    (output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


def run_annual(path, output, test_from):
    with threadpool_limits(limits=2):
        return evaluate_annual(path,output,test_from)
