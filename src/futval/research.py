"""Selección de variables y ajuste de clasificadores con validación temporal."""
from collections import defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .model import MARKET_FEATURES, evaluate_ranking, split_temporal
from .research_data import ROLES, mask_by_role, model_columns

CATEGORIES = ["league", "position"]


class RolePercentiles(TransformerMixin, BaseEstimator):
    """Aprende los percentiles por rol solo con el tramo de ajuste."""
    def __init__(self, columns):
        self.columns = columns

    def fit(self, x, y=None):
        adjusted = mask_by_role(x)
        self.reference_ = {}
        for role in ROLES[:4]:
            rows = adjusted.loc[adjusted.position.eq(role)]
            for column in self.columns:
                values = np.sort(rows[column].dropna().to_numpy(float))
                if len(values) >= 20:
                    self.reference_[role, column] = values
        return self

    def transform(self, x):
        adjusted = mask_by_role(x)
        for column in self.columns:
            source = adjusted[column].copy()
            adjusted[column] = np.nan
            for role in ROLES[:4]:
                reference = self.reference_.get((role, column))
                eligible = adjusted.position.eq(role) & source.notna()
                if reference is None or not eligible.any():
                    continue
                values = source.loc[eligible].to_numpy(float)
                lower = np.searchsorted(reference, values, side="left")
                upper = np.searchsorted(reference, values, side="right")
                adjusted.loc[eligible, column] = (lower + upper) / (2 * len(reference))
        return adjusted


def percentile_columns(columns):
    # Save/attack/defence rates are compared to peers; total minutes and rating retain their scale.
    return tuple(c for c in columns if c.startswith("season_") and c.endswith("_per90"))


def temporal_folds(training):
    """Cada validación solo ve etiquetas que vencieron antes de su corte."""
    folds = []
    for cut in sorted(training.cutoff.unique()):
        previous = training.loc[training.cutoff.lt(cut) & training.horizon.lt(cut)]
        validation = training.loc[training.cutoff.eq(cut)]
        if previous.target.nunique() == 2 and validation.target.nunique() == 2:
            folds.append((previous, validation))
    if not folds:
        raise ValueError("No hay una validación interna con seis meses de separación")
    return folds


def screen_features(train, columns):
    result = []
    cases = {"all": train}
    cases.update({role: train.loc[train.position.eq(role)] for role in ROLES})
    for role, data in cases.items():
        for name in columns:
            observed = data[[name, "target"]].dropna()
            positives = int(observed.target.sum())
            rho = auc = auc_oriented = None
            if len(observed) >= 30 and observed[name].nunique() > 1 and 0 < positives < len(observed):
                rho = float(observed[name].corr(observed.target, method="spearman"))
                auc = float(roc_auc_score(observed.target, observed[name]))
                auc_oriented = max(auc, 1 - auc)
            result.append({"role":role,"feature":name,"rows":len(data),"observed":len(observed),
                           "positive":positives,"coverage":len(observed) / len(data) if len(data) else None,
                           "spearman":rho,"auc_high_value":auc,"auc_direction_free":auc_oriented})
    return pd.DataFrame(result)


def boruta_features(train, numeric, seed=42):
    try:
        from boruta import BorutaPy
    except ImportError as error:
        raise ValueError("Instala el extra [research] para ejecutar Boruta") from error
    position = RolePercentiles(percentile_columns(numeric)).fit_transform(train)
    imputed = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(position[numeric])
    forest = RandomForestClassifier(n_jobs=2, max_depth=7, min_samples_leaf=8,
                                    class_weight="balanced_subsample", random_state=seed)
    boruta = BorutaPy(forest, n_estimators=120, max_iter=24, random_state=seed, perc=100)
    boruta.fit(imputed, train.target.to_numpy(int))
    result = pd.DataFrame({"feature":numeric,"rank":boruta.ranking_,
                           "confirmed":boruta.support_,"tentative":boruta.support_weak_})
    selected = result.loc[result.confirmed, "feature"].tolist()
    if not selected:
        selected = result.loc[result.tentative, "feature"].tolist()
    return selected, result


def parameter_spaces(algorithms):
    spaces = {
        "logistic": {"C":[.03,.3,3.], "class_weight":[None,"balanced"]},
        "random_forest": {"max_depth":[7,None],"min_samples_leaf":[6,15],"max_features":["sqrt",.6]},
        "hist_gradient": {"learning_rate":[.04,.10],"max_leaf_nodes":[7,15],"l2_regularization":[.2,2.]},
        "xgboost": {"learning_rate":[.04,.10],"max_depth":[2,4],"min_child_weight":[3,10]},
    }
    return {name: list(ParameterGrid(spaces[name])) for name in algorithms}


def classifier(algorithm, params):
    if algorithm == "logistic":
        return LogisticRegression(max_iter=3000, random_state=42, **params)
    if algorithm == "random_forest":
        return RandomForestClassifier(n_estimators=140, n_jobs=2, random_state=42, **params)
    if algorithm == "hist_gradient":
        return HistGradientBoostingClassifier(max_iter=160, early_stopping=False, random_state=42, **params)
    if algorithm == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise ValueError("Instala el extra [research] para ejecutar XGBoost") from error
        return XGBClassifier(n_estimators=180, tree_method="hist", subsample=.85, colsample_bytree=.85,
                             n_jobs=2, random_state=42, **params)
    raise ValueError(f"Algoritmo desconocido: {algorithm}")


def pipeline(algorithm, params, numeric, *, categories=None):
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if algorithm == "logistic":
        numeric_steps.append(("scale", StandardScaler()))
    preprocess = ColumnTransformer([
        ("numbers", Pipeline(numeric_steps), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES if categories is None else categories),
    ])
    return Pipeline([("role",RolePercentiles(percentile_columns(numeric))), ("features",preprocess),
                     ("classifier",classifier(algorithm, params))])


def precision_recall_at_threshold(target, probability, threshold):
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    return {
        "rows": len(target), "alerted": int(tp + fp), "positive": int(tp + fn),
        "true_positive": int(tp), "false_positive": int(fp), "false_negative": int(fn), "true_negative": int(tn),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.,
        "accuracy": float(accuracy_score(target, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)) if (tp + fn) and (tn + fp) else None,
        "f1": float(f1_score(target, predicted, zero_division=0)),
    }


def choose_alert_threshold(folds, family, params, variant):
    targets, scores = [], []
    for training, validation, available, selected in folds:
        features = available if variant == "all" else selected
        model = pipeline(family, params, features).fit(training, training.target.astype(int))
        scores.extend(model.predict_proba(validation)[:, 1])
        targets.extend(validation.target.astype(int))
    precision, recall, thresholds = precision_recall_curve(targets, scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def add_classification_report(test, probability, threshold):
    report = precision_recall_at_threshold(test.target, probability, threshold)
    report["threshold"] = threshold
    report["by_league"] = {}
    for league, indices in test.groupby("league", sort=True).indices.items():
        report["by_league"][league] = precision_recall_at_threshold(
            test.iloc[indices].target, probability[indices], threshold,
        )
    return report


def summarize(test, probability, k):
    report = evaluate_ranking(test, probability, k)
    top = test[["cutoff", "player_id", "target"]].assign(score=probability).sort_values(
        ["cutoff", "score", "player_id"], ascending=[True, False, True],
    ).groupby("cutoff").head(k)
    positives = int(test.target.sum())
    report["top_k_true_positive"] = int(top.target.sum())
    report["top_k_recall"] = float(top.target.sum() / positives) if positives else None
    report["brier"] = float(brier_score_loss(test.target, probability))
    report["by_role"] = {}
    for role in ROLES:
        mask = test.position.eq(role).to_numpy()
        rows = test.loc[mask]
        if not rows.empty:
            scoring = evaluate_ranking(rows, probability[mask], k)
            report["by_role"][role] = {
                "rows":len(rows),"positive":int(rows.target.sum()),"average_precision":scoring["average_precision"],
                "precision_at_k":scoring["mean_precision_at_k"],
            }
    return report


def research_experiment(panel, test_from, output_dir, *, algorithms=None, k=20):
    if k < 1:
        raise ValueError("k tiene que ser positivo")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    boundary = pd.Timestamp(test_from)
    train, test = split_temporal(panel, boundary)
    numeric = model_columns(mask_by_role(train))
    public_features = [column for column in panel if column != "season_id" and (column in numeric or column.startswith("season_")
                                                   or column.endswith(("_180d", "_365d", "_90d")))]
    public_features = [c for c in public_features if pd.api.types.is_numeric_dtype(panel[c])]
    masked_train, masked_test = mask_by_role(train), mask_by_role(test)
    screen_features(masked_train, public_features).to_csv(output_dir / "univariate.csv", index=False)
    categories = []
    for column in CATEGORIES:
        records = train.groupby(column).target.agg(["size","mean"]).reset_index()
        categories.append(records.rename(columns={column:"category","size":"rows","mean":"positive_rate"})
                          .assign(feature=column))
    pd.concat(categories, ignore_index=True).to_csv(output_dir / "univariate_categories.csv", index=False)
    roles = pd.concat([train.assign(split="train"), test.assign(split="test")])
    roles.groupby(["split","position"]).target.agg(["size","sum"]).to_csv(output_dir / "coverage_by_role.csv")
    report_coverage = [
        {"feature":c,"train_observed":int(masked_train[c].count()),"test_observed":int(masked_test[c].count())}
        for c in public_features
    ]
    pd.DataFrame(report_coverage).to_csv(output_dir / "coverage_by_feature.csv", index=False)
    folds = temporal_folds(train)
    fold_inputs = []
    for training, validation in folds:
        available = model_columns(mask_by_role(training))
        selected, _ = boruta_features(training, available)
        fold_inputs.append((training, validation, available, selected))
    algorithms = algorithms or ["logistic","random_forest","hist_gradient","xgboost"]
    spaces = parameter_spaces(algorithms)
    variants = ["all", "boruta"] if all(x[3] for x in fold_inputs) else ["all"]
    trials = []
    for family, configurations in spaces.items():
        for variant in variants:
            for params in configurations:
                scores = []
                for training, validation, available, selected in fold_inputs:
                    features = available if variant == "all" else selected
                    estimator = pipeline(family,params,features).fit(training, training.target.astype(int))
                    probability = estimator.predict_proba(validation)[:, 1]
                    scores.append(evaluate_ranking(validation, probability, k))
                trials.append({"family":family,"features":variant,"params":params,
                               "validation_ap":float(np.mean([r["average_precision"] for r in scores])),
                               "validation_precision_at_k":float(np.mean([r["mean_precision_at_k"] for r in scores]))})
        print(f"Ajuste terminado: {family}", flush=True)
    trials.sort(key=lambda r:(-r["validation_ap"], -r["validation_precision_at_k"], r["family"]))
    pd.DataFrame([{**r,"params":json.dumps(r["params"],sort_keys=True)} for r in trials]).to_csv(
        output_dir / "hyperparameters.csv", index=False,
    )
    final_selected, boruta = boruta_features(train, numeric)
    boruta.to_csv(output_dir / "boruta.csv", index=False)

    best_all = next(row for row in trials if row["features"] == "all")
    importance_rows = defaultdict(list)
    for training, validation, available, _ in fold_inputs:
        estimator = pipeline(best_all["family"],best_all["params"],available).fit(training, training.target.astype(int))
        study = validation[[*CATEGORIES, *available]]
        importance = permutation_importance(estimator, study, validation.target.astype(int),
                                            scoring="average_precision", n_repeats=4, random_state=42, n_jobs=1)
        for name, values in zip(study.columns, importance.importances):
            importance_rows[name].extend(values.tolist())
    pd.DataFrame([{"feature":c,"mean_ap_drop":np.mean(values),"sd":np.std(values)}
                  for c, values in importance_rows.items()]).sort_values("mean_ap_drop",ascending=False).to_csv(
        output_dir / "permutation_validation.csv",index=False,
    )

    winners = {}
    chosen = next(row for row in trials if row["features"] == "all" or final_selected)
    for family in algorithms:
        for variant in variants:
            spec = next(r for r in trials if r["family"] == family and r["features"] == variant)
            if variant == "boruta" and not final_selected:
                continue
            features = numeric if variant == "all" else final_selected
            estimator = pipeline(family,spec["params"],features).fit(train, train.target.astype(int))
            probability = estimator.predict_proba(test)[:, 1]
            test_report = summarize(test, probability, k)
            alert_threshold = choose_alert_threshold(fold_inputs, family, spec["params"], variant)
            test_report["decision"] = add_classification_report(test, probability, alert_threshold)
            winners.setdefault(family,{})[variant] = {**spec, "used_features":len(features), "test":test_report}
            if spec is chosen:
                joblib.dump(estimator,output_dir / "classifier.joblib")
                test[["player_id","name","league","team","position","cutoff","target"]].assign(
                    probability=probability, alert=probability >= alert_threshold,
                ).sort_values("probability",ascending=False).to_csv(output_dir / "test_predictions.csv",index=False)
    market = pipeline("logistic", {"C":.3}, list(MARKET_FEATURES)).fit(train, train.target.astype(int))
    baselines = {
        "market_logistic": summarize(test, market.predict_proba(test)[:, 1], k),
        "momentum": evaluate_ranking(test, test.previous_return.fillna(0).to_numpy(), k),
    }
    report = {"train_rows":len(train),"test_rows":len(test),"test_from":str(boundary.date()),
              "validation_dates":[str(v.cutoff.iloc[0].date()) for _,v,_,_ in fold_inputs],
              "test_previously_inspected":True, "top_k":k, "trials":len(trials), "chosen_on_validation":chosen,
              "boruta_confirmed":int(boruta.confirmed.sum()),"boruta_tentative":int(boruta.tentative.sum()),
              "available_numeric":len(numeric),"baselines":baselines,"models":winners}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


def run_research(panel, test_from, output_dir, *, algorithms=None, k=20):
    with threadpool_limits(limits=2):
        return research_experiment(panel,test_from,output_dir,algorithms=algorithms,k=k)
