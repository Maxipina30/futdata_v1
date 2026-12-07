"""Point-in-time scouting forecast from capturable, current roster features."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from futval.annual_features import ROLE_BY_POSITION
from futval.annual_model import ResidualDistribution, point_scores, probability_threshold, train_slice
from futval.research import precision_recall_at_threshold
from futval.research_data import role_frame
from futval.season_panel import build_season_panel
from futval.scouting_form import FORM_FEATURES, add_form, capture_coverage, load_form


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/sources"
FEATURES = ["age", "log_value", "momentum", "league", "position"]
JUMP_TARGETS = {"rise_25": .25, "rise_50": .50, "rise_100": 1.00}


def dated_roles(panel, database):
    import duckdb
    with duckdb.connect(str(database),read_only=True) as con:
        con.register("cohort",pd.DataFrame({"id":sorted(panel.player_id.astype(int).unique())}))
        rows = con.sql("""
            SELECT l.player_id, l.date, l.position
            FROM game_lineups l JOIN cohort ON l.player_id=cohort.id
            WHERE l.type='starting_lineup' AND l.date >= DATE '2020-01-01'
        """).df()
    rows["date"] = pd.to_datetime(rows.date)
    rows["role"] = rows.position.map(ROLE_BY_POSITION)
    rows = rows.dropna(subset="role")
    pieces = []
    for cutoff, group in panel.groupby("cutoff"):
        wins = rows.loc[rows.date.lt(cutoff) & rows.date.ge(cutoff-pd.Timedelta(days=365))].groupby(
            ["player_id","role"]).size().rename("n").reset_index()
        wins = wins.loc[wins.n.ge(2) & wins.n.eq(wins.groupby("player_id").n.transform("max"))]
        consensus = wins.drop_duplicates("player_id",keep=False).set_index("player_id").role
        pieces.append(group.assign(position=group.position.where(group.position.ne("Unknown"),
            group.player_id.map(consensus).fillna("Unknown"))))
    return pd.concat(pieces,ignore_index=True)


def historical(sources, cuts):
    database = sources / "transfermarkt-datasets.duckdb"
    base, _ = build_season_panel(
        sources/"sofascore-season-expansion.jsonl", database, ROOT/"data/pilot-sofascore/ids.csv",
        cuts=[str(cut.date()) for cut in cuts],
        standings_path=sources/"sofascore-season-standings.jsonl", months=12,
        history_path=sources/"sofascore-season-history.jsonl", max_value_age=None, last_published_target=True,
        chile_squads=sources/"transfermarkt-chile-squads.jsonl",
        chile_matches=sources/"sofascore-chile-match-history.jsonl",
        chile_histories=sources/"transfermarkt-chile-history.jsonl", roster_first=True,
    )
    base = base.dropna(subset=["return","future_eur"]).merge(
        role_frame(sources/"sofascore-season-roles.jsonl").astype({"season_id": "float64", "sofascore_id": "float64"}),
        on=["season_id","sofascore_id"],how="left",validate="many_to_one")
    base["position"] = base.pop("verified_role").fillna("Unknown")
    base = dated_roles(base,database)
    base["up"] = base.future_eur.gt(base.current_eur).astype(int)
    for name, threshold in JUMP_TARGETS.items():
        base[name] = base.future_eur.ge(base.current_eur * (1 + threshold)).astype(int)
    base["momentum"] = np.log1p(base.previous_return)
    base["log_return"] = np.log1p(base["return"])
    return base


def models(kind):
    from xgboost import XGBClassifier, XGBRegressor

    if kind != "magnitude":
        return {
            "logistic":LogisticRegression(C=.3,max_iter=1200),
            "forest":RandomForestClassifier(max_depth=7,min_samples_leaf=25,n_estimators=150,n_jobs=2,random_state=42),
            "boosting":HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=9,learning_rate=.05,random_state=42),
            "xgboost": XGBClassifier(n_estimators=160, max_depth=4, min_child_weight=5, learning_rate=.1,
                                     n_jobs=2, tree_method="hist", random_state=42),
        }
    return {
        "ridge":Ridge(alpha=20),
        "forest":RandomForestRegressor(max_depth=7,min_samples_leaf=25,n_estimators=150,n_jobs=2,random_state=42),
        "boosting":HistGradientBoostingRegressor(loss="absolute_error",max_iter=150,max_leaf_nodes=9,learning_rate=.05,
                                                 random_state=42),
        "xgboost": XGBRegressor(n_estimators=160, max_depth=4, min_child_weight=5, learning_rate=.1,
                                 n_jobs=2, objective="reg:absoluteerror", tree_method="hist", random_state=42),
    }


def fit_model(train, kind, key):
    name, mode = key
    cats = ["position"] if mode == "without_league" else ["position","league"]
    numbers = ["age","log_value"] if mode == "without_momentum" else ["age","log_value","momentum"]
    if mode == "rolling":
        numbers.extend(FORM_FEATURES)
    pre = ColumnTransformer([
        ("numeric",Pipeline([("fill",SimpleImputer(add_indicator=True)),("scale",StandardScaler())]),numbers),
        ("category",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cats),
    ])
    model = Pipeline([("data",pre),("model",models(kind)[name])])
    inputs = [*FEATURES, *FORM_FEATURES] if mode == "rolling" else FEATURES
    return model.fit(train[inputs], train["log_return" if kind == "magnitude" else kind])


def forecast(model, rows, kind):
    inputs = rows[model.feature_names_in_]
    if kind != "magnitude":
        return model.predict_proba(inputs)[:,1]
    return model.predict(inputs)


def prior_prices(sources, ids, date):
    import duckdb

    with duckdb.connect(str(sources/"transfermarkt-datasets.duckdb"),read_only=True) as con:
        con.register("candidates",pd.DataFrame({"id":[int(pid) for pid in ids]}))
        base = con.execute("""
            SELECT v.player_id::VARCHAR AS player_id, v.date, v.market_value_in_eur AS prior
            FROM player_valuations v JOIN candidates p ON p.id=v.player_id
            WHERE v.date <= CAST(? AS DATE) AND v.market_value_in_eur > 0
            QUALIFY row_number() OVER (PARTITION BY v.player_id ORDER BY v.date DESC)=1
        """,[str(date.date())]).df()
    supplemental = []
    with (sources/"transfermarkt-chile-history.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            pid = str(row["player_id"])
            if pid not in ids:
                continue
            for price in row["values"]:
                valuation_date = pd.to_datetime(price.get("datum_mw"),format="%d/%m/%Y",errors="coerce")
                if pd.notna(valuation_date) and valuation_date<=date and (price.get("y") or 0)>0:
                    supplemental.append((pid,valuation_date,price["y"]))
    additional = pd.DataFrame(supplemental,columns=["player_id","date","prior"])
    base["date"] = pd.to_datetime(base.date)
    return (pd.concat([base,additional],ignore_index=True).sort_values("date",kind="stable")
            .drop_duplicates("player_id",keep="last").set_index("player_id").prior)


def prepare_current(snapshot, sources):
    current = pd.DataFrame(snapshot["players"])
    cutoff = pd.Timestamp(snapshot["cutoff"])
    if current.player_id.duplicated().any() or current.value.le(0).any():
        raise ValueError("Identidades repetidas o valores inválidos en la captura vigente")
    birthday = pd.to_datetime(current.birth)
    age = cutoff.year - birthday.dt.year
    before = birthday.dt.month.gt(cutoff.month) | (birthday.dt.month.eq(cutoff.month) & birthday.dt.day.gt(cutoff.day))
    current["age"] = (cutoff - birthday).dt.days / 365.2425
    current["display_age"] = (age - before.astype(int)).astype(int)
    current["log_value"] = np.log(current.value)
    previous = prior_prices(sources,set(current.player_id),cutoff-pd.DateOffset(years=1))
    current["momentum"] = np.log(current.value / current.player_id.map(previous))
    return current


def classify_scores(test, scores, threshold):
    report = precision_recall_at_threshold(test.up, scores, threshold)
    report["ap"] = float(average_precision_score(test.up,scores)) if test.up.any() else None
    report["brier"] = float(brier_score_loss(test.up,scores))
    report["threshold"] = threshold
    report["lowered"] = int((test["return"].lt(0).to_numpy() & (scores>=threshold)).sum())
    report["flat"] = int((test["return"].eq(0).to_numpy() & (scores>=threshold)).sum())
    return report


def jump_scores(rows, kind, probability, point):
    labels = rows[kind].to_numpy()
    ranking = np.lexsort((rows.player_id.to_numpy(), -probability))
    shortlist = labels[ranking[:20]]
    point_alerts = point >= JUMP_TARGETS[kind]
    return {
        "rows": len(rows), "positives": int(labels.sum()),
        "ap": float(average_precision_score(labels, probability)) if labels.any() else None,
        "brier": float(brier_score_loss(labels, probability)),
        "top_n": len(shortlist), "top_hits": int(shortlist.sum()),
        "point_alerts": int(point_alerts.sum()), "point_hits": int(labels[point_alerts].sum()),
    }


def capped_probabilities(any_rise, scores):
    # The more demanding event is a subset of the earlier one.
    return dict(zip(JUMP_TARGETS, np.minimum.accumulate([any_rise, *scores], axis=0)[1:]))


def semiyearly_cuts():
    # The last January cut has twelve months of published outcomes in the historical valuation archive.
    return pd.date_range("2022-01-01", "2025-01-01", freq="6MS")


def finished_cuts(dates, cutoff):
    return [date for date in dates if date < cutoff and date + pd.DateOffset(months=12) <= cutoff]


def run(args):
    output = args.output
    output.mkdir(parents=True,exist_ok=True)
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    current = prepare_current(snapshot, args.sources)
    live_cutoff = pd.Timestamp(snapshot["cutoff"])
    holdouts = set(pd.to_datetime(["2023-12-05", "2024-12-05"])) if args.lineups else set()
    scheduled = set(semiyearly_cuts()) if args.lineups else set(pd.to_datetime(
        [f"{year}-12-05" for year in range(2021, 2025)]))
    dates = sorted(scheduled | holdouts)
    data = historical(args.sources, dates)
    print(f"{len(data)} observaciones etiquetadas antes de unir el rendimiento.", flush=True)
    coverage, incomplete_history = {}, {}
    if args.lineups:
        appearances, fixtures, manifest = load_form(args.sources / "transfermarkt-datasets.duckdb",
                                                     args.sources, current, args.lineups)
        if manifest.get("errors"):
            raise ValueError("Hay ediciones pendientes en el registro de calendarios de SofaScore")
        for cut in dates + [live_cutoff]:
            coverage[str(cut.date())] = capture_coverage(fixtures, manifest, cut)
        for cut in dates + [live_cutoff]:
            date_text = str(cut.date())
            group = current if cut == live_cutoff else data.loc[data.cutoff.eq(cut)]
            details = coverage[date_text]
            included = {league for league, entry in details.items() if entry["fixtures"] and
                        entry["lineups"] / entry["fixtures"] >= .85}
            incomplete = group.loc[~group.league.isin(included), "league"].value_counts()
            if incomplete.empty:
                continue
            if cut == live_cutoff:
                raise ValueError(f"Ventana vigente incompleta al {date_text}: {', '.join(sorted(incomplete.index))}")
            incomplete_history[date_text] = {league: int(count) for league, count in incomplete.items()}
            data = data.loc[~(data.cutoff.eq(cut) & data.league.isin(incomplete.index))]
        if incomplete_history:
            print(f"Ligas históricas excluidas por cobertura insuficiente: {incomplete_history}", flush=True)
        data = pd.concat([add_form(group, appearances, cut, coverage[str(cut.date())])
                          for cut, group in data.groupby("cutoff")], ignore_index=True)
        current = add_form(current, appearances, live_cutoff, coverage[snapshot["cutoff"]])
        print(f"{len(appearances)} apariciones enlazadas; "
              f"{current.matches_12m.notna().sum()} pronósticos con estadísticas observadas.", flush=True)
    training = data.loc[data.cutoff.isin(scheduled)]
    schedule_name = "semiannual" if args.lineups else "december"
    cohort_columns = ["cutoff", "horizon", "player_id", "name", "team", "club_id",
                      "affiliation_date", "affiliation_source", "season_id", "current_eur", "future_eur",
                      "return", "up", *FEATURES]
    data[cohort_columns + (list(FORM_FEATURES) if args.lineups else [])].to_csv(
        output / f"{schedule_name}_panel.csv", index=False)
    kinds = ("up", "magnitude", *JUMP_TARGETS)
    keys = {kind: ([(family, mode) for family in ("boosting", "xgboost") for mode in ("league", "rolling")]
                   if args.lineups else
                   [(name, mode) for name in models(kind)
                    for mode in (("league", "without_league") if kind in JUMP_TARGETS else
                                 ("league", "without_league", "without_momentum"))])
            for kind in kinds}
    cached, trials, tests = {}, [], {}
    for cut in dates:
        train = train_slice(training, cut)
        future = data.loc[data.cutoff.eq(cut)]
        if len(train)<500 or future.up.nunique()<2:
            continue
        for kind, candidates in keys.items():
            for key in candidates:
                scores = forecast(fit_model(train,kind,key),future,kind)
                if kind == "up":
                    loss = brier_score_loss(future.up, scores)
                elif kind == "magnitude":
                    loss = point_scores(future, np.expm1(scores))["mae_pp"]
                else:
                    loss = 1 - average_precision_score(future[kind], scores)
                cached[cut,kind,key] = (future,scores,loss)
                trials.append({"cutoff":str(cut.date()),"target":kind,"family":key[0],"mode":key[1],"error":float(loss)})
        print(f"Corte {cut.date()}: {len(train)} train / {len(future)} prueba", flush=True)
    audited_dates = sorted({item[0] for item in cached})

    def choose(kind, prior, mode=None):
        required = mode or ("rolling" if args.lineups else None)
        candidates = [key for key in keys[kind] if required is None or key[1] == required]
        return min(candidates, key=lambda key: (np.mean([cached[d, kind, key][2] for d in prior]), key))

    def distribution(prior, key):
        estimates = np.concatenate([cached[d,"magnitude",key][1] for d in prior])
        labels = np.concatenate([cached[d,"magnitude",key][0].log_return.to_numpy() for d in prior])
        return ResidualDistribution(estimates,labels)

    def decision_threshold(prior, key):
        scores = np.concatenate([cached[d,"up",key][1] for d in prior])
        labels = np.concatenate([cached[d,"up",key][0].up.to_numpy() for d in prior])
        return probability_threshold(labels,scores,0.)

    for cut in audited_dates:
        prior = finished_cuts([date for date in audited_dates if date in scheduled], cut)
        if not prior:
            continue
        up_key, magnitude_key = choose("up",prior),choose("magnitude",prior)
        future,scores,_ = cached[cut,"up",up_key]
        threshold = decision_threshold(prior,up_key)
        jump_keys = {kind: choose(kind, prior) for kind in JUMP_TARGETS}
        jump_probabilities = capped_probabilities(scores, [cached[cut, kind, key][1] for kind, key in jump_keys.items()])
        outputs = distribution(prior,magnitude_key).forecast(cached[cut,"magnitude",magnitude_key][1]).set_axis(future.index)
        observed = future.join(outputs)
        band = observed["return"].between(observed.return_p10,observed.return_p90)
        affordable_youth = observed.age.lt(25) & observed.current_eur.lt(1_000_000)
        cohort = observed.loc[affordable_youth].assign(
            estimated_gain=lambda x:x.current_eur*x.estimated_return,
            observed_gain=lambda x:x.current_eur*x["return"],
        )
        shortlist = cohort.sort_values(["estimated_gain","player_id"],ascending=[False,True]).head(20)
        tests[str(cut.date())] = {
            "horizon":str(future.horizon.iloc[0].date()),"seen":len(future),
            "trainPlayers":int(train_slice(training,cut).player_id.nunique()),"trainRows":len(train_slice(training,cut)),
            "seasonalHoldout": cut in holdouts,
            "playersWithForm": int(future.matches_12m.notna().sum()) if args.lineups else None,
            "classifier":up_key[0],"regressor":magnitude_key[0],"validationCuts":[str(d.date()) for d in prior],
            "direction":classify_scores(future,scores,threshold),
            "magnitude":{**point_scores(future,outputs.estimated_return.to_numpy()),"intervalCoverage":float(band.mean())},
            "noChange":point_scores(future,np.zeros(len(future)))["mae_pp"],
            "marketReference": (cached[cut, "magnitude", choose("magnitude", prior, "league")][2]
                                if args.lineups else None),
            "affordableYouth": {
                "direction":classify_scores(cohort,scores[affordable_youth.to_numpy()],threshold),
                "magnitude":point_scores(cohort,cohort.estimated_return.to_numpy()),
                "shortlist":{"players":len(shortlist),"raised":int(shortlist.up.sum()),
                            "median_gain_eur":float(shortlist.observed_gain.median())},
            } if not cohort.empty else None,
            "leagues":{league:classify_scores(future.iloc[indices],scores[indices],threshold)
                       for league,indices in future.groupby("league").indices.items()},
            "jumps": {kind: {**jump_scores(future, kind, chance, outputs.estimated_return.to_numpy()),
                             "model": jump_keys[kind][0],
                             "leagues": {league: jump_scores(future.iloc[indices], kind, chance[indices],
                                                             outputs.estimated_return.to_numpy()[indices])
                                         for league, indices in future.groupby("league").indices.items()}}
                      for kind, chance in jump_probabilities.items()},
        }

    cutoff = pd.Timestamp(snapshot["cutoff"])
    available = train_slice(training, cutoff)
    prior = finished_cuts([date for date in audited_dates if date in scheduled], cutoff)
    if not tests or not prior or available.empty:
        raise ValueError("La fecha actual requiere una prueba anterior y resultados ya observados")
    up_key,magnitude_key = choose("up",prior),choose("magnitude",prior)
    classifier = fit_model(available,"up",up_key)
    regressor = fit_model(available,"magnitude",magnitude_key)
    threshold = decision_threshold(prior,up_key)
    residuals = distribution(prior,magnitude_key)
    point = forecast(regressor,current,"magnitude")
    probability = forecast(classifier,current,"up")
    jump_keys = {kind: choose(kind, prior) for kind in JUMP_TARGETS}
    jump_models = {kind: fit_model(available, kind, key) for kind, key in jump_keys.items()}
    jump_probabilities = capped_probabilities(probability, [
        forecast(model, current, kind) for kind, model in jump_models.items()
    ])
    projected = current.join(residuals.forecast(point)).assign(**{
        f"prob_{kind}": chance for kind, chance in jump_probabilities.items()
    })
    projected = projected.assign(probability_up=probability,signal=probability>=threshold,
        estimated_eur=lambda x:x.value*(1+x.estimated_return),lower_eur=lambda x:x.value*(1+x.return_p10),
        upper_eur=lambda x:x.value*(1+x.return_p90))
    projected["nationalities"] = projected.nationalities.map(lambda names:"|".join(names))
    projected.to_csv(output/"current.csv",index=False)
    pd.DataFrame(trials).to_csv(output / f"{schedule_name}_grid.csv", index=False)
    joblib.dump({"classifier": classifier, "regressor": regressor, "residuals": residuals,
                 "threshold": threshold, "jump_models": jump_models}, output/"current.joblib")
    audit = {
        "cutoff":snapshot["cutoff"],"horizon":str((cutoff+pd.DateOffset(years=1)).date()),"classifier":up_key[0],
        "classifierMode":up_key[1],"regressor":magnitude_key[0],"regressorMode":magnitude_key[1],
        "trainRows":len(available),"trainPlayers":int(available.player_id.nunique()),
        "validationCuts":[str(d.date()) for d in prior],"threshold":threshold,
        "jumpModels": {kind: {"family": key[0], "mode": key[1]} for kind, key in jump_keys.items()},
        "historicalCounts": {str(date.date()): {league: int(count) for league, count in frame.league.value_counts().items()}
                             for date, frame in data.groupby("cutoff")},
        "schedule": schedule_name, "trainingCuts": sorted({str(date.date()) for date in available.cutoff}),
        "formCoverage": coverage, "incompleteHistoricalCoverage": incomplete_history,
        "playersWithForm": int(current.matches_12m.notna().sum()) if args.lineups else None,
        "trainWithForm": int(available.matches_12m.notna().sum()) if args.lineups else None,
        "tests":tests,"snapshotErrors":snapshot["errors"],"scheduledClubs":snapshot["scheduled_clubs"],
        "ambiguous":len(snapshot["ambiguous_player_ids"]),
        "playersWithMom":int(current.momentum.notna().sum()),
    }
    (output/"current_summary.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print(f"{len(projected)} pronósticos al {cutoff.date()} · {projected.league.nunique()} ligas",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path,default=SOURCES)
    parser.add_argument("--snapshot",required=True,type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"artifacts/scouting-current")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--lineups", type=Path, nargs="+", help="Capturas de SofaScore para el pronóstico")
    inputs.add_argument("--market-only", action="store_true", help="Reproducir la referencia histórica de mercado")
    args = parser.parse_args()
    if not args.market_only and args.lineups is None:
        args.lineups = [args.sources / "sofascore-dated-lineups.jsonl"]
        chile = args.sources / "sofascore-chile-dated-lineups.jsonl"
        if chile.is_file():
            args.lineups.append(chile)
    with threadpool_limits(limits=2):
        run(args)

