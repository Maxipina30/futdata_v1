"""Pronostica si la valoración publicada subirá en doce meses."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from .annual_model import features_for, pipeline_input, probability_threshold, train_slice
from .model import read_dataset
from .research import pipeline, precision_recall_at_threshold


def fit_model(fit, family, mode, params):
    cols = features_for(fit, mode)
    league = ["league", "position"] if mode != "without_league" else ["position"]
    model = pipeline(family, params, cols, categories=league)
    return model.fit(fit,fit["goes_up"])


def classify_annual_up(path, output, test_from):
    annual = read_dataset(path)
    if not annual.horizon_months.eq(12).all():
        raise ValueError("Se requiere un panel anual")
    labeled = pipeline_input(annual.dropna(subset=["return","future_eur"])).copy()
    labeled["goes_up"] = labeled.future_eur.gt(labeled.current_eur).astype(int)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spaces = {
        "logistic": {"C":[.03,.3,3.]},
        "random_forest": {"max_depth":[6,12],"min_samples_leaf":[10,30]},
        "hist_gradient": {"learning_rate":[.04,.10],"max_leaf_nodes":[7,15]},
        "xgboost": {"learning_rate":[.04,.10],"max_depth":[2,4],"min_child_weight":[5]},
    }
    specs = [(name,mode,json.dumps(params,sort_keys=True)) for name, grid in spaces.items()
             for params in ParameterGrid(grid) for mode in ("full","without_league")]
    specs.append(("logistic","market",json.dumps({"C":.3})))
    by_cut, results, forecasts = {}, [], {}
    dates = sorted(labeled.cutoff.unique())
    for date in dates:
        fit = train_slice(labeled, date)
        future = labeled.loc[labeled.cutoff.eq(date)]
        if len(fit)<200 or len(future)<100 or fit.goes_up.nunique()<2 or future.goes_up.nunique()<2:
            continue
        by_cut[date]=(fit,future)
        for family, mode, key in specs:
            est = fit_model(fit,family,mode,json.loads(key))
            score = est.predict_proba(future)[:,1]
            forecasts[date,family,mode,key]=score
            results.append({"cutoff":date,"family":family,"mode":mode,"params":key,
                            "brier":brier_score_loss(future.goes_up,score),
                            "ap":average_precision_score(future.goes_up,score)})
        print(f"Subida anual, corte {date.date()}: {len(specs)} configuraciones",flush=True)
    metrics=pd.DataFrame(results)
    metrics.to_csv(output/"grid-up.csv",index=False)
    summaries, exports = {}, []
    for date,(fit,future) in by_cut.items():
        validation=[earlier for earlier,(_,validation_rows) in by_cut.items()
                    if earlier < date and validation_rows.horizon.max() <= date]
        if date < pd.Timestamp(test_from) or not validation:
            continue
        summary = (metrics.loc[metrics.cutoff.isin(validation)]
                   .groupby(["family","mode","params"],as_index=False)
                   .agg(brier=("brier","mean"),ap=("ap","mean")).sort_values(["brier","ap"],ascending=[True,False]))
        chosen = summary.iloc[0]
        family, mode, key = chosen.family,chosen["mode"],chosen.params
        calibration = np.concatenate([forecasts[d,family,mode,key] for d in validation])
        actual = np.concatenate([by_cut[d][1].goes_up.to_numpy() for d in validation])
        threshold = probability_threshold(actual,calibration,0.)
        score = forecasts[date,family,mode,key]
        marked = score >= threshold
        result = precision_recall_at_threshold(future.goes_up,score,threshold)
        result["brier"] = float(brier_score_loss(future.goes_up,score))
        result["ap"] = float(average_precision_score(future.goes_up,score))
        result["threshold"] = threshold
        result["losses_among_marked"] = int((marked & future["return"].lt(0).to_numpy()).sum())
        result["unchanged_among_marked"] = int((marked & future["return"].eq(0).to_numpy()).sum())
        region = {}
        for league, ids in future.groupby("league").indices.items():
            rows = future.iloc[ids]
            region[league] = precision_recall_at_threshold(rows.goes_up,score[ids],threshold)
            region[league]["values_updated"] = int(rows.valuation_updated_in_horizon.eq(True).sum())
        result["by_league"] = region
        model = fit_model(fit,family,mode,json.loads(key))
        joblib.dump({"model":model,"threshold":threshold},output/f"up-{date.date()}.joblib")
        fields = ["player_id","name","team","league","cutoff","horizon","current_eur","future_eur","return",
                  "valuation_age_days","valuation_updated_in_horizon"]
        enriched = future[fields].assign(probability_up=score, predicts_up=marked, actual_up=future.goes_up)
        exports.append(enriched.sort_values(["probability_up","player_id"],ascending=[False,True]))
        summaries[str(date.date())] = {
            "model":{"family":family,"mode":mode,"params":json.loads(key)},
            "training_rows":len(fit),"training_players":int(fit.player_id.nunique()),
            "validation_cuts":[str(d.date()) for d in validation],"test":result,
        }
    if not exports:
        raise ValueError("Falta prueba anual con una validación previa")
    all_rows = pd.concat(exports,ignore_index=True)
    all_rows.to_csv(output/"sube.csv",index=False)
    chile = all_rows.loc[all_rows.league.eq("CHL1")].copy()
    chile["probabilidad_subir_pct"] = (100 * chile.probability_up).round(1)
    chile["pronostico"] = np.where(chile.predicts_up,"Sube","No sube")
    chile["resultado_real"] = np.select([chile["return"].gt(0),chile["return"].lt(0)],["Subió","Bajó"],default="Igual")
    chile["cambio_real_pct"] = (100 * chile["return"]).round(1)
    chile = chile.rename(columns={"name":"jugador","team":"club","cutoff":"fecha_prediccion","horizon":"fecha_objetivo",
                                  "current_eur":"valor_inicial_eur","future_eur":"valor_observado_eur",
                                  "valuation_age_days":"dias_desde_ultima_tasacion"})
    fields = ["jugador","club","fecha_prediccion","fecha_objetivo","probabilidad_subir_pct","pronostico",
              "resultado_real","valor_inicial_eur","valor_observado_eur","cambio_real_pct","dias_desde_ultima_tasacion"]
    chile[fields].sort_values(["fecha_prediccion","probabilidad_subir_pct"],ascending=False).to_csv(
        output/"sube_chile.csv",index=False,encoding="utf-8-sig")
    (output/"summary-up.json").write_text(json.dumps(summaries,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return summaries


def run_annual_up(path, output, test_from):
    with threadpool_limits(limits=2):
        return classify_annual_up(path,output,test_from)
