"""Construcción de observaciones jugador-fecha sin incorporar datos futuros."""
from pathlib import Path

import numpy as np
import pandas as pd

from .sofascore import CONTEXT_COLUMNS, DEEP_COUNTS, DEEP_INPUTS, DEEP_RATIOS

STATS = ("goals", "assists", "shots", "key_passes", "interceptions", "saves")
OPTIONAL_MATCH_STATS = STATS[2:]
WINDOWS = (90, 180)
DEEP_EXTRAS = tuple(key for key in DEEP_INPUTS if key not in {"minutes", *STATS})
DEEP_FEATURES = tuple(
    name for days in WINDOWS for name in (
        *(f"{key}_per90_{days}d" for key in DEEP_COUNTS if key not in STATS),
        *(f"{key}_{days}d" for key in DEEP_RATIOS),
        f"rating_weighted_{days}d", f"starts_{days}d", f"plus_minus_minutes_{days}d",
    )
)
SUPPLEMENTAL = (*DEEP_FEATURES, *CONTEXT_COLUMNS)
CATEGORIES = ("position", "league")
NUMERIC = (
    "age", "log_value", "previous_return", "valuation_age_days",
    *(f"{stat}_{days}d" for days in WINDOWS for stat in ("minutes", "matches")),
    *(f"{stat}_per90_{days}d" for days in WINDOWS for stat in STATS),
    *SUPPLEMENTAL,
)
FEATURES = (*CATEGORIES, *NUMERIC)


def read_input(folder, name, columns, date_columns=(), numeric=(), *, optional=False, nullable=(), optional_columns=(), signed=()):
    path = Path(folder) / f"{name}.csv"
    if optional and not path.exists():
        return pd.DataFrame({"player_id": pd.Series(dtype="string"),
                             "covered_through": pd.Series(dtype="datetime64[ns]")})
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    missing = set(columns) - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name}: faltan columnas {', '.join(sorted(missing))}")
    data = raw.reindex(columns=[*columns, *optional_columns]).copy()
    for column in (*nullable, *optional_columns):
        data[column] = data[column].replace("", pd.NA)
    for column in columns:
        data[column] = data[column].str.strip()
        if column not in nullable and data[column].eq("").any():
            raise ValueError(f"{path.name}: {column} contiene valores vacíos")
    for column in date_columns:
        data[column] = pd.to_datetime(data[column], format="%Y-%m-%d", errors="raise")
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="raise").astype(float)
        if not np.isfinite(data[column].dropna()).all() or (column not in signed and data[column].lt(0).any()):
            raise ValueError(f"{path.name}: {column} tiene un valor numérico inválido")
    return data


def unique(frame, columns, name):
    if frame.duplicated(list(columns)).any():
        raise ValueError(f"{name}: claves duplicadas en {', '.join(columns)}")


def load_inputs(folder):
    players = read_input(folder, "players", ("player_id", "name", "birth_date", "position"), ("birth_date",))
    matches = read_input(
        folder, "matches", ("player_id", "match_id", "date", "league", "team", "minutes", *STATS),
        ("date",), ("minutes", *STATS, *DEEP_EXTRAS), nullable=OPTIONAL_MATCH_STATS,
        optional_columns=("match_position", *DEEP_EXTRAS), signed=("plus_minus",),
    )
    values = read_input(folder, "valuations", ("player_id", "date", "value_eur"), ("date",), ("value_eur",))
    coverage = read_input(folder, "coverage", ("player_id", "covered_through"), ("covered_through",), optional=True)
    for name, frame, key in (
        ("players", players, ("player_id",)), ("matches", matches, ("player_id", "match_id")),
        ("valuations", values, ("player_id", "date")), ("coverage", coverage, ("player_id",)),
    ):
        unique(frame, key, name)
        if not frame["player_id"].isin(players["player_id"]).all():
            raise ValueError(f"{name}: hay IDs ausentes en players.csv")
    if players.empty or matches.empty or values.empty or values["value_eur"].le(0).any():
        raise ValueError("players, matches y valuations deben tener datos y todos los valores deben ser mayores que cero")
    return players, matches, values, coverage


def latest_values(values, cutoff, prefix):
    current = values.loc[values["date"].le(cutoff)].drop_duplicates("player_id", keep="last")
    return current.rename(columns={"date": f"{prefix}_date", "value_eur": f"{prefix}_eur"})


def performance(matches, cutoff):
    recent = matches.loc[matches["date"].between(cutoff - pd.Timedelta(days=180), cutoff, inclusive="right")]
    recent = recent.loc[recent["minutes"].gt(0)]
    latest = recent.drop_duplicates("player_id", keep="last")[["player_id", "league", "team"]].set_index("player_id")
    latest["match_position"] = recent.groupby("player_id")["match_position"].last()
    for days in WINDOWS:
        suffix = f"{days}d"
        window = recent.loc[recent["date"].gt(cutoff - pd.Timedelta(days=days))]
        grouped = window.groupby("player_id")
        rates = tuple(dict.fromkeys((*STATS, *DEEP_COUNTS)))
        totals = grouped[["minutes", *rates]].sum(min_count=1).reindex(latest.index)
        latest[f"matches_{suffix}"] = grouped.size().reindex(latest.index, fill_value=0)
        latest[f"minutes_{suffix}"] = totals["minutes"].fillna(0)
        for stat in rates:
            observed_minutes = window.loc[window[stat].notna()].groupby("player_id")["minutes"].sum()
            latest[f"{stat}_per90_{suffix}"] = 90 * totals[stat] / observed_minutes
        for feature, (num, den) in DEEP_RATIOS.items():
            paired = window.loc[window[num].notna() & window[den].notna()].groupby("player_id")
            latest[f"{feature}_{suffix}"] = paired[num].sum() / paired[den].sum().replace(0, np.nan)
        rated = window.loc[window["rating"].notna()].copy()
        rated["weighted_rating"] = rated["rating"] * rated["minutes"]
        by_player = rated.groupby("player_id")
        latest[f"rating_weighted_{suffix}"] = by_player["weighted_rating"].sum() / by_player["minutes"].sum()
        latest[f"starts_{suffix}"] = grouped["started"].sum(min_count=1)
        latest[f"plus_minus_minutes_{suffix}"] = window.loc[window["plus_minus"].notna()].groupby("player_id")["minutes"].sum()
    return latest.reset_index()


def build_dataset(folder, cuts, *, months=6, threshold=0.25, max_value_age=270):
    if months < 1 or not np.isfinite(threshold) or threshold <= 0 or max_value_age < 1:
        raise ValueError("Meses, umbral y antigüedad máxima deben ser positivos")
    players, matches, values, coverage = load_inputs(folder)
    context = None
    if (Path(folder) / "context.csv").is_file():
        context = read_input(folder, "context", ("player_id", "cutoff"), ("cutoff",), CONTEXT_COLUMNS,
                             optional_columns=CONTEXT_COLUMNS, signed=("club_gd_per_game",))
        unique(context, ("player_id", "cutoff"), "context")
    values = values.sort_values(["date", "player_id"])
    matches = matches.sort_values(["date", "match_id", "player_id"])
    dates = pd.DatetimeIndex(pd.to_datetime(list(cuts), format="%Y-%m-%d", errors="raise")).unique().sort_values()
    if dates.empty or dates.hasnans:
        raise ValueError("Indica al menos una fecha de corte válida")

    max_age = pd.Timedelta(days=max_value_age)
    snapshots = []
    for cutoff in dates:
        horizon = cutoff + pd.DateOffset(months=months)
        current = latest_values(values, cutoff, "current")
        prior_cutoff = cutoff - pd.DateOffset(months=6)
        prior = latest_values(values, prior_cutoff, "prior")
        prior = prior.loc[(prior_cutoff - prior["prior_date"]).le(max_age)]
        future = latest_values(values, horizon, "future")
        frame = (performance(matches, cutoff)
                 .merge(players, on="player_id", validate="one_to_one")
                 .merge(current, on="player_id", validate="one_to_one")
                 .merge(prior, on="player_id", how="left", validate="one_to_one")
                 .merge(future, on="player_id", how="left", validate="one_to_one")
                 .merge(coverage, on="player_id", how="left", validate="one_to_one"))
        frame["position"] = frame["match_position"].astype("string").fillna(frame["position"])
        frame["valuation_age_days"] = (cutoff - frame["current_date"]).dt.days
        frame = frame.loc[frame["valuation_age_days"].le(max_value_age)].copy()
        frame["age"] = (cutoff - frame["birth_date"]).dt.days / 365.2425
        if frame["age"].lt(0).any():
            raise ValueError("Hay jugadores con fecha de nacimiento posterior al corte")
        frame["log_value"] = np.log(frame["current_eur"])
        frame["previous_return"] = frame["current_eur"] / frame["prior_eur"] - 1
        # Una serie con cobertura confirmada puede conservar el mismo valor al horizonte.
        observed = frame["covered_through"].ge(horizon)
        fresh = (horizon - frame["future_date"]).dt.days.le(max_value_age)
        frame["future_eur"] = frame["future_eur"].where(observed & fresh)
        frame["return"] = frame["future_eur"] / frame["current_eur"] - 1
        ratio = frame["future_eur"] / frame["current_eur"]
        frame["target"] = ratio.ge(1 + threshold).astype("Int64").where(ratio.notna())
        frame["cutoff"] = cutoff
        if context is not None:
            frame = frame.merge(context, on=["player_id", "cutoff"], how="left", validate="one_to_one")
        else:
            frame = frame.assign(**dict.fromkeys(CONTEXT_COLUMNS, np.nan))
        frame["horizon"] = horizon
        frame["horizon_months"] = months
        frame["threshold"] = threshold
        snapshots.append(frame[[
            "player_id", "name", "team", "cutoff", "horizon", "current_date", "current_eur",
            "future_eur", "return", "target", "horizon_months", "threshold", *FEATURES,
        ]])
    dataset = pd.concat(snapshots, ignore_index=True)
    if dataset.empty:
        raise ValueError("Ningún jugador tiene partidos recientes y una valoración vigente en los cortes")
    return dataset.sort_values(["cutoff", "player_id"]).reset_index(drop=True)
