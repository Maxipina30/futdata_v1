"""Build comparable football performance features from dated SofaScore appearances."""
from collections import defaultdict
from datetime import date, timedelta
import json

import numpy as np
import pandas as pd

from .sofascore import normalized

COUNTS = {
    "goals": "goals", "goalAssist": "assists", "totalShots": "shots",
    "onTargetScoringAttempt": "shots_on_target", "expectedGoals": "xg", "expectedAssists": "xa",
    "keyPass": "key_passes", "bigChanceCreated": "big_chances_created", "totalTackle": "tackles",
    "interceptionWon": "interceptions", "ballRecovery": "recoveries",
    "wonContest": "dribbles", "saves": "saves", "goalsPrevented": "goals_prevented",
}
KEEPER = {"saves", "goals_prevented"}
FORM_FEATURES = (
    "matches_12m", "minutes_12m", "rating_12m", "pass_accuracy_12m", "duel_win_share_12m",
    *(f"{name}_per90_12m" for name in COUNTS.values()),
)


def identities(database, sources, current):
    import duckdb

    with duckdb.connect(str(database), read_only=True) as connection:
        people = connection.sql("""
            SELECT player_id, name, coalesce(first_name, '') AS first_name,
                   coalesce(last_name, '') AS last_name, player_code,
                   date_of_birth::VARCHAR AS birth
            FROM players WHERE date_of_birth IS NOT NULL
        """).df()
    index = defaultdict(lambda: defaultdict(set))
    for row in people.itertuples(index=False):
        variants = [row.name, " ".join([row.first_name or "", row.last_name or ""]), row.player_code]
        index[row.birth][int(row.player_id)].update(normalized(name) for name in variants if isinstance(name, str))
    for row in current.itertuples(index=False):
        index[row.birth][int(row.player_id)].add(normalized(row.name))
    for line in (sources / "transfermarkt-chile-squads.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["birth_date"]:
            index[row["birth_date"]][row["player_id"]].update([normalized(row["name"]), normalized(row["slug"])])
    return index


def match_identity(index, name, short_name, birthday):
    try:
        birth = (date(1970, 1, 1) + timedelta(seconds=birthday)).isoformat()
    except (OverflowError, TypeError, ValueError):
        return None
    candidates = index.get(birth, {})
    primary = normalized(name)
    exact = {pid for pid, names in candidates.items() if primary in names}
    if exact:
        return next(iter(exact)) if len(exact) == 1 else None
    if short_name:
        short = normalized(short_name)
        exact = {pid for pid, names in candidates.items() if short in names}
        if len(exact) == 1 and len(short.split()) > 1:
            return next(iter(exact))
    primary_tokens = set(primary.split())
    similar = {
        pid for pid, names in candidates.items()
        if any(len(primary_tokens & set(alias.split())) >= 2 and
               (primary_tokens <= set(alias.split()) or set(alias.split()) <= primary_tokens) for alias in names)
    }
    return next(iter(similar)) if len(similar) == 1 else None


def load_form(database, sources, current, paths):
    manifests = [json.loads(path.with_suffix(".fixtures.json").read_text(encoding="utf-8")) for path in paths]
    manifest = dict(manifests[0])
    if any(entry["fields"] != manifest["fields"] for entry in manifests[1:]):
        raise ValueError("Las capturas tienen columnas incompatibles")
    match_map = {row["match_id"]: row for entry in manifests for row in entry["matches"]}
    repairs = {(row["league"], row["edition"]) for entry in manifests[1:] if not entry["errors"]
               for row in entry["matches"]}
    manifest["errors"] = [
        error for error in manifest["errors"]
        if (error["edition"][0], error["edition"][2]) not in repairs
    ] + [error for entry in manifests[1:] for error in entry["errors"]]
    fixtures = pd.DataFrame(match_map.values()).set_index("match_id", verify_integrity=True)
    index = identities(database, sources, current)
    rows, completed, links = [], set(), {}
    lookup = fixtures.date.to_dict()
    for source_path in paths:
        with source_path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                event_id, players = json.loads(line)
                if event_id not in lookup or event_id in completed:
                    continue
                completed.add(event_id)
                date = lookup[event_id]
                for sid, name, short_name, birth, position, _, *stats in players:
                    identity = sid, name, short_name, birth
                    if identity not in links:
                        links[identity] = match_identity(index, name, short_name, birth) if birth else None
                    if links[identity] is not None:
                        rows.append((event_id, date, links[identity], sid, position, *stats))
    appearances = pd.DataFrame(rows, columns=[
        "match_id", "date", "player_id", "sofascore_id", "position", *manifest["fields"],
    ])
    if appearances.empty:
        raise ValueError("La captura no contiene partidos enlazados a jugadores de Transfermarkt")
    associates = appearances[["sofascore_id", "player_id"]].drop_duplicates()
    ambiguous = associates.loc[associates.sofascore_id.duplicated(keep=False), "sofascore_id"]
    appearances = appearances.loc[~appearances.sofascore_id.isin(ambiguous)]
    appearances = appearances.drop_duplicates(["match_id", "player_id"], keep=False)
    appearances["date"] = pd.to_datetime(appearances.date)
    fixtures["date"] = pd.to_datetime(fixtures.date)
    fixtures["available"] = fixtures.index.isin(completed)
    return appearances, fixtures, manifest


def capture_coverage(fixtures, manifest, cutoff):
    beginning = cutoff - pd.DateOffset(months=12)
    if pd.Timestamp(manifest["start"]) > beginning or pd.Timestamp(manifest["end_exclusive"]) < cutoff:
        raise ValueError(f"La captura no abarca toda la ventana de {beginning.date()} a {cutoff.date()}")
    window = fixtures.loc[fixtures.date.ge(beginning) & fixtures.date.lt(cutoff)]
    stats = window.groupby("league").available.agg(["size", "sum"]).reindex(manifest["leagues"], fill_value=0)
    return {
        league: {"fixtures": int(row["size"]), "lineups": int(row["sum"])}
        for league, row in stats.iterrows()
    }


def summarize_form(appearances, cutoff):
    beginning = cutoff - pd.DateOffset(months=12)
    window = appearances.loc[appearances.date.ge(beginning) & appearances.date.lt(cutoff)].copy()
    measures = [*COUNTS, "minutesPlayed", "rating", "accuratePass", "totalPass", "duelWon", "duelLost"]
    window[measures] = window[measures].astype(float)
    window["goals"] = window.goals.fillna(0)
    window["goalAssist"] = window.goalAssist.fillna(0)
    group = window.groupby("player_id")
    out = pd.DataFrame({"matches_12m": group.size(), "minutes_12m": group.minutesPlayed.sum()})
    for stat, name in COUNTS.items():
        covered_minutes = window.minutesPlayed.where(window[stat].notna()).groupby(window.player_id).sum()
        sufficient = covered_minutes.ge(out.minutes_12m * .50)
        out[f"{name}_per90_12m"] = (group[stat].sum(min_count=1) * 90 / covered_minutes.replace(0, np.nan)).where(sufficient)
    out["rating_12m"] = group.rating.mean()
    out["pass_accuracy_12m"] = group.accuratePass.sum(min_count=1) / group.totalPass.sum(min_count=1).replace(0, np.nan)
    duels_won = group.duelWon.sum(min_count=1)
    out["duel_win_share_12m"] = duels_won / (duels_won + group.duelLost.sum(min_count=1)).replace(0, np.nan)
    minutes_by_role = window.loc[window.position.isin(["G", "D", "M", "F"])].groupby(
        ["player_id", "position"], as_index=False,
    ).minutesPlayed.sum()
    primary = minutes_by_role.loc[minutes_by_role.minutesPlayed.eq(
        minutes_by_role.groupby("player_id").minutesPlayed.transform("max")
    )].drop_duplicates("player_id", keep=False).set_index("player_id").position
    return out.join(primary.rename("form_position"))


def add_form(players, appearances, cutoff, coverage):
    frame = players.copy()
    form = summarize_form(appearances, cutoff)
    linked = frame.player_id.astype(int).map(form.matches_12m).notna()
    usable_leagues = {league for league, info in coverage.items()
                      if info["fixtures"] and info["lineups"] / info["fixtures"] >= .85}
    observed = linked & frame.league.isin(usable_leagues)
    for feature in FORM_FEATURES:
        frame[feature] = frame.player_id.astype(int).map(form[feature]).where(observed)
    position = frame.position.where(frame.position.ne("Unknown"), frame.player_id.astype(int).map(form.form_position))
    keeper = position.eq("G")
    outside = position.isin(["D", "M", "F"])
    for stat in COUNTS.values():
        column = f"{stat}_per90_12m"
        frame[column] = frame[column].where(keeper if stat in KEEPER else outside)
    return frame
