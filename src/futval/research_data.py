"""Enriquecimiento fechado y tratamiento de métricas por rol."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .model import read_dataset
from .season_panel import SEASON_NUMERIC, club_key

ROLES = ("G", "D", "M", "F", "Unknown")
NATIONAL_FEATURES = ("national_squad_matches_180d", "national_appearances_180d", "national_minutes_180d")
PILOT_FEATURES = ("plus_minus_per90_90d", "plus_minus_per90_180d", "plus_minus_minutes_180d",
                  "injury_reports_180d", "player_affiliated_titles_365d",
                  "club_league_titles_365d", "club_domestic_cups_365d", "club_international_titles_365d")
LEAGUES_WITH_SINGLE_TITLE_TABLE = {"GB1", "ES1", "IT1", "L1", "FR1", "PO1", "NL1", "CHL1", "BRA1"}
EUROPE = {"GB1", "ES1", "IT1", "L1", "FR1", "PO1", "NL1"}
KEEPER_FIELDS = {
    "cleanSheet": "clean_sheets", "goalsConceded": "goals_conceded",
    "savedShotsFromInsideTheBox": "saves_inside_box", "goalsPrevented": "goals_prevented",
    "highClaims": "high_claims", "runsOut": "runs_out", "penaltySave": "penalties_saved",
}
KEEPER_FEATURES = tuple(f"season_{stat}_per90" for stat in KEEPER_FIELDS.values())
ATTACK = {"goals", "assists", "shots", "shots_on_target", "key_passes", "big_chances_created", "xg", "xa",
          "dribbles_won", "progressive_carries"}
DEFENCE = {"tackles", "interceptions", "recoveries", "duels_won"}


def json_lines(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def role_frame(path):
    candidates = defaultdict(set)
    seen = set()
    for entry in json_lines(path):
        season = entry["season_id"]
        if season in seen:
            raise ValueError("Edición repetida en la captura de roles")
        seen.add(season)
        for role, ids in entry["roles"].items():
            if role not in ROLES[:4]:
                raise ValueError(f"Rol de SofaScore desconocido: {role}")
            for player_id in ids:
                candidates[season, player_id].add(role)
    return pd.DataFrame(
        [(season, player, next(iter(roles))) for (season, player), roles in candidates.items() if len(roles) == 1],
        columns=["season_id", "sofascore_id", "verified_role"],
    )


def keeper_frame(path):
    header, *editions = json_lines(path)
    fields = header["fields"]
    stats = pd.DataFrame(
        [(edition["season_id"], *row) for edition in editions for row in edition["rows"]],
        columns=["season_id", "sofascore_id", *fields],
    )
    minutes = pd.to_numeric(stats["minutesPlayed"], errors="coerce").where(lambda m: m.gt(0))
    for raw, derived in zip(KEEPER_FIELDS, KEEPER_FEATURES):
        stats[derived] = 90 * pd.to_numeric(stats[raw], errors="coerce") / minutes
    return stats[["season_id", "sofascore_id", *KEEPER_FEATURES]]


def national_evidence(panel, path, database):
    games = json_lines(path)
    if len({row["game_id"] for row in games}) != len(games):
        raise ValueError("Partidos duplicados en la captura internacional")
    links = panel[["sofascore_id", "player_id"]].drop_duplicates()
    ids = dict(zip(links["sofascore_id"], links["player_id"]))
    records = [
        (ids[sid], pd.Timestamp(match["date"]), f"sofa:{match['game_id']}", minutes)
        for match in games for sid, minutes, _ in match["players"] if sid in ids
    ]
    if database is not None:
        import duckdb
        cohort = pd.DataFrame({"id": sorted(set(panel["player_id"].astype(int)))})
        with duckdb.connect(str(database), read_only=True) as con:
            con.register("cohort", cohort)
            records += con.sql("""
                WITH games_in_scope AS (
                    SELECT CAST(g.game_id AS INTEGER) AS game_id
                    FROM games g JOIN competitions c USING (competition_id)
                    WHERE c.type = 'national_team_competition'
                ),
                evidence AS (
                    SELECT l.player_id, l.date, l.game_id, 0 AS minutes FROM game_lineups l
                    JOIN games_in_scope USING (game_id) JOIN cohort ON cohort.id = l.player_id
                    UNION ALL
                    SELECT a.player_id, a.date, a.game_id, coalesce(a.minutes_played, 0) FROM appearances a
                    JOIN games_in_scope USING (game_id) JOIN cohort ON cohort.id = a.player_id
                )
                SELECT CAST(player_id AS VARCHAR),date,'tm:' || game_id,max(minutes)
                FROM evidence GROUP BY player_id,date,game_id
            """).fetchall()
    frame = pd.DataFrame(records, columns=["player_id", "date", "game_id", "minutes"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.drop_duplicates(["player_id", "game_id"], keep="first")


def add_national(panel, evidence):
    parts = []
    for cutoff, rows in panel.groupby("cutoff", sort=True):
        window = evidence.loc[evidence.date.le(cutoff) & evidence.date.gt(cutoff - pd.Timedelta(days=180))]
        grouped = window.groupby("player_id")
        known_minutes = window.loc[window.minutes.notna()]
        played = known_minutes.loc[known_minutes.minutes.gt(0)].groupby("player_id").game_id.nunique()
        incomplete = set(window.loc[window.minutes.isna(), "player_id"])
        squads = rows.player_id.map(grouped.game_id.nunique()).fillna(0)
        appearances = rows.player_id.map(played).fillna(0).where(~rows.player_id.isin(incomplete))
        minutes = rows.player_id.map(known_minutes.groupby("player_id").minutes.sum()).fillna(0)
        minutes = minutes.where(~rows.player_id.isin(incomplete))
        metrics = pd.DataFrame(dict(zip(NATIONAL_FEATURES, (squads, appearances, minutes))), index=rows.index)
        parts.append(pd.concat([rows, metrics], axis=1))
    return pd.concat(parts, ignore_index=True)


def add_cup_context(panel, database, cups_path=None):
    if database is None:
        return panel
    import duckdb
    with duckdb.connect(str(database), read_only=True) as con:
        cups = con.sql("""
            WITH finals AS (
                SELECT g.date, g.competition_id, g.season, c.country_name, c.type, c.sub_type,
                       CASE WHEN home_club_goals > away_club_goals THEN home_club_name
                            WHEN away_club_goals > home_club_goals THEN away_club_name END AS winner
                FROM games g JOIN competitions c USING (competition_id)
                WHERE g.date >= DATE '2019-01-01'
                    AND lower(g.round) = 'final'
                    AND (c.type = 'domestic_cup' OR c.sub_type IN (
                        'uefa_champions_league', 'uefa_europa_league', 'uefa_conference_league'
                    ))
                QUALIFY count(*) OVER (PARTITION BY g.competition_id, g.season) = 1
            )
            SELECT date, country_name, type, winner FROM finals WHERE winner IS NOT NULL
        """).df()
    countries = {"GB1":"England","ES1":"Spain","IT1":"Italy","L1":"Germany","FR1":"France",
                 "PO1":"Portugal","NL1":"Netherlands","CHL1":"Chile","ARG1":"Argentina","BRA1":"Brazil",
                 "COL1":"Colombia","URU1":"Uruguay","ECU1":"Ecuador"}
    extra_cups = json_lines(cups_path) if cups_path is not None else []
    supplement = pd.DataFrame([
        {"date": cup["date"], "country_name": countries[cup["league"]], "type": cup["type"],
         "winner": cup["club"]}
        for cup in extra_cups
    ], columns=cups.columns)
    cups = pd.concat([cups, supplement], ignore_index=True)
    cups["date"] = pd.to_datetime(cups.date)
    cups["club"] = cups.winner.map(club_key)
    cups = cups.drop_duplicates(["date", "country_name", "type", "club"])
    scores = []
    for cutoff, rows in panel.groupby("cutoff"):
        window = cups.loc[cups.date.le(cutoff) & cups.date.gt(cutoff - pd.Timedelta(days=365))]
        domestic = window.loc[window.type.eq("domestic_cup")].groupby(["country_name", "club"]).size().to_dict()
        uefa = window.loc[~window.type.isin(("domestic_cup", "conmebol_cup"))].groupby("club").size()
        continental = window.loc[window.type.eq("conmebol_cup")].groupby(["country_name", "club"]).size()
        conmebol_covered = window.type.eq("conmebol_cup").any()
        verified_countries = set(window.loc[window.type.eq("domestic_cup"), "country_name"])
        observed = []
        for row in rows.itertuples():
            country = countries.get(row.league)
            key = club_key(row.team)
            observed.append((
                domestic.get((country, key), 0) if country in verified_countries else np.nan,
                uefa.get(key, 0) if row.league in EUROPE and not uefa.empty else np.nan,
                continental.get((country, key), 0) if row.league not in EUROPE and conmebol_covered else np.nan,
            ))
        scores.append(pd.DataFrame(observed, index=rows.index,
                                   columns=["season_club_domestic_cups_observed", "season_club_uefa_titles_observed",
                                            "season_club_conmebol_titles_observed"]))
    return panel.join(pd.concat(scores))


def enrich(path, roles_path, national_path, database, pilot_path=None, *, keepers_path=None, cups_path=None):
    panel = read_dataset(path).merge(role_frame(roles_path), on=["season_id", "sofascore_id"], how="left",
                                   validate="many_to_one")
    panel["position"] = panel.pop("verified_role").fillna("Unknown")
    if keepers_path is not None:
        panel = panel.merge(keeper_frame(keepers_path), on=["season_id", "sofascore_id"], how="left", validate="many_to_one")
    if pilot_path is not None:
        pilot = pd.read_csv(pilot_path, dtype={"player_id":str}, parse_dates=["cutoff"])
        details = pilot[["player_id", "cutoff", "position", *PILOT_FEATURES]].rename(columns={"position":"match_role"})
        panel = panel.drop(columns=list(PILOT_FEATURES), errors="ignore").merge(
            details, how="left", on=["player_id", "cutoff"], validate="one_to_one",
        )
        panel["position"] = panel["position"].where(panel.position.ne("Unknown"), panel.pop("match_role").fillna("Unknown"))
    panel = panel.drop(columns=list(NATIONAL_FEATURES), errors="ignore")
    panel = add_national(panel, national_evidence(panel, national_path, database))
    panel = add_cup_context(panel, database, cups_path).copy()
    panel["season_club_league_title_observed"] = panel["season_club_rank_pct"].eq(1).astype(float).where(
        panel.league.isin(LEAGUES_WITH_SINGLE_TITLE_TABLE) & panel.season_club_rank_pct.notna(),
    )
    return panel.copy()


def mask_by_role(frame):
    adjusted = frame.copy()
    known_outfield = adjusted.position.isin(("D", "M", "F"))
    known_goalkeepers = adjusted.position.eq("G")
    for column in adjusted:
        is_season_rate = column.startswith("season_") and column.endswith("_per90")
        if not is_season_rate:
            continue
        stat = column[len("season_"):-len("_per90")]
        if stat == "saves" or column in KEEPER_FEATURES:
            adjusted[column] = adjusted[column].where(known_goalkeepers)
        elif stat in ATTACK | DEFENCE:
            adjusted[column] = adjusted[column].where(known_outfield)
    return adjusted


def model_columns(frame):
    extra_titles = ("season_club_league_title_observed", "season_club_domestic_cups_observed",
                    "season_club_uefa_titles_observed", "season_club_conmebol_titles_observed")
    columns = ("age", "log_value", "previous_return", "valuation_age_days", *SEASON_NUMERIC,
               *NATIONAL_FEATURES, *PILOT_FEATURES, *extra_titles, *KEEPER_FEATURES)
    return [c for c in columns if c in frame and frame[c].count() >= 30 and frame[c].nunique() >= 2]
