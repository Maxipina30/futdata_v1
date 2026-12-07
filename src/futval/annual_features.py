"""Historias de lesiones y diferencial de goles en ventanas anteriores al corte."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .research_data import json_lines
from .season_panel import LEAGUE_ALIASES
from .sofascore import plus_minus_scores

WINDOWS = (365, 730)
INJURY_MEASURES = ("any", "episodes", "days", "games_completed")
INJURY_FEATURES = tuple(f"injury_{kind}_{n}d" for n in WINDOWS for kind in INJURY_MEASURES) + (
    "injury_active", "injury_days_since_start",
)
PLUS_MINUS_FEATURES = ("pm_per90_365d", "pm_form_residual_per90_365d", "pm_minutes_365d", "pm_matches_365d",
                       "pm_appearance_coverage_365d")
ROLE_BY_POSITION = {
    "Goalkeeper": "G", "Centre-Back": "D", "Right-Back": "D", "Left-Back": "D",
    "Defender": "D", "Sweeper": "D", "Central Midfield": "M", "Defensive Midfield": "M",
    "Attacking Midfield": "M", "Right Midfield": "M", "Left Midfield": "M", "Midfield": "M",
    "midfield": "M", "Centre-Forward": "F", "Left Winger": "F", "Right Winger": "F",
    "Second Striker": "F", "Attack": "F",
}
NON_INJURY = (
    r"fitness|rest|ill(?:ness)?|flu|influenza|cold|fever|infection|quarantine|corona virus|covid"
    r"|stomach flu|suspension|international duty|personal reasons|dental problems|absent"
)


def read_injuries(path):
    frame = pd.read_csv(path, dtype={"player_id": str})
    frame = frame.rename(columns={"from_date": "start", "end_date": "end"})
    for field in ("start", "end"):
        frame[field] = pd.to_datetime(frame[field], errors="coerce").dt.normalize()
    frame["games_missed"] = pd.to_numeric(frame["games_missed"], errors="coerce").where(lambda x: x.ge(0))
    frame = frame.loc[frame.start.notna() & (frame.end.isna() | frame.end.ge(frame.start))]
    frame["medical"] = frame.injury_reason.notna() & ~frame.injury_reason.str.strip().str.fullmatch(
        NON_INJURY, case=False, na=False,
    )
    return frame.drop_duplicates(["player_id", "start", "end", "injury_reason"])


def episode_window(events, cutoff, days):
    """Fecha inicial incluida y fecha de corte excluida; los días solapados cuentan una vez."""
    left = cutoff - pd.Timedelta(days=days)
    window = [row for row in events if row.start < cutoff and (pd.isna(row.end) or row.end >= left)]
    days_out = set()
    ambiguous_duration = False
    for row in window:
        if pd.isna(row.end):
            # Un episodio sin cierre publicado solo confirma su fecha de inicio.
            ambiguous_duration = True
            continue
        end = min(row.end, cutoff - pd.Timedelta(days=1))
        days_out.update(pd.date_range(max(left, row.start), end))
    completed = [row for row in window if pd.notna(row.end) and row.end < cutoff and row.start >= left]
    completed.sort(key=lambda e: e.start)
    overlaps = any(a.end >= b.start for a, b in zip(completed, completed[1:]))
    games = sum(e.games_missed for e in completed)
    if overlaps or len(completed) != len(window):
        games = np.nan
    starts = {row.start for row in window if row.start >= left}
    return float(bool(window)), len(starts), np.nan if ambiguous_duration else len(days_out), games


def add_injury_history(panel, injuries):
    roster = set(panel.player_id)
    injuries = injuries.loc[injuries.player_id.isin(roster)].sort_values("start")
    evidence = {pid: tuple(rows.itertuples(index=False)) for pid, rows in injuries.groupby("player_id")}
    records = []
    for row in panel[["player_id", "cutoff"]].itertuples(index=False):
        known = [x for x in evidence.get(row.player_id, ()) if x.start < row.cutoff]
        if not known:
            records.append([np.nan] * len(INJURY_FEATURES))
            continue
        events = [x for x in known if x.medical]
        values = [v for days in WINDOWS for v in episode_window(events, row.cutoff, days)]
        active = any(pd.notna(x.end) and x.end >= row.cutoff for x in events)
        unknown = any(pd.isna(x.end) for x in events)
        days_since = (row.cutoff - events[-1].start).days if events else np.nan
        records.append([*values, 1. if active else (np.nan if unknown else 0.), days_since])
    return panel.join(pd.DataFrame(records, index=panel.index, columns=INJURY_FEATURES))


def match_plus_minus(rows, goals, scoreboard):
    by_team = {club: [] for club in scoreboard}
    for minute, club in goals:
        if club not in by_team or not np.isfinite(minute):
            return []
        by_team[club].append(minute)
    if any(len(by_team[club]) != count for club, count in scoreboard.items()):
        return []
    results = []
    final_minute = max([90, *(minute for minute, _ in goals)]) + 1
    for row in rows:
        if row.club not in by_team or (row.started and pd.notna(row.entered)):
            continue
        start = 0 if row.started else row.entered
        off_events = [t for t in (row.subbed_out, row.red_minute) if pd.notna(t)]
        actual_end = min(off_events) if off_events else final_minute
        if pd.isna(start) or actual_end <= start:
            continue
        # El snapshot da minutos enteros. Cuando dos eventos comparten minuto, el orden es incierto.
        if any(minute == start or (off_events and minute == actual_end) for minute, _ in goals):
            continue
        nominal = min(90, actual_end) - min(90, start)
        if abs(nominal - row.minutes) > 4:
            continue
        score = sum((1 if club == row.club else -1) for minute, club in goals if start < minute < actual_end)
        results.append((row.player_id, row.minutes, score, row.club))
    return results


def load_match_evidence(con, panel):
    start = panel.cutoff.min() - pd.Timedelta(days=730)
    end = panel.cutoff.max()
    con.register("annual_players", pd.DataFrame({"id": sorted(panel.player_id.astype(int).unique())}))
    con.register("annual_leagues", pd.DataFrame({"id": list(LEAGUE_ALIASES)}))
    con.execute("""
        CREATE TEMP TABLE annual_games AS
        SELECT cast(g.game_id AS INTEGER) AS game_id, g.date, g.competition_id, g.home_club_id, g.away_club_id,
               g.home_club_goals, g.away_club_goals
        FROM games g WHERE g.competition_id IN (SELECT id FROM annual_leagues)
          AND g.date >= cast(? AS DATE) AND g.date < cast(? AS DATE)
          AND g.home_club_goals >= 0 AND g.away_club_goals >= 0
    """, [str(start.date()), str(end.date())])
    appearances = con.sql("""
        WITH status AS (
            SELECT e.game_id::INTEGER AS game_id, e.player_id, e.club_id,
                   min(e.minute) FILTER (WHERE e.type = 'Substitutions') AS subbed_out,
                   min(e.minute) FILTER (WHERE e.type = 'Cards' AND (
                       lower(e.description) LIKE 'red card%' OR lower(e.description) LIKE 'second yellow%'
                       OR lower(e.description) LIKE '2. yellow card%')) AS red_minute
            FROM game_events e JOIN annual_games g ON e.game_id = g.game_id::VARCHAR
            WHERE e.type IN ('Cards', 'Substitutions')
            GROUP BY 1,2,3
        ), incoming AS (
            SELECT e.game_id::INTEGER AS game_id, e.player_in_id AS player_id, e.club_id, min(e.minute) AS entered
            FROM game_events e JOIN annual_games g ON e.game_id = g.game_id::VARCHAR
            WHERE e.type = 'Substitutions' GROUP BY 1,2,3
        ), lineup AS (
            SELECT l.game_id, l.player_id, l.club_id, bool_or(l.type = 'starting_lineup') AS started,
                   min(l.position) FILTER (WHERE l.type = 'starting_lineup') AS position
            FROM game_lineups l JOIN annual_games g USING (game_id) GROUP BY 1,2,3
        )
        SELECT a.game_id, cast(a.player_id AS VARCHAR) AS player_id, a.date, g.competition_id AS league,
               a.player_club_id AS club, a.minutes_played AS minutes, coalesce(l.started, false) AS started,
               l.position, i.entered, s.subbed_out, s.red_minute
        FROM appearances a JOIN annual_players p ON p.id=a.player_id JOIN annual_games g USING (game_id)
        LEFT JOIN lineup l ON l.game_id=a.game_id AND l.player_id=a.player_id AND l.club_id=a.player_club_id
        LEFT JOIN incoming i ON i.game_id=a.game_id AND i.player_id=a.player_id AND i.club_id=a.player_club_id
        LEFT JOIN status s ON s.game_id=a.game_id AND s.player_id=a.player_id AND s.club_id=a.player_club_id
        WHERE a.minutes_played > 0
    """).df()
    goals = con.sql("""
        SELECT g.game_id, e.minute, e.club_id
        FROM game_events e JOIN annual_games g ON e.game_id=g.game_id::VARCHAR WHERE e.type='Goals'
    """).df()
    games = con.sql("SELECT * FROM annual_games ORDER BY date, game_id").df()
    by_game = {gid: [(row.minute, row.club_id) for row in x.itertuples(index=False)]
               for gid, x in goals.groupby("game_id")}
    lineups = {gid: tuple(x.itertuples(index=False)) for gid, x in appearances.groupby("game_id")}
    form_by_club = defaultdict(list)
    results = []
    for date, batch in games.groupby("date", sort=True):
        day = []
        for game in batch.itertuples(index=False):
            home, away = game.home_club_id, game.away_club_id
            home_form, away_form = form_by_club[home], form_by_club[away]
            expect = (np.mean(home_form[-10:]) - np.mean(away_form[-10:])) / 2 if min(len(home_form),len(away_form)) >= 5 else np.nan
            gd = game.home_club_goals - game.away_club_goals
            day.append((home, away, gd))
            scoreboard = {home: game.home_club_goals, away: game.away_club_goals}
            for pid, minutes, pm, club in match_plus_minus(lineups.get(game.game_id, ()), by_game.get(game.game_id, ()), scoreboard):
                adjusted = pm - (expect if club == home else -expect) * minutes / 90
                results.append((pid, date, game.competition_id, minutes, pm, adjusted, "transfermarkt", game.game_id))
        for home, away, gd in day:
            form_by_club[home].append(gd)
            form_by_club[away].append(-gd)
    events = pd.DataFrame(results, columns=["player_id", "date", "league", "minutes", "plus_minus", "adjusted", "source", "match_id"])
    return appearances, events


def sofa_capture_matches(panel, path):
    mapping = panel[["sofascore_id", "player_id"]].drop_duplicates()
    if mapping.sofascore_id.duplicated().any():
        raise ValueError("ID SofaScore ambiguo en el panel anual")
    ids = mapping.set_index("sofascore_id").player_id.to_dict()
    matches = json_lines(path)
    if len({m["id"] for m in matches}) != len(matches):
        raise ValueError("Partidos SofaScore duplicados")
    evidence = []
    for match in matches:
        players = [match["playersHome"], match["playersAway"]]
        if any(sum(not item[4] for item in side) != 11 for side in players):
            continue
        score = plus_minus_scores(match)
        date = pd.Timestamp(match["ts"],unit="s",tz="UTC").tz_convert("America/Santiago").tz_localize(None).normalize()
        for pid, _, _, role, _, minutes in players[0]+players[1]:
            if pid in ids and minutes and minutes > 0:
                evidence.append((ids[pid], date, match["league"], minutes, score.get(pid), role, match["id"]))
    return pd.DataFrame(evidence,columns=["player_id","date","league","minutes","plus_minus","match_position","match_id"])


def add_match_history(panel, database, sofa_path=None, capture_path=None):
    import duckdb
    with duckdb.connect(str(database), read_only=True) as con:
        appearances, pm = load_match_evidence(con, panel)
    appearances["date"] = pd.to_datetime(appearances.date)
    pm["date"] = pd.to_datetime(pm.date)
    minutes = appearances[["player_id", "date", "minutes"]]
    sofa_tables = []
    if sofa_path is not None:
        sofa_tables.append(pd.read_csv(sofa_path, dtype={"player_id":str}, parse_dates=["date"]))
    if capture_path is not None:
        sofa_tables.append(sofa_capture_matches(panel, capture_path))
    if sofa_tables:
        sofa = pd.concat(sofa_tables, ignore_index=True)
        s_columns = ["player_id", "date", "league", "minutes", "plus_minus", "match_id"]
        observed = sofa.loc[sofa.plus_minus.notna() & sofa.minutes.gt(0), s_columns].copy()
        learned_form = pm.assign(prior_net=lambda d: d.plus_minus - d.adjusted)[
            ["player_id", "date", "league", "prior_net"]].drop_duplicates(["player_id", "date", "league"])
        observed = observed.merge(learned_form, on=["player_id", "date", "league"], how="left")
        observed["adjusted"] = observed.plus_minus - observed.pop("prior_net")
        pm = pd.concat([observed.assign(source="sofascore"), pm], ignore_index=True).drop_duplicates(
            ["player_id", "date"], keep="first")
        minutes = pd.concat([sofa[["player_id", "date", "minutes"]], minutes], ignore_index=True).drop_duplicates(
            ["player_id", "date"], keep="first")
    references = pd.concat([
        appearances[["player_id", "date", "position"]].assign(role=lambda d: d.position.map(ROLE_BY_POSITION)),
        sofa[["player_id", "date", "match_position"]].rename(columns={"match_position":"role"})
        if sofa_tables else pd.DataFrame(columns=["player_id","date","role"]),
    ], ignore_index=True).dropna(subset=["role"])
    parts = []
    for cutoff, rows in panel.groupby("cutoff"):
        left = cutoff - pd.Timedelta(days=365)
        recent = pm.loc[pm.date.ge(left) & pm.date.lt(cutoff)]
        exposure = minutes.loc[minutes.date.ge(left) & minutes.date.lt(cutoff)].groupby("player_id").minutes.sum()
        matched = recent.groupby("player_id").agg(
            minutes=("minutes","sum"), played=("date","nunique"), plus_minus=("plus_minus","sum"),
        )
        adjusted = recent.dropna(subset=["adjusted"]).groupby("player_id").agg(
            minutes=("minutes","sum"), residual=("adjusted","sum"),
        )
        good = matched.minutes.ge(180)
        archive_minutes = appearances.loc[appearances.date.ge(left) & appearances.date.lt(cutoff)].groupby("player_id").minutes.sum()
        metrics = pd.DataFrame({
            "pm_per90_365d": (90 * matched.plus_minus / matched.minutes).where(good),
            "pm_form_residual_per90_365d": (90 * adjusted.residual / adjusted.minutes).where(adjusted.minutes.ge(180)),
            "pm_minutes_365d": matched.minutes, "pm_matches_365d": matched.played,
            "pm_appearance_coverage_365d": (matched.minutes / exposure).clip(upper=1)
            .where(archive_minutes.reindex(matched.index).ge(180)),
        })
        roles = references.loc[references.date.ge(left) & references.date.lt(cutoff)].groupby(["player_id","role"]).size()
        if len(roles):
            winners = roles.loc[roles.eq(roles.groupby(level=0).transform("max")) & roles.ge(2)]
            winners = winners.reset_index().drop_duplicates("player_id", keep=False).set_index("player_id").role
            rows = rows.assign(position=rows.position.where(rows.position.ne("Unknown"),
                                               rows.player_id.map(winners).fillna("Unknown")))
        parts.append(rows.join(metrics, on="player_id"))
    return pd.concat(parts, ignore_index=True), pm
