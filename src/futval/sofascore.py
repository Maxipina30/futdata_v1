"""Integra el historial de SofaScore con valoraciones y contexto de Transfermarkt."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import unicodedata

import pandas as pd

SOFA_STATS = {
    "minutesPlayed": "minutes", "goals": "goals", "goalAssist": "assists",
    "totalShots": "shots", "onTargetScoringAttempt": "shots_on_target", "keyPass": "key_passes",
    "bigChanceCreated": "big_chances_created", "expectedGoals": "xg", "expectedAssists": "xa",
    "accuratePass": "accurate_passes", "totalPass": "attempted_passes",
    "totalTackle": "tackles", "interceptionWon": "interceptions", "ballRecovery": "recoveries",
    "duelWon": "duels_won", "duelLost": "duels_lost", "aerialWon": "aerial_won", "aerialLost": "aerial_lost",
    "wonContest": "dribbles_won", "totalContest": "dribbles_attempted", "saves": "saves",
    "rating": "rating", "progressiveBallCarriesCount": "progressive_carries",
}
DEEP_COUNTS = (
    "shots_on_target", "big_chances_created", "xg", "xa", "tackles", "recoveries", "duels_won",
    "progressive_carries", "saves", "plus_minus",
)
DEEP_RATIOS = {
    "pass_accuracy": ("accurate_passes", "attempted_passes"),
    "dribble_success": ("dribbles_won", "dribbles_attempted"),
    "duel_success": ("duels_won", "duels_total"),
    "aerial_success": ("aerial_won", "aerial_total"),
}
DEEP_INPUTS = tuple(dict.fromkeys((*SOFA_STATS.values(), "plus_minus", "duels_total", "aerial_total", "started")))
CONTEXT_COLUMNS = (
    "club_points_per_game", "club_gd_per_game", "club_rank_by_points", "club_league_teams",
    "club_is_points_leader", "club_value_relative_to_league", "club_valued_players",
    "club_days_since_change", "club_changes_180d", "injury_reports_180d",
    "club_league_titles_365d", "club_domestic_cups_365d", "club_international_titles_365d",
    "player_affiliated_titles_365d", "national_squad_matches_180d", "national_appearances_180d",
    "national_minutes_180d",
)
# Crosswalk of clubs used for context/trophies, verified against both provider names.
CLUB_IDS = {42:11, 60:989, 3006:294, 3036:2425, 17:281, 44:31, 3001:336, 2999:1075, 3002:720}


def timestamp_date(value):
    return datetime.fromtimestamp(value, timezone.utc).date().isoformat()


def normalized(name):
    normalized_name = unicodedata.normalize("NFKD", name.casefold())
    return " ".join("".join(c if c.isalnum() else " " for c in normalized_name
                           if not unicodedata.combining(c)).split())


def canonical_ids(players, raw_matches):
    index = defaultdict(dict)
    for row in players.itertuples(index=False):
        dob = row.birth_date.strftime("%Y-%m-%d")
        index[dob][row.player_id] = {
            normalized(str(name)) for name in (row.name, f"{row.first_name or ''} {row.last_name or ''}")
            if name and normalized(str(name))
        }
    mentions = defaultdict(set)
    for match in raw_matches:
        for key in ("playersHome", "playersAway", "absentHome", "absentAway"):
            for sid, name, dob, *_ in match[key]:
                if sid and name and dob:
                    mentions[sid].add((normalized(name), timestamp_date(dob)))

    assignments = {}
    for sid, identities in mentions.items():
        candidate_ids = set()
        for name, dob in identities:
            candidates = index[dob]
            exact = {pid for pid, aliases in candidates.items() if name in aliases}
            tokens = set(name.split())
            similar = {pid for pid, aliases in candidates.items()
                       if len(tokens) >= 2 and any(tokens <= set(alias.split()) for alias in aliases)}
            candidate_ids.update(exact or similar)
        if len(candidate_ids) == 1:
            assignments[sid] = candidate_ids.pop()
    counts = Counter(assignments.values())
    return {sid: pid for sid, pid in assignments.items() if counts[pid] == 1}


def plus_minus_scores(match):
    """Recorre goles y cambios en su orden, incluido el tiempo añadido."""
    active = [{p[0] for p in match[key] if not p[4]} for key in ("playersHome", "playersAway")]
    scores = {p[0]: 0 for key in ("playersHome", "playersAway") for p in match[key]}
    goals = [0, 0]
    # La API lista las incidencias en orden cronológico inverso.
    for kind, detail, minute, added, home, pid, player_in, player_out, gh, ga, sec, rescinded, text in reversed(match["events"]):
        if rescinded or home is None:
            continue
        side = 0 if home else 1
        if kind == "goal":
            if gh is None or ga is None or gh + ga != sum(goals) + 1 or (gh, ga)[side] != goals[side] + 1:
                return {}
            goals = [gh, ga]
            for scorer_side, on_field in enumerate(active):
                for player in on_field:
                    scores[player] += 1 if scorer_side == side else -1
        elif kind == "substitution":
            if not player_in or player_out not in active[side]:
                return {}
            active[side].remove(player_out)
            active[side].add(player_in)
        elif kind == "card" and detail in {"red", "yellowRed", "secondYellow"}:
            active[side].discard(pid)
    return scores if goals == [match["home"][2], match["away"][2]] else {}


def extract_matches(manifest, raw, id_map):
    rows, injuries = [], []
    selection = set(manifest["selected_clubs"])
    for match in raw:
        pm = plus_minus_scores(match)
        date = timestamp_date(match["ts"])
        for side, player_key, absence_key in (("home", "playersHome", "absentHome"), ("away", "playersAway", "absentAway")):
            club, name, _ = match[side]
            if club not in selection:
                continue
            for sof_id, _, _, pos, substitute, *values in match[player_key]:
                pid = id_map.get(sof_id)
                stats = dict(zip(manifest["stats"], values))
                if pid is None or not stats.get("minutesPlayed"):
                    continue
                translated = {target: stats.get(key) for key, target in SOFA_STATS.items()}
                for key in ("goals", "assists"):
                    if translated[key] is None:
                        translated[key] = 0
                for total, won, lost in (("duels_total", "duelWon", "duelLost"), ("aerial_total", "aerialWon", "aerialLost")):
                    translated[total] = stats[won] + stats[lost] if stats.get(won) is not None and stats.get(lost) is not None else None
                rows.append({
                    "player_id": pid, "match_id": match["id"], "date": date, "league": match["league"],
                    "team": name, "match_position": pos, "club_id": CLUB_IDS[club],
                    "started": int(not substitute), "plus_minus": pm.get(sof_id), **translated,
                })
            for sof_id, _, _, kind, reason, _ in match[absence_key]:
                if sof_id in id_map and kind == "missing" and reason == 1:
                    injuries.append((id_map[sof_id], date, match["id"]))
    return pd.DataFrame(rows), pd.DataFrame(injuries, columns=["player_id", "date", "match_id"])


def league_context(fixture_rows, cutoff):
    table = {}
    for match in fixture_rows:
        if match["date"] > cutoff:
            continue
        for side, other in (("home", "away"), ("away", "home")):
            club, _, gf = match[side]
            ga = match[other][2]
            record = table.setdefault((match["league"], match["season"], club), [0, 0, 0])
            record[0] += 1
            record[1] += 3 if gf > ga else int(gf == ga)
            record[2] += gf - ga
    final = {}
    for league in sorted({key[0] for key in table}):
        season = max(key[1] for key in table if key[0] == league)
        clubs = {club: v for (l, s, club), v in table.items() if (l, s) == (league, season)}
        for club, (played, pts, gd) in clubs.items():
            final[(league, club)] = {
                "club_points_per_game": pts / played,
                "club_gd_per_game": gd / played,
                "club_rank_by_points": 1 + sum(other[1] > pts for other in clubs.values()),
                "club_league_teams": len(clubs),
                "club_is_points_leader": int(pts == max(other[1] for other in clubs.values())),
                "season": season,
            }
    return final


def club_values(con, cutoff):
    """Valora el grupo que jugó recientemente, con precios publicados al corte."""
    prices = con.execute("""
        WITH latest_appearance AS (
            SELECT player_id, player_club_id AS club, competition_id AS league, date
            FROM appearances
            WHERE competition_id IN ('GB1', 'PO1') AND minutes_played > 0
              AND date > CAST(? AS DATE) - INTERVAL 180 DAY AND date <= CAST(? AS DATE)
            QUALIFY row_number() OVER (PARTITION BY player_id ORDER BY date DESC, game_id DESC) = 1
        ), latest_move AS (
            SELECT player_id, transfer_date, to_club_id
            FROM transfers WHERE transfer_date <= CAST(? AS DATE)
                AND from_club_id IS DISTINCT FROM to_club_id AND to_club_id IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY player_id ORDER BY transfer_date DESC) = 1
        ), latest_price AS (
            SELECT player_id, market_value_in_eur AS value
            FROM player_valuations
            WHERE date > CAST(? AS DATE) - INTERVAL 270 DAY AND date <= CAST(? AS DATE)
              AND market_value_in_eur > 0
            QUALIFY row_number() OVER (PARTITION BY player_id ORDER BY date DESC) = 1
        )
        SELECT a.league, a.club, SUM(v.value) AS total, COUNT(*) AS valued
        FROM latest_appearance a JOIN latest_price v USING (player_id)
        LEFT JOIN latest_move m USING (player_id)
        WHERE m.transfer_date IS NULL OR m.transfer_date <= a.date OR m.to_club_id = a.club
        GROUP BY ALL
    """, [cutoff] * 5).df()
    prices["relative"] = prices["total"] / prices.groupby("league")["total"].transform("median")
    return {r.club: (r.relative, r.valued) for r in prices.itertuples(index=False)}


def trophy_events(con, manifest, fixtures):
    titles = []
    for winner in manifest["league_winners"]:
        relevant = [f for f in fixtures if f["league"] == winner["league"] and f["season"] == winner["season"]]
        titles.append((max(f["date"] for f in relevant), CLUB_IDS[winner["id"]], "league"))
    for winner in manifest.get("cup_winners", []):
        titles.append((pd.Timestamp(winner["date"]), CLUB_IDS[winner["id"]], "domestic"))
    # For this snapshot count only decisive, single-match finals with an explicit final round.
    finals = con.sql("""
        SELECT CAST(g.date AS TIMESTAMP) AS date,
               CASE WHEN home_club_goals > away_club_goals THEN home_club_id ELSE away_club_id END AS club,
               CASE WHEN c.type = 'domestic_cup' OR c.sub_type = 'domestic_super_cup'
                    THEN 'domestic' ELSE 'international' END AS kind
        FROM games g JOIN competitions c USING (competition_id)
        WHERE lower(g.round) = 'final' AND g.date >= DATE '2023-01-01'
          AND home_club_goals <> away_club_goals
          AND (c.type = 'domestic_cup' OR c.sub_type IN (
              'domestic_super_cup','uefa_champions_league','uefa_europa_league','uefa_conference_league','uefa_super_cup'
          ))
        QUALIFY count(*) OVER (PARTITION BY g.competition_id, g.season) = 1
    """).fetchall()
    titles.extend((pd.Timestamp(date), club, kind) for date, club, kind in finals)
    return titles


def context_rows(con, manifest, matches, injuries, cuts, sofa_national):
    fixtures = [{**f, "date": pd.Timestamp(timestamp_date(f["ts"]))} for f in manifest["fixtures"]]
    titles = trophy_events(con, manifest, fixtures)
    moves = con.sql("""
        SELECT player_id, CAST(transfer_date AS TIMESTAMP) AS date, to_club_id AS club
        FROM transfers JOIN cohort USING (player_id)
        WHERE transfer_date IS NOT NULL AND to_club_id IS NOT NULL AND from_club_id IS DISTINCT FROM to_club_id
        QUALIFY count(*) OVER (PARTITION BY player_id, transfer_date) = 1
        ORDER BY date
    """).df()
    moves = {p: frame for p, frame in moves.groupby("player_id")}
    # Squad reports cover named lineups and benches for tournaments present in the snapshot.
    national_rows = con.sql("""
        WITH national_games AS (
            SELECT CAST(g.game_id AS INTEGER) AS game_id
            FROM games g JOIN competitions c USING (competition_id)
            WHERE c.type = 'national_team_competition'
        ),
        evidence AS (
            SELECT l.player_id, l.date, l.game_id, 0 AS minutes FROM game_lineups l
            JOIN cohort USING (player_id) JOIN national_games USING (game_id)
            UNION ALL
            SELECT a.player_id, a.date, a.game_id, coalesce(a.minutes_played, 0) FROM appearances a
            JOIN cohort USING (player_id) JOIN national_games USING (game_id)
        )
        SELECT player_id, date, game_id, max(minutes) AS minutes FROM evidence GROUP BY ALL
    """).df()
    match_dates = matches.assign(date=pd.to_datetime(matches["date"])).sort_values(["date", "match_id"])
    injury_dates = injuries.assign(date=pd.to_datetime(injuries["date"]))
    if sofa_national:
        national_rows = pd.concat([national_rows, pd.DataFrame(sofa_national)], ignore_index=True)
    national_rows["date"] = pd.to_datetime(national_rows["date"])
    rows = []
    sof_club_ids = {mapped: sofa for sofa, mapped in CLUB_IDS.items()}
    for cutoff in cuts:
        previous = cutoff - pd.Timedelta(days=180)
        year_ago = cutoff - pd.Timedelta(days=365)
        table = league_context(fixtures, cutoff)
        values = club_values(con, cutoff.date())
        past = match_dates.loc[match_dates["date"].le(cutoff)]
        last = past.loc[past["date"].gt(previous)].drop_duplicates("player_id", keep="last")
        injury_counts = injury_dates.loc[injury_dates.date.gt(previous) & injury_dates.date.le(cutoff)].groupby("player_id").match_id.nunique()
        international = national_rows.loc[national_rows.date.gt(previous) & national_rows.date.le(cutoff)]
        squads = international.groupby("player_id").game_id.nunique()
        played = international.loc[international.minutes.gt(0)].groupby("player_id").game_id.nunique()
        minutes = international.groupby("player_id").minutes.sum()
        recent_titles = [title for title in titles if year_ago < title[0] <= cutoff]
        for item in last.itertuples(index=False):
            history = moves.get(item.player_id)
            active_moves = history.loc[history.date.le(cutoff)] if history is not None else None
            last_move = active_moves.iloc[-1] if active_moves is not None and not active_moves.empty else None
            club = int(last_move.club) if last_move is not None and last_move.date > item.date else item.club_id
            sofa_club = sof_club_ids.get(club)
            club_record = table.get((item.league, sofa_club), {})
            relative, count = values.get(club, (None, None))
            club_titles = Counter(kind for _, winner, kind in recent_titles if winner == club)
            # Club affiliation at the title date, rather than a claim of participation in that cup.
            affiliated = 0
            person_matches = past.loc[past.player_id.eq(item.player_id)]
            for date, winner, _ in recent_titles:
                seen = person_matches.loc[person_matches.date.le(date)]
                known_moves = active_moves.loc[active_moves.date.le(date)] if active_moves is not None else None
                last_seen = None if seen.empty else seen.iloc[-1]
                transfer = None if known_moves is None or known_moves.empty else known_moves.iloc[-1]
                if last_seen is not None and (date - last_seen.date).days <= 180:
                    affiliated_club = last_seen.club_id
                    if transfer is not None and transfer.date > last_seen.date:
                        affiliated_club = transfer.club
                    affiliated += int(affiliated_club == winner)
            rows.append(dict(
                player_id=item.player_id, cutoff=cutoff, **{k: v for k, v in club_record.items() if k != "season"},
                club_value_relative_to_league=relative, club_valued_players=count,
                club_days_since_change=None if last_move is None else (cutoff - last_move.date).days,
                club_changes_180d=0 if active_moves is None else int(active_moves.date.gt(previous).sum()),
                injury_reports_180d=int(injury_counts.get(item.player_id, 0)),
                club_league_titles_365d=club_titles["league"],
                club_domestic_cups_365d=club_titles["domestic"],
                club_international_titles_365d=club_titles["international"],
                player_affiliated_titles_365d=affiliated,
                national_squad_matches_180d=int(squads.get(item.player_id, 0)),
                national_appearances_180d=int(played.get(item.player_id, 0)),
                national_minutes_180d=int(minutes.get(item.player_id, 0)),
            ))
    return pd.DataFrame(rows).reindex(columns=["player_id", "cutoff", *CONTEXT_COLUMNS])


def read_national_sofascore(path, id_map, cohort):
    if path is None:
        return []
    evidence = {}
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            game = json.loads(line)
            if game["game_id"] in seen:
                raise ValueError("Partido duplicado en la captura de selecciones")
            seen.add(game["game_id"])
            for sof_id, minutes, _ in game["players"]:
                pid = id_map.get(sof_id)
                if pid in cohort:
                    key = (pid, f"sofa:{game['game_id']}")
                    evidence[key] = dict(player_id=pid, date=pd.Timestamp(game["date"]),
                                         game_id=key[1], minutes=minutes or 0)
    print(f"Selecciones SofaScore: {len(seen)} partidos revisados; {len(evidence)} convocatorias de partido vinculadas.")
    return list(evidence.values())


def import_sofascore_pilot(raw_path, database, output, cuts, national_path=None):
    try:
        import duckdb
    except ImportError as error:
        raise ValueError("Instala el extra de importación con pip install -e .[import-data]") from error

    with Path(raw_path).open(encoding="utf-8-sig") as handle:
        manifest = json.loads(next(handle))
        raw = [json.loads(line) for line in handle if line.strip()]
    if manifest["format"] != 1:
        raise ValueError("Formato de captura de SofaScore incompatible")
    selected = set(manifest["selected_clubs"])
    expected = {f["id"] for f in manifest["fixtures"] if {f["home"][0], f["away"][0]} & selected}
    if len(raw) != len(expected) or {r["id"] for r in raw} != expected:
        raise ValueError("La captura no contiene exactamente los partidos esperados")
    cuts = sorted(set(pd.to_datetime(cuts, format="%Y-%m-%d")))

    with duckdb.connect(str(database), read_only=True) as con:
        people = con.sql("""
            SELECT player_id, name, coalesce(first_name,'') AS first_name, coalesce(last_name,'') AS last_name,
                   CAST(date_of_birth AS DATE) AS birth_date FROM players WHERE date_of_birth IS NOT NULL
        """).df()
        mapping = canonical_ids(people, raw)
        matches, injuries = extract_matches(manifest, raw, mapping)
        if matches.empty:
            raise ValueError("El cruce no produjo apariciones identificadas")
        con.register("cohort", matches[["player_id"]].drop_duplicates())
        values = con.sql("""
            SELECT v.player_id, v.date, v.market_value_in_eur AS value_eur
            FROM player_valuations v JOIN cohort USING (player_id)
            WHERE v.date IS NOT NULL AND v.market_value_in_eur > 0 ORDER BY v.date,v.player_id
        """).df()
        sofa_national = read_national_sofascore(national_path, mapping, set(matches.player_id))
        context = context_rows(con, manifest, matches, injuries, cuts, sofa_national)
    player_ids = matches.player_id.unique()
    players = people.loc[people.player_id.isin(player_ids), ["player_id", "name", "birth_date"]].assign(position="Unknown")
    coverage = values.groupby("player_id", as_index=False)["date"].max().rename(columns={"date": "covered_through"})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tables = {"players":players,"matches":matches,"valuations":values,"coverage":coverage,"context":context,"injury_reports":injuries,
              "ids":pd.DataFrame(sorted(mapping.items()),columns=["sofascore_id","transfermarkt_id"])}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        print(f"{name}: {len(table):,} filas")
    print(f"SofaScore: {len(raw)} partidos; más/menos válido para {matches.loc[matches.plus_minus.notna(),'match_id'].nunique()}.")
