"""Banco internacional de estadísticas de temporadas concluidas."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import FEATURES, latest_values
from .sofascore import normalized

SEASON_FIELDS = {
    "goals": "goals", "assists": "assists", "totalShots": "shots", "shotsOnTarget": "shots_on_target",
    "keyPasses": "key_passes", "bigChancesCreated": "big_chances_created", "expectedGoals": "xg",
    "expectedAssists": "xa", "tackles": "tackles", "interceptions": "interceptions",
    "ballRecovery": "recoveries", "totalDuelsWon": "duels_won", "successfulDribbles": "dribbles_won",
    "saves": "saves",
}
SEASON_CONTEXT_NUMERIC = (
    "season_club_rank_pct", "season_club_points_per_game", "season_club_goal_difference_per_game",
    "season_club_value_relative_to_league", "season_club_valued_share",
    "season_days_since_transfer", "season_transfers_180d",
)
SEASON_NUMERIC = (
    *SEASON_CONTEXT_NUMERIC,
    "season_minutes", "season_appearances", "season_rating", "season_pass_accuracy", "season_age_days",
    *(f"season_{column}_per90" for column in SEASON_FIELDS.values()),
)
LEAGUE_ALIASES = {
    "GB1": "Inglaterra", "ES1": "España", "IT1": "Italia", "L1": "Alemania", "FR1": "Francia",
    "PO1": "Portugal", "NL1": "Países Bajos", "CHL1": "Chile", "ARG1": "Argentina", "BRA1": "Brasil",
    "COL1": "Colombia", "URU1": "Uruguay", "ECU1": "Ecuador",
}
CLUB_NOISE = {"fc", "cf", "sc", "ac", "cd", "uc", "csd", "sl", "afc", "club", "de", "da", "do",
              "the", "as", "ss", "sv", "football", "calcio", "futebol", "futbol", "fussball", "1904", "1909"}
CLUB_ALIASES = {
    "man utd": "manchester united", "man city": "manchester city", "tottenham": "tottenham hotspur",
    "wolves": "wolverhampton wanderers", "brighton": "brighton hove albion",
    "spvgg greuther furth": "greuther furth", "bayern munchen": "bayern munich",
    "koln": "koln", "1 fc koln": "koln", "atletico madrid": "atletico madrid",
    "athletic club": "athletic bilbao", "inter": "inter milano", "internazionale": "inter milano",
    "tottenham hotspur": "tottenham hotspur", "psg": "paris saint germain",
    "estudiantes la plata": "estudiantes la plata", "estudiantes lp": "estudiantes la plata",
    "talleres cordoba": "talleres cordoba", "talleres": "talleres cordoba",
    "universidad de chile": "universidad chile", "u de chile": "universidad chile",
    "colo colo": "colo colo", "liga de quito": "ldu quito", "ldu": "ldu quito",
    "csd colo colo": "colo colo", "ca boca juniors": "boca juniors",
    "ca river plate": "river plate", "inter miami cf": "inter miami", "miami": "inter miami",
    "tsg 1899 hoffenheim": "hoffenheim", "tsg hoffenheim": "hoffenheim",
    "1 fc heidenheim": "heidenheim", "1 fc heidenheim 1846": "heidenheim",
    "real betis balompie": "real betis", "sporting braga": "braga", "sc braga": "braga",
    "vitoria sc": "vitoria guimaraes", "vitoria guimaraes sc": "vitoria guimaraes",
    "rionegro aguilas doradas": "aguilas doradas", "rionegro aguilas": "aguilas doradas",
    "sao paulo futebol clube": "sao paulo", "wolverhampton": "wolverhampton wanderers",
    "avs futebol sad": "avs", "avs futebol": "avs", "vfl bochum 1848": "vfl bochum",
    "club de gimnasia y esgrima la plata": "gimnasia y esgrima la plata",
    "gimnasia y esgrima": "gimnasia y esgrima la plata", "societa sportiva lazio s p a": "lazio",
    "central cordoba sde": "central cordoba",
    "nacional montevideo": "nacional montevideo", "club nacional de football": "nacional montevideo",
    "penarol": "penarol", "atl nacional": "atletico nacional",
    "barcelona sc": "barcelona guayaquil", "barcelona sc guayaquil": "barcelona guayaquil",
    "cd nacional": "nacional madeira", "nacional da madeira": "nacional madeira",
    "ind medellin": "independiente medellin", "dep cali": "deportivo cali",
}


def club_key(name):
    key = normalized(name)
    key = CLUB_ALIASES.get(key, key)
    compact = " ".join(word for word in key.split() if word not in CLUB_NOISE)
    return CLUB_ALIASES.get(compact, compact)


def club_matches(left, right):
    if not left or not right:
        return False
    if left == right:
        return True
    a, b = set(left.split()), set(right.split())
    shared = a & b
    return len(shared) >= 2 and (a <= b or b <= a)


def read_campaigns(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        manifest = json.loads(next(file))
        rows = [json.loads(line) for line in file if line.strip()]
    if manifest["schema"] != 1 or len({row["season_id"] for row in rows}) != len(rows):
        raise ValueError("Captura internacional inválida")
    for campaign in rows:
        end = pd.Timestamp(campaign["completed_on"])
        season = campaign.get("season", campaign["competition"])
        if campaign.get("start_on"):
            begin = pd.Timestamp(campaign["start_on"])
        else:
            begin = (pd.Timestamp(year=2000 + int(season[:2]), month=7, day=1)
                     if "/" in season else pd.Timestamp(year=int(season), month=1, day=1))
            if campaign["league"] == "COL1":
                begin = pd.Timestamp(year=int(season), month=1 if campaign["format"] == "apertura" else 7, day=1)
        if not begin < end:
            raise ValueError(f"Fechas de temporada inconsistentes: {season}")
        campaign.update(started_on=begin, completed_on=end)
    return manifest["stats"], rows


def aliases_by_name(players):
    index = defaultdict(set)
    for p in players.itertuples(index=False):
        aliases = (p.name, f"{p.first_name} {p.last_name}", p.player_code)
        for alias in aliases:
            name = normalized(alias) if isinstance(alias, str) else ""
            if name:
                index[name].add(p.player_id)
    return index


def pair_campaign(campaign, index, appearances, valuations, confirmed):
    start, end = campaign["started_on"], campaign["completed_on"]
    history = appearances.loc[(appearances.league == campaign["league"]) & appearances.date.between(start, end)]
    played = history.groupby("player_id").club_key.agg(set).to_dict()
    market = valuations.loc[valuations.date.between(start, end)].groupby("player_id").club_key.agg(set).to_dict()
    records = []
    for sid, name, team_id, team, *stats in campaign["rows"]:
        local_club = club_key(team)
        if sid in confirmed:
            records.append((sid, confirmed[sid], name, team_id, team, stats, "prior_name_dob"))
            continue
        candidates = index.get(normalized(name), set())
        for source, groups in (("name_and_appearance_club", played), ("name_and_valuation_club", market)):
            plausible = {pid for pid in candidates if any(club_matches(local_club, club) for club in groups.get(pid, ()))}
            if len(plausible) == 1:
                records.append((sid, plausible.pop(), name, team_id, team, stats, source))
                break
    return records


def load_market(con, match_from='2022-07-01', match_through='2025-07-02', values_from='2021-01-01'):
    players = con.sql("""
        SELECT player_id, name, coalesce(first_name,'') AS first_name, coalesce(last_name,'') AS last_name,
               coalesce(player_code,'') AS player_code, CAST(date_of_birth AS DATE) AS birth_date
        FROM players WHERE date_of_birth IS NOT NULL
    """).df()
    appearances = con.execute("""
        SELECT DISTINCT a.player_id, a.date, a.competition_id AS league, c.name AS club,
               CAST(c.club_id AS INTEGER) AS club_id
        FROM appearances a JOIN clubs c ON c.club_id = CAST(a.player_club_id AS VARCHAR)
        WHERE a.date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE) AND a.minutes_played>0
    """, [str(match_from), str(match_through)]).df()
    values = con.execute("""
        SELECT player_id, date, market_value_in_eur AS value_eur, coalesce(current_club_name,'') AS club,
               current_club_id AS club_id, player_club_domestic_competition_id AS league
        FROM player_valuations WHERE date >= CAST(? AS DATE)
          AND market_value_in_eur>0 ORDER BY date,player_id
    """, [str(values_from)]).df()
    cache = {name: club_key(name) for name in set(values.club) | set(appearances.club)}
    for source in (appearances, values):
        source["date"] = pd.to_datetime(source["date"])
        source["club_key"] = source["club"].map(cache)
    return players, appearances, values


def affiliation_evidence(appearances, values, transfers, domestic_leagues):
    columns = ["player_id", "date", "club_id", "club", "league"]
    return pd.concat([
        values[columns].assign(affiliation_source="valuation", priority=1),
        appearances.loc[appearances.league.isin(domestic_leagues), columns]
        .assign(affiliation_source="domestic_match", priority=2),
        transfers[columns].assign(affiliation_source="transfer", priority=3),
    ], ignore_index=True).dropna(subset=["club_id"]).loc[lambda d: d.club.ne("")]


def attach_affiliation(rows, evidence, cutoff, *, chile_clubs=None, direct_players=(), club_competitions=None,
                       dated_membership=None):
    """Distingue el club de las estadísticas del club observado al corte."""
    recent = evidence.date.ge(cutoff - pd.Timedelta(days=270))
    direct_history = evidence.player_id.isin(direct_players)
    available = evidence.loc[evidence.date.le(cutoff) & (recent | direct_history)]
    latest = available.loc[available.date.eq(available.groupby("player_id").date.transform("max"))]
    latest = latest.loc[latest.priority.eq(latest.groupby("player_id").priority.transform("max"))]
    latest = latest.loc[latest.groupby("player_id").club_id.transform("nunique").eq(1)]
    latest = latest.sort_values(["player_id", "league"], na_position="first").drop_duplicates("player_id", keep="last")
    latest = latest.rename(columns={"date": "affiliation_date", "club": "team", "league": "verified_league"})
    names = {name: club_key(name) for name in set(rows.team.dropna()) | set(latest.team)}
    historic = rows[["team", "league"]].drop_duplicates().assign(club_key=lambda d: d.team.map(names))
    historic = historic.loc[historic.groupby("club_key").league.transform("nunique").eq(1)]
    league_by_club = historic.drop_duplicates("club_key").set_index("club_key").league.dropna().to_dict()
    league_by_club.update(club_competitions or {})
    def historical_league(key):
        if key in league_by_club:
            return league_by_club[key]
        matches = {league for known, league in league_by_club.items() if club_matches(key, known)}
        return matches.pop() if len(matches) == 1 else None

    unknown_names = latest.loc[latest.verified_league.isna(), "team"].unique()
    fallback = {name: historical_league(names[name]) for name in unknown_names}
    latest["league"] = latest.verified_league.fillna(latest.team.map(fallback))
    if dated_membership is not None:
        # Archived valuation competition labels can describe a different date or use a player's former league.
        dated_leagues = set(dated_membership.values())
        name_keys = latest.team.map(names)
        authorized = name_keys.map(club_competitions or {}).where(lambda league: ~league.isin(dated_leagues))
        # When a name maps to multiple foreign IDs, favor the ID evidenced for the expected league.
        match = latest.assign(name_key=name_keys, expected=authorized).loc[authorized.notna()].copy()
        match["verified"] = match.verified_league.eq(match.expected)
        ids = match.groupby(["expected", "name_key", "club_id"], as_index=False).agg(
            verified=("verified", "max"), evidence=("player_id", "size"),
        )
        ids = ids.loc[ids.verified.eq(ids.groupby(["expected", "name_key"]).verified.transform("max"))]
        ids = ids.loc[ids.evidence.eq(ids.groupby(["expected", "name_key"]).evidence.transform("max"))]
        accepted = ids.drop_duplicates(["expected", "name_key"], keep=False).set_index(["expected", "name_key"]).club_id
        official_ids = pd.Series(list(zip(authorized, name_keys)), index=latest.index).map(accepted)
        authorized = authorized.where(latest.club_id.eq(official_ids))
        dated_league = latest.club_id.map(dated_membership)
        # Old affiliation evidence from the previous European season can retain former squad members.
        recent_season = latest.affiliation_date.ge(cutoff - pd.Timedelta(days=150))
        latest["league"] = dated_league.where(recent_season).fillna(authorized)
    if chile_clubs is not None and cutoff.year in chile_clubs:
        if dated_membership is not None:
            latest.loc[latest.league.eq("CHL1"), "league"] = None
        known_chilean = set().union(*chile_clubs.values())
        latest.loc[latest.club_id.isin(known_chilean), "league"] = "outside_CHL1"
        latest.loc[latest.club_id.isin(chile_clubs[cutoff.year]), "league"] = "CHL1"
    rows = rows.rename(columns={"team": "season_team", "league": "season_league"}).merge(
        latest[["player_id", "team", "league", "club_id", "affiliation_date", "affiliation_source"]],
        on="player_id", how="left", validate="one_to_one",
    )
    same_league = rows.season_league.eq(rows.league).fillna(False)
    club_pairs = zip(rows.season_team.map(names).fillna(""), rows.team.map(names).fillna(""))
    same_name = pd.Series([club_matches(a, b) for a, b in club_pairs], index=rows.index)
    same_club = same_name & same_league
    rows["affiliation_changed"] = ~same_club
    context = list(SEASON_CONTEXT_NUMERIC[:5])
    rows[context] = rows[context].where(same_club, axis=0)
    return rows


def load_season_standings(path, campaigns):
    columns = ["season_id", "sofa_team_id", *SEASON_CONTEXT_NUMERIC[:3]]
    dates = {c["season_id"]: c["completed_on"] for c in campaigns}
    entries = [c for c in campaigns if "tables" in c]
    if path is not None:
        with Path(path).open(encoding="utf-8-sig") as file:
            entries += [json.loads(line) for line in file if line.strip()]
    rows = []
    seen = set()
    for entry in entries:
        season_id = entry["season_id"]
        if season_id in seen or dates.get(season_id) != pd.Timestamp(entry["completed_on"]):
            raise ValueError("Tabla duplicada o sin fecha de cierre verificada")
        seen.add(season_id)
        if not entry["tables"]:
            continue
        table = max(entry["tables"], key=lambda t: (len(t["rows"]), sum(r[2] or 0 for r in t["rows"])))
        n = len(table["rows"])
        if n < 2:
            continue
        for team_id, position, played, points, gf, ga in table["rows"]:
            if not played or position is None or points is None:
                continue
            rows.append({
                "season_id": season_id, "sofa_team_id": team_id,
                "season_club_rank_pct": (n - position) / (n - 1),
                "season_club_points_per_game": points / played,
                "season_club_goal_difference_per_game": (gf - ga) / played
                if gf is not None and ga is not None else np.nan,
            })
    return pd.DataFrame(rows, columns=columns)


def add_season_club_value(rows, current, eligible_rosters, cutoff):
    # Se calcula para el club de la campaña, no para el nuevo club tras un traspaso.
    current = current.loc[(cutoff - current["current_date"]).dt.days.le(270)]
    valued = rows[["season_id", "sofa_team_id", "player_id"]].merge(current, on="player_id")
    keys = ["season_id", "sofa_team_id"]
    values = (valued.groupby(keys)["current_eur"].agg(["sum", "size"])
              .join(eligible_rosters.rename("roster"), how="right"))
    values["season_club_valued_share"] = values["size"].fillna(0) / values["roster"]
    reliable = values["sum"].where(values["size"].ge(8) & values["season_club_valued_share"].ge(.5))
    enough = reliable.groupby(level=0).transform("count").ge(values["roster"].groupby(level=0).transform("count") / 2)
    values["season_club_value_relative_to_league"] = (reliable / reliable.groupby(level=0).transform("median")).where(enough)
    return rows.merge(values[list(SEASON_CONTEXT_NUMERIC[3:5])].reset_index(), on=keys, how="left",
                      validate="many_to_one")


def roster_with_season_features(stats, people, evidence, campaigns, cutoff):
    """Choose identities from dated club evidence and attach optional season features."""
    recent = evidence.date.between(cutoff - pd.Timedelta(days=270), cutoff)
    players = people.loc[people.player_id.isin(evidence.loc[recent, "player_id"]),
                         ["player_id", "name", "birth_date"]]
    features = stats.drop(columns=["name", "birth_date"])
    active_campaigns = {}
    for campaign in sorted(campaigns, key=lambda item: item["started_on"]):
        league = campaign["league"]
        within_season = cutoff <= campaign["completed_on"] + pd.Timedelta(days=120)
        # Argentina can play a separate top-flight cup with the same clubs late in the calendar year.
        same_argentine_year = league == "ARG1" and cutoff.year == campaign["completed_on"].year
        if campaign["started_on"] <= cutoff and (within_season or same_argentine_year):
            active_campaigns[league] = campaign
    clubs = defaultdict(set)
    for league, campaign in active_campaigns.items():
        for _, _, _, name, *_ in campaign["rows"]:
            clubs[club_key(name)].add(league)
    return players.merge(features, on="player_id", how="left", validate="one_to_one"), {
        club: next(iter(leagues)) for club, leagues in clubs.items() if len(leagues) == 1
    }


def dated_competition_clubs(games, cutoff):
    latest = games.loc[games.date.le(cutoff)].sort_values("date")
    editions = latest.drop_duplicates("league", keep="last")
    editions = editions.loc[editions.date.ge(cutoff - pd.Timedelta(days=185)), ["league", "edition"]]
    games = latest.merge(editions, on=["league", "edition"], how="inner")
    clubs = pd.concat([
        games[["league", "home_club_id"]].rename(columns={"home_club_id": "club_id"}),
        games[["league", "away_club_id"]].rename(columns={"away_club_id": "club_id"}),
    ]).drop_duplicates()
    return clubs.loc[~clubs.club_id.duplicated(keep=False)].set_index("club_id").league.to_dict()


def build_season_panel(source, database, confirmed_path, *, cuts, standings_path=None, months=6, threshold=.25,
                       history_path=None, max_value_age=270, last_published_target=False,
                       chile_squads=None, chile_matches=None, chile_histories=None, roster_first=False):
    try:
        import duckdb
    except ImportError as error:
        raise ValueError("Instala el extra import-data para leer el snapshot") from error

    fields, campaigns = read_campaigns(source)
    cuts = sorted(set(pd.to_datetime(cuts, format="%Y-%m-%d")))
    if history_path is not None:
        historic_fields, history = read_campaigns(history_path)
        if fields != historic_fields or set(c["season_id"] for c in history) & set(c["season_id"] for c in campaigns):
            raise ValueError("La captura histórica tiene métricas incompatibles o ediciones repetidas")
        campaigns.extend(history)
    standings = load_season_standings(standings_path, campaigns)
    minutes_column = 4 + fields.index("minutesPlayed")
    eligible_rosters = pd.Series(
        {(campaign["season_id"], club): count
         for campaign in campaigns
         for club, count in Counter(row[2] for row in campaign["rows"] if (row[minutes_column] or 0) >= 90).items()},
        dtype="int64",
    )
    eligible_rosters.index.names = ["season_id", "sofa_team_id"]
    value_history_start = "1900-01-01" if max_value_age is None else (cuts[0] - pd.DateOffset(years=2)).date()
    match_start = min(c["started_on"] for c in campaigns)
    if roster_first:
        match_start = min(match_start, cuts[0] - pd.Timedelta(days=365))
    with duckdb.connect(str(database), read_only=True) as con:
        people, appearances, values = load_market(
            con, match_start.date(), cuts[-1].date(), value_history_start,
        )
        transfers = con.execute("""
            SELECT DISTINCT t.player_id, t.transfer_date AS date, t.to_club_id AS club_id,
                   coalesce(nullif(c.name, ''), nullif(t.to_club_name, ''), '') AS club,
                   c.domestic_competition_id AS league
            FROM transfers t LEFT JOIN clubs c ON c.club_id = CAST(t.to_club_id AS VARCHAR)
            WHERE transfer_date BETWEEN DATE '2015-01-01' AND CAST(? AS DATE)
              AND from_club_id IS DISTINCT FROM to_club_id AND to_club_id IS NOT NULL
        """, [str(cuts[-1].date())]).df()
        transfers["date"] = pd.to_datetime(transfers["date"])
        if roster_first:
            games = con.execute("""
                SELECT competition_id AS league, season AS edition, date, home_club_id, away_club_id
                FROM games WHERE competition_id IN (SELECT unnest(?))
                  AND date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
                  AND home_club_goals IS NOT NULL AND away_club_goals IS NOT NULL
            """, [list(LEAGUE_ALIASES), str(match_start.date()), str(cuts[-1].date())]).df()
            games["date"] = pd.to_datetime(games.date)
        domestic = {row[0] for row in con.sql("SELECT competition_id FROM competitions WHERE type = 'domestic_league'").fetchall()}
        club_leagues = dict(con.sql("""
            SELECT try_cast(club_id AS INTEGER), domestic_competition_id FROM clubs
            WHERE domestic_competition_id IS NOT NULL
        """).fetchall()) if chile_squads is not None else {}
    chile_links, chile_clubs, direct_players = {}, None, set()
    identity_audit = pd.DataFrame()
    if chile_squads is not None:
        from .chile_identity import local_club, read_chile_histories, read_lines, resolve_chile

        squads = read_lines(chile_squads)
        matches = read_lines(chile_matches)
        chile_links, identity_audit = resolve_chile(campaigns, squads, matches)
        chile_clubs = defaultdict(set)
        for record in squads:
            chile_clubs[record["year"]].add(record["club_id"])
        supplement_people, supplement_values, supplement_moves = read_chile_histories(
            chile_histories, squads, chile_links, club_leagues, include_squad_players=roster_first,
        )
        direct_players.update(supplement_values.player_id)
        people = pd.concat([people, supplement_people], ignore_index=True).drop_duplicates("player_id", keep="first")
        origin = values[["player_id","date","club","club_id","league"]].copy()
        values = pd.concat([values, supplement_values], ignore_index=True)
        values = values.sort_values("date", kind="stable").drop_duplicates(["player_id","date"], keep="last")
        values["club_key"] = values.club.map(club_key)
        transfers = pd.concat([transfers, supplement_moves], ignore_index=True)
        transfers["club_normalized"] = transfers.club.map(local_club)
        transfers = transfers.drop_duplicates(["player_id","date","club_id","club_normalized"],keep="last")
        if roster_first:
            # Link the actual match date and team to the verified identity in the same edition.
            match_clubs = defaultdict(set)
            squads_by_club = defaultdict(set)
            for record in squads:
                squads_by_club[(record["year"], local_club(record["club"]))].add(record["club_id"])
            for campaign in campaigns:
                if campaign["league"] != "CHL1":
                    continue
                year = campaign["completed_on"].year
                for _, _, team_id, team, *_ in campaign["rows"]:
                    for club_id in squads_by_club[(year, local_club(team))]:
                        match_clubs[year, team_id].add((club_id, team))
            dated_matches = []
            for match in matches:
                date = pd.Timestamp(match["ts"], unit="s").normalize()
                for side in ("Home", "Away"):
                    team_id = match[side.lower()][0]
                    possible = match_clubs[date.year, team_id]
                    if not possible or len({club_id for club_id, _ in possible}) != 1:
                        continue
                    club_id, team = min(possible)
                    dated_matches.extend(
                        (chile_links[sid][0], date, "CHL1", team, club_id)
                        for sid, _, _, _, _, minutes, *_ in match["players" + side]
                        if sid in chile_links and (minutes or 0) > 0
                    )
            appearances = pd.concat([appearances, pd.DataFrame(dated_matches, columns=[
                "player_id", "date", "league", "club", "club_id",
            ]).assign(club_key=lambda data: data.club.map(club_key))], ignore_index=True)
            domestic.add("CHL1")
        affiliation_values = pd.concat([values, origin], ignore_index=True).drop_duplicates(
            ["player_id","date","club_id"],keep="first")
    else:
        affiliation_values = values
    evidence = affiliation_evidence(appearances, affiliation_values, transfers, domestic)
    known = pd.read_csv(confirmed_path) if confirmed_path else pd.DataFrame(columns=["sofascore_id","transfermarkt_id"])
    confirmed = dict(zip(known.sofascore_id, known.transfermarkt_id))
    confirmed.update({sid: pid for sid,(pid,_) in chile_links.items()})
    index = aliases_by_name(people)
    gathered = []
    audit = []
    for campaign in campaigns:
        pairs = pair_campaign(campaign, index, appearances, values, confirmed)
        audit.append({"league": campaign["league"], "campaign": campaign["competition"],
                      "raw_players": len(campaign["rows"]), "candidate_links": len(pairs)})
        for sid, pid, name, team_id, team, stats, method in pairs:
            if sid in chile_links:
                method = chile_links[sid][1]
            row = dict(zip(fields, stats))
            minutes = row.get("minutesPlayed") or 0
            if minutes < 90:
                continue
            features = {f"season_{col}_per90": 90 * row[key] / minutes if row.get(key) is not None else np.nan
                        for key, col in SEASON_FIELDS.items()}
            gathered.append(dict(player_id=pid, sofascore_id=sid, sofa_team_id=team_id, team=team, league=campaign["league"], name=name,
                                 completed_on=campaign["completed_on"], season_id=campaign["season_id"], link=method,
                                 season_minutes=minutes, season_appearances=row.get("appearances"),
                                 season_rating=row.get("rating"), season_pass_accuracy=row.get("accuratePassesPercentage"),
                                 **features))
    seasons = pd.DataFrame(gathered)
    if seasons.empty:
        raise ValueError("No hay cruces verificados con rendimiento suficiente")
    # Si dos fuentes contradicen un cruce y no hay verificación previa por DOB, no se usa.
    identity = seasons[["sofascore_id","player_id"]].drop_duplicates()
    bad = set(identity.loc[identity.sofascore_id.duplicated(keep=False), "sofascore_id"])
    bad.update(identity.loc[identity.player_id.duplicated(keep=False), "sofascore_id"])
    seasons = seasons.loc[~seasons.sofascore_id.isin(bad)]
    seasons = seasons.merge(people[["player_id","birth_date"]], on="player_id", validate="many_to_one")
    seasons = seasons.merge(standings, on=["season_id","sofa_team_id"], how="left", validate="many_to_one")
    coverage = values.groupby("player_id", as_index=False)["date"].max().rename(columns={"date": "covered_through"})
    snapshot_date = (origin.date.max() if chile_squads is not None else values.date.max())
    direct_snapshot_date = supplement_values.date.max() if chile_squads is not None else pd.NaT
    starts = []
    for cutoff in cuts:
        horizon = cutoff + pd.DateOffset(months=months)
        # Selecciona el último torneo terminado por liga, también si su cobertura de cruces es baja.
        latest_campaign = {}
        for c in sorted(campaigns, key=lambda item: item["completed_on"]):
            if pd.Timedelta(0) <= cutoff - c["completed_on"] <= pd.Timedelta(days=365):
                latest_campaign[c["league"]] = c["season_id"]
        rows = seasons.loc[seasons["season_id"].isin(latest_campaign.values())]

        past = latest_values(values[["player_id","date","value_eur"]], cutoff, "current")
        rows = add_season_club_value(rows, past[["player_id","current_date","current_eur"]], eligible_rosters, cutoff)
        rows = rows.sort_values(["completed_on", "season_minutes"], ascending=False).drop_duplicates("player_id")
        club_competitions, dated_membership = None, None
        if roster_first:
            rows, club_competitions = roster_with_season_features(rows, people, evidence, campaigns, cutoff)
            dated_membership = dated_competition_clubs(games, cutoff)
        rows = attach_affiliation(rows, evidence, cutoff, chile_clubs=chile_clubs,
                                  direct_players=() if roster_first else direct_players,
                                  club_competitions=club_competitions,
                                  dated_membership=dated_membership)
        for status, mask in (
            ("unknown_club", rows.team.isna()),
            ("unknown_league", rows.team.notna() & rows.league.isna()),
            ("outside_scope", rows.league.notna() & ~rows.league.isin(LEAGUE_ALIASES)),
            ("in_scope_moved", rows.league.isin(LEAGUE_ALIASES) & rows.affiliation_changed),
        ):
            audit.append({"cutoff": cutoff, "affiliation_status": status, "rows": int(mask.sum())})
        rows = rows.loc[rows.league.isin(LEAGUE_ALIASES)].copy()
        known_transfers = transfers.loc[transfers.date.le(cutoff), ["player_id", "date"]].drop_duplicates()
        last_move = known_transfers.groupby("player_id").date.max()
        recent_moves = known_transfers.loc[known_transfers.date.gt(cutoff - pd.Timedelta(days=180))]
        rows["season_days_since_transfer"] = (cutoff - rows["player_id"].map(last_move)).dt.days
        rows["season_transfers_180d"] = rows["player_id"].map(recent_moves.groupby("player_id").size()).fillna(0)
        prior_cutoff = cutoff - pd.DateOffset(months=months)
        prior = latest_values(values[["player_id","date","value_eur"]], prior_cutoff, "prior")
        future = latest_values(values[["player_id","date","value_eur"]], horizon, "future")
        rows = rows.merge(past, on="player_id").merge(prior, on="player_id", how="left")
        rows = rows.merge(future, on="player_id", how="left").merge(coverage, on="player_id", how="left")
        rows["valuation_age_days"] = (cutoff - rows["current_date"]).dt.days
        if max_value_age is not None:
            rows = rows.loc[rows.valuation_age_days.le(max_value_age)].copy()
        rows["age"] = (cutoff - pd.to_datetime(rows["birth_date"])).dt.days / 365.2425
        rows["log_value"] = np.log(rows["current_eur"])
        rows["prior_valuation_age_days"] = (prior_cutoff - rows["prior_date"]).dt.days
        prior_value = rows["prior_eur"]
        if max_value_age is not None:
            prior_value = prior_value.where(rows.prior_valuation_age_days.le(max_value_age))
        rows["previous_return"] = rows["current_eur"] / prior_value - 1
        if last_published_target:
            horizon_observed = (snapshot_date >= horizon) | (
                rows.player_id.isin(direct_players) & (direct_snapshot_date >= horizon)
            )
        else:
            horizon_observed = rows["covered_through"].ge(horizon)
        observed = horizon_observed & rows.future_date.notna()
        if max_value_age is not None:
            observed &= (horizon - rows["future_date"]).dt.days.le(max_value_age)
        rows["future_eur"] = rows["future_eur"].where(observed)
        rows["valuation_updated_in_horizon"] = rows.future_date.gt(rows.current_date).where(observed)
        ratio = rows["future_eur"] / rows["current_eur"]
        rows["return"] = ratio - 1
        rows["target"] = ratio.ge(1 + threshold).astype("Int64").where(ratio.notna())
        rows = rows.assign(cutoff=cutoff, horizon=horizon, threshold=threshold, horizon_months=months, position="Unknown")
        rows["season_age_days"] = (cutoff - rows["completed_on"]).dt.days
        starts.append(rows)
    panel = pd.concat(starts, ignore_index=True)
    # The empty match-window features are left absent until read_dataset, where they stay missing.
    base = ["player_id","name","team","cutoff","horizon","current_eur","future_eur","return","target","threshold","horizon_months"]
    features = [key for key in FEATURES if key in panel]
    seasonal_features = [name for name in panel if name.startswith("season_") and name != "season_id"]
    output = panel[base + features + seasonal_features + [
        "completed_on", "season_id", "sofascore_id", "link", "affiliation_date", "affiliation_source",
        "affiliation_changed", "current_date", "prior_date", "future_date", "covered_through",
        "prior_valuation_age_days", "valuation_updated_in_horizon",
    ] + (["club_id"] if roster_first else [])]
    output.attrs["identity_audit"] = identity_audit
    return output, pd.DataFrame(audit)
