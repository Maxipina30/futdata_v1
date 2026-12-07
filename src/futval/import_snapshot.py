"""Adapta el snapshot publicado por dcaribou al contrato de FutVal."""
from pathlib import Path

import pandas as pd


def import_snapshot(database, output, matches_from, matches_through):
    try:
        import duckdb
    except ImportError as error:
        raise ValueError("Instala el extra de importación con pip install -e .[import-data]") from error

    database = Path(database)
    if not database.is_file():
        raise FileNotFoundError(database)
    start, end = (pd.to_datetime(date, format="%Y-%m-%d").date() for date in (matches_from, matches_through))
    if start > end:
        raise ValueError("La fecha inicial debe ser anterior o igual a la fecha final")

    with duckdb.connect(str(database), read_only=True) as con:
        matches = con.execute("""
            SELECT a.player_id, a.game_id AS match_id, a.date,
                   a.competition_id AS league, c.name AS team,
                   l.position AS match_position, a.minutes_played AS minutes, a.goals, a.assists,
                   NULL AS shots, NULL AS key_passes, NULL AS interceptions, NULL AS saves
            FROM appearances a
            JOIN competitions q ON q.competition_id = a.competition_id AND q.type = 'domestic_league'
            JOIN players p ON p.player_id = a.player_id AND p.date_of_birth IS NOT NULL
            JOIN clubs c ON c.club_id = CAST(a.player_club_id AS VARCHAR)
            LEFT JOIN game_lineups l ON l.game_id = a.game_id AND l.player_id = a.player_id
            WHERE a.date BETWEEN ? AND ? AND a.minutes_played > 0
              AND a.goals IS NOT NULL AND a.assists IS NOT NULL
            ORDER BY a.date, a.game_id, a.player_id
        """, [start, end]).df()
        if matches.empty:
            raise ValueError("No hay apariciones de liga válidas en el intervalo solicitado")
        con.register("cohort", matches[["player_id"]].drop_duplicates())
        players = con.sql("""
            SELECT p.player_id, p.name, CAST(p.date_of_birth AS DATE) AS birth_date, 'Unknown' AS position
            FROM players p JOIN cohort USING (player_id) ORDER BY p.player_id
        """).df()
        values = con.sql("""
            SELECT v.player_id, v.date, v.market_value_in_eur AS value_eur
            FROM player_valuations v JOIN cohort USING (player_id)
            WHERE v.date IS NOT NULL AND v.market_value_in_eur > 0
            ORDER BY v.date, v.player_id
        """).df()
    if values.empty:
        raise ValueError("No hay valoraciones positivas para los jugadores del intervalo")

    # Una observación posterior al horizonte es evidencia de seguimiento en el snapshot.
    # Conservar solo esta cohorte puede excluir a quienes dejan de aparecer en la fuente.
    coverage = values.groupby("player_id", as_index=False)["date"].max().rename(columns={"date": "covered_through"})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("players", players), ("matches", matches), ("valuations", values), ("coverage", coverage)):
        frame.to_csv(output / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        print(f"{name}: {len(frame):,} filas")
