"""Regresiones para cruces entre ligas y para fechas de disponibilidad."""
from collections import defaultdict
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import unittest

import pandas as pd

from futval.model import read_dataset
from futval.season_panel import (
    SEASON_CONTEXT_NUMERIC, attach_affiliation, club_key, club_matches, load_season_standings, pair_campaign,
    roster_with_season_features, dated_competition_clubs,
)


class SeasonPanelTests(unittest.TestCase):
    def test_affiliation_at_cutoff_keeps_sporting_history_separate(self):
        season = pd.DataFrame({
            "player_id": [11, 22, 33], "team": ["Colo-Colo"] * 3, "league": ["CHL1"] * 3,
            **{column: [1.] * 3 for column in SEASON_CONTEXT_NUMERIC[:5]},
        })
        evidence = pd.DataFrame([
            (11, "2024-11-12", 2433, "CSD Colo-Colo", None, "valuation", 1),
            (11, "2025-01-01", 189, "CA Boca Juniors", "ARG1", "transfer", 3),
            (22, "2025-06-30", 2433, "CSD Colo-Colo", None, "valuation", 1),
            (22, "2026-01-26", 1531, "Elche CF", "ES1", "transfer", 3),
            (33, "2025-02-01", 69261, "Inter Miami CF", "MLS1", "transfer", 3),
        ], columns=["player_id", "date", "club_id", "club", "league", "affiliation_source", "priority"])
        evidence["date"] = pd.to_datetime(evidence.date)
        corrected = attach_affiliation(season, evidence, pd.Timestamp("2025-07-02")).set_index("player_id")
        self.assertEqual(corrected.league.tolist(), ["ARG1", "CHL1", "MLS1"])
        self.assertEqual(corrected.season_league.tolist(), ["CHL1"] * 3)
        self.assertEqual(corrected.affiliation_changed.tolist(), [True, False, True])
        self.assertTrue(pd.isna(corrected.loc[11, "season_club_rank_pct"]))
        self.assertEqual(corrected.loc[22, "season_club_rank_pct"], 1.)

    def test_exact_club_name_precedes_partial_match_in_another_league(self):
        season = pd.DataFrame({
            "player_id": [11, 22], "team": ["Universidad Católica", "Universidad Católica del Ecuador"],
            "league": ["CHL1", "ECU1"],
            **{column: [1., 1.] for column in SEASON_CONTEXT_NUMERIC[:5]},
        })
        evidence = pd.DataFrame([
            (11, "2025-06-30", 1, "CD Universidad Católica", None, "valuation", 1),
        ], columns=["player_id", "date", "club_id", "club", "league", "affiliation_source", "priority"])
        evidence["date"] = pd.to_datetime(evidence.date)
        corrected = attach_affiliation(season, evidence, pd.Timestamp("2025-07-02")).set_index("player_id")
        self.assertEqual(corrected.loc[11, "league"], "CHL1")
        self.assertFalse(corrected.loc[11, "affiliation_changed"])

    def test_player_requires_club_evidence(self):
        campaign = {
            "league":"ECU1", "started_on":pd.Timestamp("2024-01-01"), "completed_on":pd.Timestamp("2024-12-14"),
            "rows":[[9, "Jugador Prueba", 10, "Barcelona SC", 900]],
        }
        names = defaultdict(set, {"jugador prueba":{41, 42, 43}})
        columns = ["player_id","date","league","club_key"]
        appearances = pd.DataFrame(columns=columns)
        appearances["date"] = pd.to_datetime(appearances["date"])
        valuations = pd.DataFrame({
            "player_id":[41, 42, 43], "date":pd.to_datetime(["2024-06-01","2024-06-01","2025-01-01"]),
            "club_key":[club_key("FC Barcelona"), club_key("Barcelona SC Guayaquil"), club_key("Barcelona SC Guayaquil")],
        })
        self.assertFalse(club_matches(club_key("Barcelona SC"), club_key("FC Barcelona")))
        matches = pair_campaign(campaign, names, appearances, valuations, {})
        self.assertEqual([row[1] for row in matches], [42])

    def test_open_season_uses_roster_without_future_stats_or_membership(self):
        people = pd.DataFrame({
            "player_id": [1, 2, 3], "name": ["Actual", "Futuro", "Traspasado"],
            "birth_date": pd.to_datetime(["2000-01-01"] * 3),
        })
        evidence = pd.DataFrame([
            (1, "2023-12-01", 10, "Audax Italiano", None, "valuation", 1),
            (2, "2023-12-08", 10, "Audax Italiano", None, "transfer", 3),
            (3, "2023-11-15", 10, "Audax Italiano", None, "valuation", 1),
            (3, "2023-12-01", 20, "Club extranjero", "outside_scope", "transfer", 3),
        ], columns=["player_id", "date", "club_id", "club", "league", "affiliation_source", "priority"])
        evidence["date"] = pd.to_datetime(evidence.date)
        stats = pd.DataFrame(columns=[
            "player_id", "team", "league", "name", "birth_date", "season_minutes", *SEASON_CONTEXT_NUMERIC[:5],
        ])
        campaign = {
            "league": "CHL1", "started_on": pd.Timestamp("2023-01-22"),
            "completed_on": pd.Timestamp("2023-12-09"), "rows": [[1, "Actual", 99, "Audax Italiano"]],
        }
        cutoff = pd.Timestamp("2023-12-05")
        roster, clubs = roster_with_season_features(stats, people, evidence, [campaign], cutoff)
        result = attach_affiliation(roster, evidence, cutoff, club_competitions=clubs).set_index("player_id")
        self.assertEqual(result.index.tolist(), [1, 3])
        self.assertEqual(result.league.tolist(), ["CHL1", "outside_scope"])
        self.assertTrue(result.season_minutes.isna().all())
        games = pd.DataFrame([
            ("CHL1", "2022", "2022-11-02", 10, 20),
            ("CHL1", "2023", "2023-11-02", 10, 30),
            ("CHL1", "2023", "2023-12-08", 10, 20),
        ], columns=["league", "edition", "date", "home_club_id", "away_club_id"])
        games["date"] = pd.to_datetime(games.date)
        membership = dated_competition_clubs(games, cutoff)
        self.assertEqual(membership, {10: "CHL1", 30: "CHL1"})
        strict = attach_affiliation(roster, evidence, cutoff, club_competitions=clubs,
                                    dated_membership=membership).set_index("player_id")
        self.assertTrue(pd.isna(strict.loc[3, "league"]))

    def test_table_must_match_season_close(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "standings.jsonl"
            file.write_text(json.dumps({"season_id":1,"completed_on":"2024-05-20","tables":[]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fecha de cierre"):
                load_season_standings(file, [{"season_id":1,"completed_on":pd.Timestamp("2024-05-25")}])

    def test_future_completed_season_is_rejected(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "dataset.csv"
            file.write_text("cutoff,horizon,completed_on,season_minutes\n2024-05-24,2024-11-24,2024-05-25,900\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "todavía no había terminado"):
                read_dataset(file)


if __name__ == "__main__":
    unittest.main()
