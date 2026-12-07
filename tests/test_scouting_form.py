"""Check the date boundaries and positional masks of the scouting features."""
import unittest

import pandas as pd

from futval.scouting_form import COUNTS, add_form
from scripts.train_current_scouting import finished_cuts, semiyearly_cuts


class ScoutingFormTests(unittest.TestCase):
    def test_last_12_months_crosses_seasons_without_using_cutoff_day(self):
        cut = pd.Timestamp("2024-07-01")
        rows = [
            (10, "2023-06-30", "F", 6, None),
            (10, "2023-07-01", "F", 1, None),
            (10, "2024-02-01", "F", 1, None),
            (10, "2024-07-01", "F", 9, None),
            (20, "2024-02-01", "G", 0, 4),
        ]
        appearances = pd.DataFrame([
            {**dict.fromkeys([*COUNTS, "rating", "accuratePass", "totalPass", "duelWon", "duelLost"]), "date": pd.Timestamp(day), "player_id": player,
             "position": role, "minutesPlayed": 90, "goals": goals, "saves": saves}
            for player, day, role, goals, saves in rows
        ])
        players = pd.DataFrame({"player_id": [10, 20, 30], "league": ["GB1"] * 3,
                                "position": ["F", "G", "D"]})
        result = add_form(players, appearances, cut, {"GB1": {"fixtures": 10, "lineups": 10}})
        self.assertEqual(result.loc[0, "minutes_12m"], 180)
        self.assertEqual(result.loc[0, "goals_per90_12m"], 1)
        self.assertTrue(pd.isna(result.loc[0, "saves_per90_12m"]))
        self.assertEqual(result.loc[1, "saves_per90_12m"], 4)
        self.assertTrue(pd.isna(result.loc[1, "goals_per90_12m"]))
        self.assertTrue(pd.isna(result.loc[2, "minutes_12m"]))

    def test_only_mature_semiyearly_cuts_are_used_for_training(self):
        dates = list(semiyearly_cuts())
        self.assertEqual({date.month for date in dates}, {1, 7})
        self.assertTrue(all(date.day == 1 for date in dates))
        self.assertEqual(finished_cuts(dates, pd.Timestamp("2024-01-01"))[-1],
                         pd.Timestamp("2023-01-01"))
        self.assertEqual(finished_cuts(dates, pd.Timestamp("2024-12-05"))[-1],
                         pd.Timestamp("2023-07-01"))
