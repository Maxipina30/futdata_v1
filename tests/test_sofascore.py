"""Pruebas sobre orden temporal y validación del más/menos."""
import unittest

import pandas as pd

from futval.sofascore import league_context, plus_minus_scores


class SofaScoreTests(unittest.TestCase):
    def test_plus_minus_uses_timeline_and_validates_final_score(self):
        def event(kind, minute, home, gh=None, ga=None, player_in=None, player_out=None):
            return [kind, "regular", minute, 0, home, None, player_in, player_out, gh, ga, None, False, None]

        match = {
            "home": [10, "Local", 1], "away": [20, "Visita", 1],
            "playersHome": [[1, "", None, "M", False], [2, "", None, "M", True]],
            "playersAway": [[3, "", None, "D", False]],
            "events": [
                event("goal", 90, False, 1, 1),
                event("substitution", 60, True, player_in=2, player_out=1),
                event("goal", 20, True, 1, 0),
            ],
        }
        self.assertEqual(plus_minus_scores(match), {1: 1, 2: -1, 3: 0})
        match["away"][2] = 2
        self.assertEqual(plus_minus_scores(match), {})

    def test_table_uses_latest_season_and_only_past_fixtures(self):
        fixtures = [
            dict(league="X", season=s, date=pd.Timestamp(d), home=[1, "Local", h], away=[2, "Visita", a])
            for s, d, h, a in (("23/24", "2024-05-01", 5, 0),
                               ("24/25", "2024-08-01", 0, 1),
                               ("24/25", "2024-09-01", 3, 0))
        ]
        result = league_context(fixtures, pd.Timestamp("2024-08-15"))
        self.assertEqual(result["X", 1]["club_points_per_game"], 0)
        self.assertEqual(result["X", 1]["club_rank_by_points"], 2)
        self.assertEqual(result["X", 2]["club_is_points_leader"], 1)


if __name__ == "__main__":
    unittest.main()
