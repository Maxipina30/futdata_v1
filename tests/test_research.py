"""Regresiones para el tratamiento por rol y la separación cronológica."""
import unittest

import numpy as np
import pandas as pd

from futval.research import RolePercentiles, precision_recall_at_threshold, temporal_folds
from futval.research_data import add_national, mask_by_role


class ResearchTests(unittest.TestCase):
    def test_alert_metrics_include_every_positive(self):
        result = precision_recall_at_threshold([1, 1, 1, 0, 0], np.array([.9, .5, .1, .7, .2]), .6)
        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_negative"], 2)
        self.assertEqual(result["alerted"], 2)
        self.assertAlmostEqual(result["precision"], .5)
        self.assertAlmostEqual(result["recall"], 1 / 3)

    def test_stats_apply_only_to_their_roles(self):
        data = pd.DataFrame({
            "position": ["G", "F", "Unknown"], "season_goals_per90": [1., 1., 1.],
            "season_saves_per90": [1., 1., 1.], "season_goals_prevented_per90": [-.1, -.1, -.1],
            "season_rating": [7., 7., 7.],
        })
        masked = mask_by_role(data)
        self.assertEqual(masked["season_goals_per90"].dropna().index.tolist(), [1])
        self.assertEqual(masked["season_saves_per90"].dropna().index.tolist(), [0])
        self.assertEqual(masked["season_goals_prevented_per90"].dropna().tolist(), [-.1])
        self.assertEqual(masked["season_rating"].count(), 3)

    def test_percentiles_use_training_records_from_the_same_role(self):
        feature = "season_goals_per90"
        train = pd.DataFrame({
            "position": ["D"] * 20 + ["F"] * 20,
            feature: [*range(20), *range(20, 40)],
        })
        transform = RolePercentiles((feature,)).fit(train)
        check = transform.transform(pd.DataFrame({"position": ["D", "F", "G"], feature: [20, 20, 20]}))
        np.testing.assert_allclose(check[feature].to_numpy(), [1., .025, np.nan])

    def test_only_mature_labels_are_available_at_validation(self):
        data = pd.DataFrame({
            "cutoff": pd.to_datetime(["2024-01-01"] * 2 + ["2024-07-01"] * 2 + ["2025-01-01"] * 2),
            "horizon": pd.to_datetime(["2024-07-01"] * 2 + ["2025-01-01"] * 2 + ["2025-07-01"] * 2),
            "target": [0, 1] * 3,
        })
        [(train, validation)] = temporal_folds(data)
        self.assertEqual(train.index.tolist(), [0, 1])
        self.assertEqual(validation.index.tolist(), [4, 5])

    def test_national_windows_preserve_unknown_minutes(self):
        panel = pd.DataFrame({"cutoff": [pd.Timestamp("2025-01-01")] * 3, "player_id": ["a", "b", "c"]})
        evidence = pd.DataFrame({
            "player_id": ["a", "a", "a", "b"], "game_id": [1, 2, 3, 4],
            "date": pd.to_datetime(["2024-11-01", "2024-11-02", "2025-01-02", "2024-11-01"]),
            "minutes": [0, 40, 90, np.nan],
        })
        result = add_national(panel, evidence)
        self.assertEqual(result["national_squad_matches_180d"].tolist(), [2, 1, 0])
        np.testing.assert_allclose(result["national_appearances_180d"].to_numpy(), [1, np.nan, 0])
        np.testing.assert_allclose(result["national_minutes_180d"].to_numpy(), [40, np.nan, 0])
