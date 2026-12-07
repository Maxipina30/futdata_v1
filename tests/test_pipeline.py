"""Pruebas de cobertura, cortes temporales y ranking con datos de juguete."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import pandas as pd

from futval.dataset import STATS, build_dataset
from futval.model import rank_players, read_dataset, split_temporal, train_and_evaluate


def write_rows(root, name, columns, rows):
    with (root / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def make_inputs(root, n=48):
    write_rows(root, "players", ("player_id", "name", "birth_date", "position"), [
        (f"P{i:02}", f"Jugador {i}", "2002-01-01", "F" if i % 2 else "M") for i in range(n)
    ])
    dates = ("2023-12-15", "2024-06-15", "2024-12-15", "2025-06-15", "2025-12-15", "2026-06-15")
    write_rows(root, "matches", ("player_id", "match_id", "date", "league", "team", "minutes", *STATS), [
        (f"P{i:02}", f"M{j}", date, "L1" if i % 3 else "L2", "Club", 80, i % 3, 1, 3, 1, 1, 0)
        for j, date in enumerate(dates) for i in range(n)
    ])
    write_rows(root, "valuations", ("player_id", "date", "value_eur"), [
        (f"P{i:02}", date, round((100_000 + i * 200) * (1.35 if i % 2 else 1.02) ** j))
        for j, date in enumerate(dates) for i in range(n)
    ])
    write_rows(root, "coverage", ("player_id", "covered_through"), [
        (f"P{i:02}", "2026-07-01") for i in range(n - 1)
    ])


class DatasetTests(unittest.TestCase):
    def test_as_of_features_and_coverage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            make_inputs(root, 3)
            data = build_dataset(root, ["2024-01-01"])
            first, riser, unobserved = [data.iloc[i] for i in range(3)]
            self.assertEqual(first.current_eur, 100_000)
            self.assertEqual(first.minutes_180d, 80)
            self.assertEqual(first.matches_90d, 1)
            self.assertEqual(first.target, 0)
            self.assertEqual(riser.target, 1)
            self.assertTrue(pd.isna(unobserved.target))
            self.assertTrue(pd.isna(unobserved.future_eur))

    def test_partial_stat_coverage_and_historical_position(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            make_inputs(root, 3)
            matches = pd.read_csv(root / "matches.csv")
            matches["match_position"] = "Centre-Forward"
            extra = matches.iloc[0].copy()
            extra["date"] = "2023-12-18"
            extra["match_id"] = "EXTRA"
            extra["match_position"] = "Left Winger"
            extra["shots"] = None
            pd.concat([matches, extra.to_frame().T], ignore_index=True).to_csv(root / "matches.csv", index=False)
            first = build_dataset(root, ["2024-01-01"]).iloc[0]
            self.assertEqual(first.position, "Left Winger")
            self.assertEqual(first.minutes_90d, 160)
            self.assertAlmostEqual(first.shots_per90_90d, 3 * 90 / 80)

    def test_unchanged_values_and_stale_future(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            make_inputs(root, 3)
            values = pd.read_csv(root / "valuations.csv")
            values = values.loc[~(values["player_id"].eq("P00") & values["date"].gt("2024-01-01"))]
            values.to_csv(root / "valuations.csv", index=False)
            fresh = build_dataset(root, ["2024-01-01"], max_value_age=270)
            self.assertEqual(fresh.iloc[0].target, 0)
            self.assertEqual(fresh.iloc[0].current_eur, fresh.iloc[0].future_eur)
            stale = build_dataset(root, ["2024-01-01"], max_value_age=20)
            self.assertTrue(pd.isna(stale.iloc[0].target))
            self.assertEqual(stale.iloc[1].target, 1)
            (root / "coverage.csv").unlink()
            data = build_dataset(root, ["2024-01-01"])
            self.assertTrue(data["target"].isna().all())


class ModelTests(unittest.TestCase):
    def test_purge_fit_and_rank(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            make_inputs(root)
            dataset = build_dataset(root, ["2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-07-01"])
            boundary = pd.Timestamp("2025-07-01")
            train, holdout = split_temporal(dataset, boundary)
            self.assertTrue(train["horizon"].lt(boundary).all())
            self.assertTrue(holdout["cutoff"].ge(boundary).all())
            self.assertTrue(set(train["player_id"]) & set(holdout["player_id"]))
            self.assertEqual(set(dataset.loc[dataset["cutoff"].eq("2026-07-01"), "target"].isna()), {True})

            dataset.to_csv(root / "dataset.csv", index=False)
            model, metrics = train_and_evaluate(read_dataset(root / "dataset.csv"), "2025-07-01", k=5)
            self.assertEqual(metrics["purged_rows"], 47)
            self.assertIn("mean_precision_at_k", metrics["market_and_performance"])
            joblib.dump(model, root / "model.joblib")
            ranked = rank_players(dataset, root / "model.joblib", limit=5)
            self.assertEqual(len(ranked), 5)
            self.assertTrue(ranked["probability"].between(0, 1).all())
            self.assertTrue(ranked["probability"].is_monotonic_decreasing)
            self.assertTrue((ranked["cutoff"] == "2026-07-01").all())


if __name__ == "__main__":
    unittest.main()
