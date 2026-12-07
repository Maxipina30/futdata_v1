"""Comprobaciones de los nuevos datos anteriores al corte y del pronóstico anual."""
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from futval.annual_features import add_injury_history, match_plus_minus
from futval.annual_model import ResidualDistribution, train_slice
from futval.chile_identity import resolve_chile


class AnnualTests(unittest.TestCase):
    def test_annual_training_uses_only_available_outcomes(self):
        data = pd.DataFrame({
            "cutoff": pd.to_datetime(["2022-06-12","2023-06-12","2024-06-12"]),
            "horizon": pd.to_datetime(["2023-06-12","2024-06-12","2025-06-12"]),
        })
        self.assertEqual(train_slice(data, pd.Timestamp("2023-06-12")).index.tolist(), [0])

    def test_injury_counts_clip_unfinished_episodes_and_leave_unknowns_missing(self):
        panel = pd.DataFrame({"player_id":["1","2"],"cutoff":[pd.Timestamp("2025-06-12")]*2})
        history = pd.DataFrame({
            "player_id":["1","1","1"], "start":pd.to_datetime(["2025-01-10","2025-06-10","2025-06-13"]),
            "end":pd.to_datetime(["2025-01-12","2025-06-15","2025-06-16"]),
            "games_missed":[1,4,2],"medical":[True,True,True],
        })
        result = add_injury_history(panel,history)
        self.assertEqual(result.loc[0,"injury_days_365d"],5)
        self.assertEqual(result.loc[0,"injury_episodes_365d"],2)
        self.assertTrue(pd.isna(result.loc[0,"injury_games_completed_365d"]))
        self.assertEqual(result.loc[0,"injury_active"],1.)
        self.assertTrue(pd.isna(result.loc[1,"injury_any_365d"]))

    def test_chile_links_use_birth_to_distinguish_homonyms(self):
        squads = [
            {"player_id":11,"name":"Juan Pérez","slug":"juan-perez","birth_date":"2000-05-10",
             "year":2024,"club":"CD Everton"},
            {"player_id":22,"name":"Juan Pérez","slug":"juan-perez","birth_date":"1997-02-05",
             "year":2024,"club":"CD Everton"},
            {"player_id":33,"name":"Luis Morales","slug":"luis-morales","birth_date":"1999-03-03",
             "year":2024,"club":"CD Everton"},
        ]
        date = int(pd.Timestamp("2000-05-10",tz="UTC").timestamp())
        matches = [{"playersHome":[[501,"Juan Pérez",date]],"playersAway":[]}]
        campaigns = [{"season_id":1,"league":"CHL1","completed_on":"2024-11-10",
                      "rows":[[501,"Juan Perez",1,"Everton de Viña del Mar"],
                              [502,"Juan Pérez",1,"Everton de Viña del Mar"],
                              [503,"Luis Morales",1,"Everton de Viña del Mar"]]}]
        links,_ = resolve_chile(campaigns,squads,matches)
        self.assertEqual(links,{501:(11,"sofa_birth_and_tm_name"),503:(33,"exact_name_tm_squad")})

    def test_plus_minus_uses_playing_interval_and_rejects_ambiguous_timing(self):
        def player(name, started, entered, subbed_out, minutes):
            return SimpleNamespace(player_id=name, club=1, started=started, entered=entered,
                                   subbed_out=subbed_out, red_minute=np.nan, minutes=minutes)
        rows = [player("starter",True,np.nan,50,50), player("sub",False,50,np.nan,40),
                player("same_minute",True,np.nan,60,60)]
        goals = [(30,1),(60,2),(70,1)]
        self.assertEqual(match_plus_minus(rows,goals,{1:2,2:1}),
                         [("starter",50,1,1),("sub",40,0,1)])
        self.assertEqual(match_plus_minus(rows,goals,{1:3,2:1}),[])

    def test_estimated_probabilities_and_intervals_are_ordered(self):
        prediction = np.linspace(-1,1,300)
        actual = prediction + np.sin(prediction*30) / 3
        result = ResidualDistribution(prediction,actual).forecast(np.array([-.25,.30,.70]))
        self.assertTrue((result.return_p10 <= result.return_p90).all())
        self.assertTrue((result.prob_rise >= result.prob_rise_25).all())
        self.assertTrue((result.prob_rise_25 >= result.prob_rise_50).all())
        self.assertTrue((result.prob_rise_50 >= result.prob_rise_100).all())
