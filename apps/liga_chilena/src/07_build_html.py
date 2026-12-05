"""Genera el dashboard HTML autocontenido de la Liga Chilena."""
import csv
import json
import sys

from plotly.offline import get_plotlyjs
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
REPORTS = APP / "reports"
sys.path.insert(0, str(APP))
from analysis_metrics import RADAR_BY_POS, championship_score


def number(row, key):
    value = row.get(key)
    return float(value) if value else None


def read_report(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def build_players():
    positions = {row["player_id"]: row for row in read_report("player_index.csv")}
    plus_minus = {row["player_id"]: row for row in read_report("plus_minus_liga.csv")}

    players = []
    for row in read_report("player_stats.csv"):
        player_id = row["player_id"]
        pm = plus_minus.get(player_id, {})
        position = positions.get(player_id, {})
        profile = {key: number(row, key) for metrics in RADAR_BY_POS.values() for key in metrics.values()}
        profile["pm_per90"] = number(pm, "pm_per90")
        xi = {key: number(row, key) for key in ("minutes", "duel_win_pct", "rec_per90", "ga_per90",
                                                "kp_per90", "saves_per90", "int_per90", "clr_per90", "g_per90")}
        xi.update(position=position.get("position"), pm_per90=profile["pm_per90"])
        players.append({
            "name": row["player"],
            "team": row["team"],
            "pos": position.get("pos_label", "Sin posición"),
            "role": position.get("position", "?"),
            "id": int(player_id),
            "mins": int(float(row["minutes"])),
            "g": int(row["goals"]),
            "a": int(row["assists"]),
            "shots": int(row["shots"]),
            "pm": profile["pm_per90"],
            "pm_raw": number(pm, "pm"),
            "pm_mins": number(pm, "minutos"),
            "gf": number(pm, "gf_on"),
            "ga": number(pm, "ga_on"),
            "sot": int(row["sot"]),
            "g90": number(row, "g_per90"),
            "a90": number(row, "a_per90"),
            "ga90": number(row, "ga_per90"),
            "profile": profile,
            "xi": round(float(championship_score(xi)), 3),
        })
    return players


def build_teams(matches):
    teams = {}
    for match in sorted(matches, key=lambda item: (item["start_timestamp"], item["event_id"]), reverse=True):
        for side, opponent in (("home", "away"), ("away", "home")):
            team = teams.setdefault(match[f"{side}_team"], {
                "pj": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "pts": 0, "form": [],
            })
            goals_for = match[f"{side}_score"]
            goals_against = match[f"{opponent}_score"]
            result = "G" if goals_for > goals_against else "P" if goals_for < goals_against else "E"
            counter, points = {"G": ("w", 3), "E": ("d", 1), "P": ("l", 0)}[result]
            team["pj"] += 1
            team[counter] += 1
            team["pts"] += points
            team["gf"] += goals_for
            team["ga"] += goals_against
            if len(team["form"]) < 5:
                team["form"].append([match["round"], match[f"{opponent}_team"], side, goals_for, goals_against, result])
    return teams


def main():
    matches = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((APP / "data" / "raw").glob("*/meta.json"))
    ]
    if not matches:
        raise SystemExit("No hay partidos para generar el dashboard.")
    with (APP / "data" / "processed" / "player_match_stats.csv").open(encoding="utf-8", newline="") as file:
        processed_ids = {int(row["match_id"]) for row in csv.DictReader(file)}
    if processed_ids != {match["event_id"] for match in matches}:
        raise SystemExit("Los datos procesados no coinciden con los partidos crudos. Ejecuta run_pipeline.py.")

    data = {
        "teams": build_teams(matches),
        "players": build_players(),
        "roles": RADAR_BY_POS,
        "goals": [[r["scoring_team"], r["conceding_team"], r["franja"], int(r["minute"]), r["date"]]
                  for r in read_report("goals_by_minute.csv")],
        "subs": [[int(float(r["player_in_id"])) if r["player_in_id"] else None, r["player_in"], r["team"], int(r["minute"]),
                  int(r["pm_after"]), r["date"]] for r in read_report("substitution_impact.csv")],
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (Path(__file__).parent / "templates" / "dashboard.html").read_text(encoding="utf-8")
    analysis = (Path(__file__).parent / "templates" / "analysis.js").read_text(encoding="utf-8")
    dashboard = (template.replace("__ROUND__", str(max(match["round"] for match in matches)))
                 .replace("__MATCH_COUNT__", str(len(matches)))
                 .replace("__PLOTLY_JS__", get_plotlyjs())
                 .replace("__ANALYSIS_JS__", analysis)
                 .replace("__FUTDATA_JSON__", payload))
    output = APP / "web" / "index.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(dashboard, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
