"""Build the offline scouting dashboard from the completed annual evaluations."""
import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dashboard"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def number(value, digits=None):
    if value == "":
        return None
    amount = float(value)
    if not float("-inf") < amount < float("inf"):
        raise ValueError("Los datos del visor deben contener valores finitos")
    return round(amount, digits) if digits is not None else int(amount)


def load_current(directory):
    report = json.loads((directory / "current_summary.json").read_text(encoding="utf-8"))
    rows = {}
    for row in table(directory / "current.csv"):
        pid = row["player_id"]
        if pid in rows:
            raise ValueError(f"El pronóstico vigente repite el jugador {pid}")
        rows[pid] = {
            "id": pid, "name": row["name"], "club": row["club"], "league": row["league"],
            "position": row["position"], "age": number(row["display_age"]),
            "nationalities": [country for country in row["nationalities"].split("|") if country],
            "oldQuoteDays": None, "current": number(row["value"]),
            "estimated": number(row["estimated_eur"], 0), "lower": number(row["lower_eur"], 0),
            "upper": number(row["upper_eur"], 0), "observed": None,
            "gain": number(row["estimated_return"], 6), "actualGain": None,
            "matches12m": number(row.get("matches_12m", "")), "minutes12m": number(row.get("minutes_12m", "")),
            "rating12m": number(row.get("rating_12m", ""), 2),
            "up": number(row["probability_up"], 7), "up25": number(row["prob_rise_25"], 7),
            "up50": number(row["prob_rise_50"], 7), "up100": number(row["prob_rise_100"], 7),
        }
    if not rows or not report["tests"]:
        raise ValueError("Faltan pronósticos vigentes o cortes de evaluación")
    return rows, report


def historical_metrics(test):
    direction, magnitude = test["direction"], test["magnitude"]
    return {
        "horizon": test["horizon"], "validationCuts": test["validationCuts"],
        "classifier":test["classifier"], "regressor":test["regressor"],
        "trainPlayers":test["trainPlayers"],"trainRows":test["trainRows"],
        "seen":direction["rows"], "alerted":direction["alerted"],"raised":direction["positive"],
        "found":direction["true_positive"],"lowered":direction["lowered"],"flat":direction["flat"],
        "precision":direction["precision"],"recall":direction["recall"],"threshold":direction["threshold"],
        "ap":direction["ap"],"brier":direction["brier"],"mae":magnitude["mae_pp"],
        "medianError":magnitude["median_ae_pp"],"intervalCoverage":magnitude["intervalCoverage"],
        "marketReference":test.get("marketReference"),"noChangeReference":test["noChange"],"leagues":test["leagues"],
        "affordableYouth":test.get("affordableYouth"), "jumps": test["jumps"],
        "playersWithForm": test.get("playersWithForm"), "seasonalHoldout": test.get("seasonalHoldout", False),
    }


def load_payload(current):
    rows, report = load_current(current)
    return {
        "cutoff":report["cutoff"],"horizon":report["horizon"],"players":list(rows.values()),
        "trainingPlayers":report["trainPlayers"],"trainingRows":report["trainRows"],
        "classifier":report["classifier"],"regressor":report["regressor"],
        "classifierMode":report["classifierMode"],"regressorMode":report["regressorMode"],
        "playersWithMom":report.get("playersWithMom"),
        "playersWithForm":report.get("playersWithForm"), "trainWithForm":report.get("trainWithForm"),
        "schedule":report.get("schedule", "december"),
        "coveredClubs":report["scheduledClubs"],"captureErrors":len(report["snapshotErrors"]),
        "historicalTests":{key:historical_metrics(test) for key,test in report["tests"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current",type=Path,default=ROOT/"artifacts/scouting-current")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/scouting/index.html")
    args = parser.parse_args()

    payload = load_payload(args.current)
    embedded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    embedded = embedded.replace("<", "\\u003c")
    page = (SOURCE / "template.html").read_text(encoding="utf-8")
    for marker, content in (
        ("SCOUTING_CSS", (SOURCE / "scouting.css").read_text(encoding="utf-8")),
        ("SCOUTING_JS", (SOURCE / "scouting.js").read_text(encoding="utf-8")),
        ("SCOUTING_DATA", embedded),
    ):
        page = page.replace(f"/* {marker} */", content, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"{len(payload['players'])} pronósticos vigentes y evaluación histórica · {args.output}")


if __name__ == "__main__":
    main()

