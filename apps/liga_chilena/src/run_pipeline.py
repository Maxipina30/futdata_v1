"""Actualiza los informes y el HTML a partir de los partidos de SofaScore."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

SRC = Path(__file__).resolve().parent
APP = SRC.parent


def validate_matches(through_round):
    rounds = Counter()
    for folder in sorted((APP / "data" / "raw").iterdir()):
        if not folder.is_dir():
            continue
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        lineups = json.loads((folder / "lineups.json").read_text(encoding="utf-8"))
        incidents = json.loads((folder / "incidents.json").read_text(encoding="utf-8"))
        if str(meta["event_id"]) != folder.name:
            raise SystemExit(f"Identificador incorrecto en {folder.name}")
        if (not all(lineups[side]["players"] for side in ("home", "away"))
                or not isinstance(incidents["incidents"], list)):
            raise SystemExit(f"Datos incompletos en {folder.name}")
        rounds[meta["round"]] += 1

    expected = {number: 8 for number in range(1, through_round + 1)}
    if rounds != expected:
        raise SystemExit(f"El caché no coincide con el corte de la fecha {through_round}: {dict(sorted(rounds.items()))}")
    print(f"{sum(rounds.values())} partidos completos hasta la fecha {through_round}.", flush=True)


def run(script, *arguments):
    subprocess.run([sys.executable, str(SRC / script), *arguments], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through-round", required=True, type=int, choices=range(1, 31), metavar="1-30")
    parser.add_argument("--refresh", action="store_true", help="Descarga partidos faltantes de SofaScore antes de recalcular.")
    args = parser.parse_args()
    if args.refresh:
        run("01_scrape.py", "--through-round", str(args.through_round))
    validate_matches(args.through_round)
    for script in ("00_build_player_index.py", "02_calc_plus_minus.py", "04_player_stats.py",
                   "06_precompute_events.py", "07_build_html.py"):
        run(script)


if __name__ == "__main__":
    main()
