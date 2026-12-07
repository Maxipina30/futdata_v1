"""Capture dated SofaScore league fixtures and compact player statistics."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
import json
from pathlib import Path
import threading
import time

from curl_cffi import requests

ROOT = Path(__file__).resolve().parents[1]
TOURNAMENTS = {
    "GB1": 17, "ES1": 8, "IT1": 23, "L1": 35, "FR1": 34, "PO1": 238, "NL1": 37,
    "CHL1": 11653, "ARG1": 155, "BRA1": 325, "COL1": 11539, "URU1": 278, "ECU1": 240,
}
STATS = (
    "minutesPlayed", "rating", "goals", "goalAssist", "totalShots", "onTargetScoringAttempt",
    "expectedGoals", "expectedAssists", "keyPass", "bigChanceCreated", "accuratePass", "totalPass",
    "totalTackle", "interceptionWon", "ballRecovery", "duelWon", "duelLost", "wonContest", "saves",
    "goalsPrevented",
)
BASE_URL = "https://www.sofascore.com/api/v1/"
LOCAL = threading.local()


def request(path):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session(impersonate="safari184", headers={
            "X-Requested-With": "XMLHttpRequest", "Referer": "https://www.sofascore.com/",
        })
    for attempt in range(4):
        try:
            response = LOCAL.session.get(BASE_URL + path, timeout=20)
            if response.status_code == 200:
                return response.json()
            if response.status_code in (403, 404):
                raise ValueError(f"{response.status_code}: {path}")
            if response.status_code != 429 and response.status_code < 500:
                raise ValueError(f"{response.status_code}: {path}")
        except requests.RequestsError:
            if attempt == 3:
                raise
        if attempt < 3:
            time.sleep(2 ** attempt)
    raise ValueError(f"Respuesta temporal persistente: {path}")


def seasons(league, tournament, start, end):
    rows = request(f"unique-tournament/{tournament}/seasons")["seasons"]
    editions = []
    for row in rows:
        numbers = row["year"].split("/")
        try:
            years = [int(n.strip()) for n in numbers]
        except ValueError:
            continue
        years = [n + 2000 if n < 100 else n for n in years]
        if min(years) <= end.year and max(years) >= start.year:
            editions.append((league, tournament, row["id"]))
    if not editions:
        raise ValueError(f"Sin ediciones para {league} en el intervalo")
    return editions


def fixtures(job, start, end):
    league, tournament, edition = job
    found = {}
    base = f"unique-tournament/{tournament}/season/{edition}/events"
    rounds = set()

    def add(events):
        for event in events:
            day = datetime.fromtimestamp(event["startTimestamp"], timezone.utc).date()
            if start <= day < end and event["status"]["type"] == "finished":
                found[event["id"]] = {
                    "match_id": event["id"], "date": day.isoformat(), "league": league,
                    "edition": edition, "home": event["homeTeam"]["name"], "away": event["awayTeam"]["name"],
                }

    for page in range(80):
        try:
            data = request(f"{base}/last/{page}")
        except ValueError as error:
            if league != "CHL1" or not rounds or not str(error).startswith("404:"):
                raise
            # Some editions advertise an extra page. Recover and verify by numbered round.
            for number in range(1, max(rounds) + 1):
                played = request(f"{base}/round/{number}")["events"]
                if not played:
                    raise ValueError(f"Jornada vacía: {job}, {number}") from error
                add(played)
            return found
        events = data["events"]
        rounds.update(event.get("roundInfo", {}).get("round") for event in events)
        rounds.discard(None)
        add(events)
        if not data.get("hasNextPage"):
            return found
    raise ValueError(f"Paginación incompleta: {job}")


def lineup(match):
    response = request(f"event/{match['match_id']}/lineups")
    rows = []
    for side in ("home", "away"):
        for entry in response.get(side, {}).get("players", []):
            player = entry["player"]
            stats = entry.get("statistics", {})
            if not stats.get("minutesPlayed"):
                continue
            rows.append([
                player["id"], player["name"], player.get("shortName"), player.get("dateOfBirthTimestamp"),
                entry.get("position", player.get("position")), side, *[stats.get(key) for key in STATS],
            ])
    if not rows:
        raise ValueError("Alineación sin minutos jugados")
    return [match["match_id"], rows]


def capture(start, end, leagues, output, workers):
    output.parent.mkdir(parents=True, exist_ok=True)
    fixture_path = output.with_suffix(".fixtures.json")
    error_path = output.with_suffix(".errors.json")
    fixture_errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        identities = list(pool.map(lambda pair: seasons(*pair, start, end),
                                   [(league, TOURNAMENTS[league]) for league in leagues]))
        jobs = [edition for group in identities for edition in group]
        all_matches = {}
        season_tasks = {pool.submit(fixtures, job, start, end): job for job in jobs}
        for future in as_completed(season_tasks):
            try:
                all_matches.update(future.result())
            except (ValueError, KeyError, requests.RequestsError) as error:
                fixture_errors.append({"edition": season_tasks[future], "error": str(error)})
        matches = sorted(all_matches.values(), key=lambda match: (match["date"], match["match_id"]), reverse=True)
        fixture_path.write_text(json.dumps({
            "start": start.isoformat(), "end_exclusive": end.isoformat(),
            "fields": STATS, "leagues": leagues, "matches": matches, "errors": fixture_errors,
        }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        completed = set()
        if output.exists():
            with output.open(encoding="utf-8") as file:
                completed = {json.loads(line)[0] for line in file if line.strip()}
        pending = [match for match in matches if match["match_id"] not in completed]
        print(f"{len(matches)} partidos terminados de {len(jobs)} ediciones; {len(pending)} por descargar.", flush=True)
        with output.open("a", encoding="utf-8", newline="\n") as file:
            errors = []
            # Bounded batches keep the latest fixtures first and leave a resumable checkpoint.
            for start_at in range(0, len(pending), workers * 8):
                batch = pending[start_at:start_at + workers * 8]
                downloads = {pool.submit(lineup, match): match for match in batch}
                for future in as_completed(downloads):
                    match = downloads[future]
                    try:
                        result = future.result()
                    except (ValueError, KeyError, requests.RequestsError) as error:
                        errors.append({"match_id": match["match_id"], "date": match["date"], "error": str(error)})
                    else:
                        file.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
                        completed.add(match["match_id"])
                file.flush()
                error_path.write_text(json.dumps(errors, ensure_ascii=False), encoding="utf-8")
                total = min(start_at + len(batch), len(pending))
                if total % (workers * 64) == 0 or total == len(pending):
                    print(f"{total}/{len(pending)} revisados; {len(errors)} sin tabla utilizable.", flush=True)
                if len(errors) >= 60 and len(errors) == total:
                    raise ValueError("Ninguna alineación pudo recuperarse en los primeros lotes")
    print(f"{len(completed)} alineaciones guardadas; {len(fixture_errors)} errores de calendario.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", required=True, type=date.fromisoformat)
    parser.add_argument("--until", dest="end", required=True, type=date.fromisoformat)
    parser.add_argument("--leagues", nargs="+", choices=TOURNAMENTS, default=list(TOURNAMENTS))
    parser.add_argument("--output", type=Path, default=ROOT / "data/sources/sofascore-dated-lineups.jsonl")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.start >= args.end or args.workers < 1:
        parser.error("El intervalo y el número de trabajadores deben ser positivos")
    capture(args.start, args.end, args.leagues, args.output, args.workers)
