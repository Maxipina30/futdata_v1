"""Capture public Chilean squad identities and official Transfermarkt histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

ROOT = "https://www.transfermarkt.es"


def get(path, json_result=False):
    request = Request(ROOT + path, headers={"User-Agent":"Mozilla/5.0 (compatible; futval-research/1.0)"})
    for attempt in range(3):
        try:
            with urlopen(request,timeout=18) as response:
                body = response.read()
                return json.loads(body) if json_result else BeautifulSoup(body, "html.parser")
        except (HTTPError, URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in (429,500,502,503,504):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def club_rows(job):
    year, path, club_id = job
    squad = get(path + "/plus/1")
    heading = squad.select_one("h1")
    if heading is None:
        raise ValueError("Plantilla sin encabezado")
    result = []
    for row in squad.select("table.items > tbody > tr"):
        person = row.select_one('a[href*="/profil/spieler/"]')
        if person is None:
            continue
        link = re.search(r"/([^/]+)/profil/spieler/(\d+)", person["href"])
        cells = row.find_all("td", recursive=False)
        date = re.search(r"\d{2}/\d{2}/\d{4}", cells[2].get_text(" ",strip=True)) if len(cells)>2 else None
        if link is None or date is None:
            continue
        birth = datetime.strptime(date.group(),"%d/%m/%Y").date().isoformat()
        result.append({"year":year,"club_id":club_id,"club":heading.get_text(" ",strip=True),
                       "player_id":int(link.group(2)),"slug":link.group(1),"name":person.get_text(" ",strip=True),
                       "birth_date":birth})
    if not result:
        raise ValueError("Plantilla sin jugadores")
    return result


def capture_squads(output, years):
    jobs = []
    for year in years:
        page = get(f"/primera-division-de-chile/startseite/wettbewerb/CLPD/saison_id/{year-1}")
        heading = page.title.get_text(" ", strip=True) if page.title else ""
        if str(year) not in heading:
            raise ValueError(f"La temporada devuelta no corresponde al año {year}")
        clubs = {}
        for a in page.select('table.items a[href*="/kader/verein/"]'):
            path = a["href"]
            found = re.fullmatch(r"/[^/]+/kader/verein/(\d+)/saison_id/(\d+)",path)
            if found and int(found.group(2)) == year - 1:
                clubs[int(found.group(1))] = path
        if len(clubs) < 14:
            raise ValueError(f"Transfermarkt solo devolvió {len(clubs)} clubes en {year}")
        jobs.extend((year,path,id) for id,path in clubs.items())
    with output.open("w",encoding="utf-8",newline="\n") as file, ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [(job, pool.submit(club_rows, job)) for job in jobs]
        for job,future in tasks:
            try:
                rows = future.result()
                file.writelines(json.dumps(row,ensure_ascii=False)+"\n" for row in rows)
                print(f"Plantilla {job[0]} / {job[2]}: {len(rows)}",flush=True)
            except (HTTPError,URLError,TimeoutError,ValueError) as error:
                print(f"Plantilla {job[0]} / {job[2]}: {error}",flush=True)


def captures_for_player(pid):
    graph = get(f"/ceapi/marketValueDevelopment/graph/{pid}",json_result=True)
    transfers = get(f"/ceapi/transferHistory/list/{pid}",json_result=True)
    if not isinstance(graph.get("list"),list) or not isinstance(transfers.get("transfers"),list):
        raise ValueError("Historial incompleto o inesperado")
    return {"player_id":pid,"values":graph["list"],"transfers":transfers["transfers"]}


def capture_histories(output, ids):
    existing = set()
    if output.exists():
        with output.open(encoding="utf-8") as file:
            existing.update(json.loads(line)["player_id"] for line in file if line.strip())
    ids = sorted(set(ids) - existing)
    with output.open("a",encoding="utf-8",newline="\n") as file, ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [(pid, pool.submit(captures_for_player, pid)) for pid in ids]
        for n,(pid,future) in enumerate(tasks,1):
            try:
                file.write(json.dumps(future.result(),ensure_ascii=False,separators=(",",":"))+"\n")
                file.flush()
            except (HTTPError,URLError,TimeoutError,ValueError) as error:
                print(f"Historial {pid}: {error}",flush=True)
            if n % 50 == 0 or n == len(ids):
                print(f"Historiales consultados: {n}/{len(ids)}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources",type=Path,default=Path("data/sources"))
    parser.add_argument("--years",nargs="+",type=int)
    parser.add_argument("--ids",type=Path)
    parser.add_argument("--from-panel",action="store_true",help="Cruza las capturas de SofaScore con las plantillas.")
    args = parser.parse_args()
    args.sources.mkdir(parents=True,exist_ok=True)
    if args.years:
        capture_squads(args.sources/"transfermarkt-chile-squads.jsonl",args.years)
    if args.ids:
        capture_histories(args.sources/"transfermarkt-chile-history.jsonl",map(int,args.ids.read_text().split()))

    if args.from_panel:
        from futval.chile_identity import read_lines, resolve_chile
        from futval.season_panel import read_campaigns

        sources = args.sources
        campaigns = (read_campaigns(sources/"sofascore-season-expansion.jsonl")[1]
                     + read_campaigns(sources/"sofascore-season-history.jsonl")[1])
        squads = read_lines(sources/"transfermarkt-chile-squads.jsonl")
        matches = read_lines(sources/"sofascore-chile-match-history.jsonl")
        links,_ = resolve_chile(campaigns,squads,matches)
        capture_histories(sources/"transfermarkt-chile-history.jsonl",(pid for pid,_ in links.values()))
