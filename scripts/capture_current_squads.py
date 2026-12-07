"""Capture published values and active squads from Transfermarkt."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from decimal import Decimal
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError

from refresh_chile_transfermarkt import get

LEAGUES = {
    "GB1": ("premier-league", "GB1"), "ES1": ("laliga", "ES1"), "IT1": ("serie-a", "IT1"),
    "L1": ("bundesliga", "L1"), "FR1": ("ligue-1", "FR1"), "PO1": ("liga-portugal", "PO1"),
    "NL1": ("eredivisie", "NL1"), "ARG1": ("torneo-clausura", "ARGC"),
    "BRA1": ("campeonato-brasileiro-serie-a", "BRA1"), "CHL1": ("liga-de-primera", "CLPD"),
    "COL1": ("liga-dimayor-finalizacion", "COL1"), "ECU1": ("ligapro-serie-a", "EC1N"),
    "URU1": ("liga-auf-clausura", "URUC"),
}
EUROPE = {"GB1", "ES1", "IT1", "L1", "FR1", "PO1", "NL1"}
ROLES = {
    "Portero": "G", "Defensa central": "D", "Lateral izquierdo": "D", "Lateral derecho": "D", "Defensa": "D",
    "Pivote": "M", "Mediocentro": "M", "Interior izquierdo": "M", "Interior derecho": "M",
    "Mediocentro ofensivo": "M", "Centrocampista": "M", "Medio centro": "M", "Mediapunta": "M",
    "Extremo izquierdo": "F", "Extremo derecho": "F", "Delantero centro": "F",
    "Segundo delantero": "F", "Delantero": "F",
}


def priced(text):
    match = re.fullmatch(r"\s*([\d.,]+)\s*(M|mil)?\s*€\s*", text.strip())
    if not match:
        return None
    value, unit = match.groups()
    return int(Decimal(value.replace(".", "").replace(",", ".")) * {None:1,"mil":1000,"M":1000000}[unit])


def parse_date(text):
    match = re.search(r"\d{2}/\d{2}/\d{4}", text)
    return datetime.strptime(match.group(), "%d/%m/%Y").date() if match else None


def select_clubs(league, cutoff):
    slug, code = LEAGUES[league]
    page = get(f"/{slug}/startseite/wettbewerb/{code}")
    heading = page.title.get_text(" ",strip=True) if page.title is not None else ""
    if league in EUROPE:
        year = cutoff.year if cutoff.month >= 7 else cutoff.year-1
        season = f"{year % 100:02d}/{(year+1) % 100:02d}"
    else:
        year = cutoff.year-1
        season = str(cutoff.year)
    short_season = f"{year % 100:02d}/{(year + 1) % 100:02d}"
    if season not in heading and short_season not in heading:
        raise ValueError(f"Edición inesperada de {league}: {heading}")
    clubs = {}
    for a in page.select('table.items a[href*="/kader/verein/"]'):
        path = a["href"]
        match = re.fullmatch(r"/[^/]+/kader/verein/(\d+)/saison_id/(\d+)",path)
        if match and int(match.group(2)) == year:
            clubs[int(match.group(1))] = path
    if len(clubs) < 14:
        raise ValueError(f"Listado incompleto en {league}: {len(clubs)} clubes")
    return [(league, club, path) for club,path in clubs.items()]


def squad(job, cutoff):
    league,club_id,path = job
    page = get(path + "/plus/1")
    heading = page.select_one("h1")
    if heading is None:
        raise ValueError(f"Plantilla sin club: {job}")
    club = heading.get_text(" ",strip=True)
    rows = []
    for row in page.select("table.items > tbody > tr"):
        person = row.select_one('a[href*="/profil/spieler/"]')
        cells = row.find_all("td",recursive=False)
        if person is None or len(cells) < 9:
            continue
        player = re.search(r"/profil/spieler/(\d+)",person["href"])
        if not player:
            continue
        birth = parse_date(cells[2].get_text(" ",strip=True))
        joined = parse_date(cells[7].get_text(" ",strip=True))
        value = priced(cells[-1].get_text(" ",strip=True))
        if birth is None or not value or (joined and joined > cutoff):
            continue
        name = person.get_text(" ",strip=True)
        positions = cells[1].select("tr")
        raw_position = positions[-1].get_text(" ",strip=True) if len(positions)>1 else cells[1].get_text(" ",strip=True).removeprefix(name).strip()
        nationalities = sorted(set(img.get("title") or img.get("alt") for img in cells[3].select("img")
                                   if img.get("title") or img.get("alt")))
        rows.append({"player_id":player.group(1),"name":name,"league":league,"club_id":club_id,"club":club,
                     "birth":birth.isoformat(),"joined":joined.isoformat() if joined else None,
                     "position":ROLES.get(raw_position,"Unknown"),"position_raw":raw_position,
                     "nationalities":nationalities,"value":value})
    if len(rows) < 8:
        raise ValueError(f"Plantilla con menos de 8 jugadores tasados: {club}")
    return rows


def capture(cutoff, output, leagues):
    jobs, errors, rows = [], [], []
    for league in leagues:
        try:
            jobs.extend(select_clubs(league,cutoff))
        except (ValueError,HTTPError,URLError,TimeoutError) as error:
            errors.append({"league":league,"error":str(error)})
    with ThreadPoolExecutor(max_workers=6) as pool:
        requests = [(job,pool.submit(squad,job,cutoff)) for job in jobs]
        for i,(job,future) in enumerate(requests,1):
            try:
                rows.extend(future.result())
            except (ValueError,HTTPError,URLError,TimeoutError) as error:
                errors.append({"league":job[0],"club_id":job[1],"error":str(error)})
            if i % 30 == 0 or i == len(jobs):
                print(f"Plantillas evaluadas: {i}/{len(jobs)}",flush=True)
    by_player = {}
    for row in rows:
        by_player.setdefault(row["player_id"],[]).append(row)
    resolved, ambiguous = [], []
    for pid,candidates in by_player.items():
        dated = sorted(candidates,key=lambda row:row["joined"] or "",reverse=True)
        latest = [row for row in candidates if row["joined"] == dated[0]["joined"]]
        if any(row["club_id"] != latest[0]["club_id"] for row in latest):
            ambiguous.append(pid)
        else:
            resolved.append(latest[0])
    if not resolved:
        raise ValueError("No se obtuvo ninguna plantilla válida")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({"cutoff":cutoff.isoformat(),"players":resolved,"errors":errors,
                                  "scheduled_clubs":len(jobs),"ambiguous_player_ids":ambiguous},
                                 ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print(f"{len(resolved)} jugadores con tasación, {len(errors)} errores, {len(ambiguous)} afiliaciones ambiguas",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff",type=date.fromisoformat,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--league",action="append",choices=tuple(LEAGUES))
    args = parser.parse_args()
    capture(args.cutoff,args.output,args.league or list(LEAGUES))

