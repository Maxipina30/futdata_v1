"""Cruce de IDs con planillas chilenas y valoraciones públicas de Transfermarkt."""
from collections import defaultdict
import json
from pathlib import Path
import re

import pandas as pd

from .sofascore import normalized


CLUB_ALIASES = {
    "everton": "everton vina del mar", "cd everton": "everton vina del mar",
    "everton de vina del mar": "everton vina del mar", "everton vina del mar": "everton vina del mar",
    "universidad de chile": "universidad chile", "u de chile": "universidad chile",
}


def local_club(name):
    n = normalized(name)
    if n in CLUB_ALIASES:
        return CLUB_ALIASES[n]
    ignore = {"cd","cf","fc","club","csd","de"}
    return " ".join(x for x in n.split() if x not in ignore)


def read_lines(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def lineup_birth_dates(matches):
    by_id = defaultdict(set)
    for match in matches:
        for pid, _, timestamp, *_ in match["playersHome"] + match["playersAway"]:
            if timestamp is not None:
                birth = pd.Timestamp(timestamp,unit="s",tz="UTC").date().isoformat()
                by_id[pid].add(birth)
    return by_id


def compatible_names(a, b):
    left, right = set(a.split()),set(b.split())
    return a == b or (len(left & right)>=2 and (left <= right or right <= left))


def resolve_chile(campaigns, squads, matches):
    """Coincidencias únicas por nacimiento y nombre, o por nombre completo, club y año."""
    dates = lineup_birth_dates(matches)
    by_birth = defaultdict(dict)
    by_club = defaultdict(list)
    for row in squads:
        aliases = {normalized(row["name"]), normalized(row["slug"])}
        item = (row["player_id"], aliases, row["birth_date"])
        by_birth[row["birth_date"]].setdefault(row["player_id"], set()).update(aliases)
        by_club[(row["year"],local_club(row["club"]))].append(item)
    candidates = defaultdict(set)
    methods = defaultdict(set)
    examined = []
    for campaign in campaigns:
        if campaign["league"] != "CHL1":
            continue
        year = pd.Timestamp(campaign["completed_on"]).year
        for sofa_id, name, _, team, *_ in campaign["rows"]:
            key = normalized(name)
            birth_dates = dates.get(sofa_id,set())
            ids = set()
            if len(birth_dates)==1:
                birth = next(iter(birth_dates))
                ids = {pid for pid,aliases in by_birth.get(birth,{}).items()
                       if any(compatible_names(key,alias) for alias in aliases)}
                method = "sofa_birth_and_tm_name"
            elif not birth_dates and len(key.split())>=2:
                ids = {pid for pid,aliases,_ in by_club.get((year,local_club(team)),[])
                       if key in aliases}
                method = "exact_name_tm_squad"
            else:
                method = "unresolved"
            if len(ids)==1:
                candidates[sofa_id].update(ids)
                methods[sofa_id].add(method)
            examined.append({"season_id":campaign["season_id"],"sofascore_id":sofa_id,"name":name,
                             "team":team,"dob_evidence":bool(birth_dates),"local_candidates":len(ids)})
    aliases = defaultdict(set)
    for sid, ids in candidates.items():
        for pid in ids:
            aliases[pid].add(sid)
    links = {
        sid:(pid,"sofa_birth_and_tm_name" if "sofa_birth_and_tm_name" in methods[sid] else "exact_name_tm_squad")
        for sid, ids in candidates.items() if len(ids)==1
        for pid in ids if len(aliases[pid])==1
    }
    audit = pd.DataFrame(examined)
    if not audit.empty:
        audit["player_id"] = audit.sofascore_id.map({sid:item[0] for sid,item in links.items()})
        audit["method"] = audit.sofascore_id.map({sid:item[1] for sid,item in links.items()})
    return links,audit


def parse_club_id(text, pattern):
    found = re.search(pattern,text or "")
    return int(found.group(1)) if found else None


def read_chile_histories(path, squads, links, club_leagues, *, include_squad_players=False):
    people_fields = ["player_id","name","first_name","last_name","player_code","birth_date"]
    value_fields = ["player_id","date","value_eur","club","club_id","league"]
    move_fields = ["player_id","date","club_id","club","league"]
    people, values, transfers = {}, [], []
    clubs = defaultdict(set)
    eligible = ({row["player_id"] for row in squads} if include_squad_players
                else {pid for pid, _ in links.values()})
    for row in squads:
        clubs[local_club(row["club"])].add(row["club_id"])
        pid = row["player_id"]
        if pid in eligible:
            people[pid] = (pid,row["name"],"",row["name"],row["slug"],pd.Timestamp(row["birth_date"]))
    by_name = {name:next(iter(ids)) for name,ids in clubs.items() if len(ids)==1}
    for record in read_lines(path):
        pid = int(record["player_id"])
        if pid not in eligible:
            continue
        for v in record["values"]:
            price = v.get("y")
            if price is None or price <= 0:
                continue
            date = pd.to_datetime(v.get("datum_mw"),format="%d/%m/%Y",errors="coerce")
            if pd.isna(date):
                continue
            name = v.get("verein") or ""
            club = parse_club_id(v.get("wappen"),r"/(\d+)(?:_|\.)") or by_name.get(local_club(name))
            values.append((pid,date,price,name,club,club_leagues.get(club)))
        for t in record["transfers"]:
            if t.get("upcoming") or t.get("futureTransfer"):
                continue
            date = pd.to_datetime(t.get("dateUnformatted"),format="%Y-%m-%d",errors="coerce")
            if pd.isna(date):
                continue
            name = t.get("to",{}).get("clubName") or ""
            club = parse_club_id(t.get("to",{}).get("href"),r"/verein/(\d+)") or by_name.get(local_club(name))
            original = parse_club_id(t.get("from",{}).get("href"),r"/verein/(\d+)")
            special = t.get("to",{}).get("isSpecial") and club is None
            if club is not None and club != original:
                transfers.append((pid,date,club,name,club_leagues.get(club)))
            elif special and name:
                transfers.append((pid,date,-1,name,"outside_scope"))
    return (pd.DataFrame(people.values(),columns=people_fields), pd.DataFrame(values,columns=value_fields),
            pd.DataFrame(transfers,columns=move_fields))
