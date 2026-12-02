"""Check author-derived development event groups against FEMA disaster declarations.

For each development event group, up to 6 representative image locations
(the 4 most populated 0.1-degree cells plus up to 2 others) are reverse-geocoded
to a county with the US Census Geocoder. The image's capture date is then matched
against OpenFEMA Disaster Declarations Summaries (v2) for that county, or a
statewide designation, when it falls between incident begin - 3 days and
incident end + 14 days. COVID-19 (Biological) declarations are ignored because
they cover every county from 2020 to 2023.

Only coordinates and dates of development images are sent to the Census
geocoder. No labels, test data or personal data are sent.

Usage:
    python -P src/verify_fema_events.py --cache-dir <dir for downloaded API data> \
        --out results/event_fema_verification.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXIF_CSV = ROOT / "data/metadata/ladi_v2_exif_metadata.csv"
ASSIGN_CSV = ROOT / "configs/event_group_assignments.csv"
OPENFEMA = "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries"
GEOCODER = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"


def fetch_declarations(cache: Path) -> list[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / "openfema_declarations_2015_2022.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    flt = "incidentBeginDate ge '2015-06-01T00:00:00.000Z' and incidentBeginDate le '2022-12-31T00:00:00.000Z'"
    sel = ("disasterNumber,state,declarationType,declarationTitle,incidentType,"
           "incidentBeginDate,incidentEndDate,fipsStateCode,fipsCountyCode")
    rows, skip = [], 0
    while True:
        q = urllib.parse.urlencode({"$filter": flt, "$select": sel, "$top": 10000, "$skip": skip})
        page = json.load(urllib.request.urlopen(f"{OPENFEMA}?{q}", timeout=120))["DisasterDeclarationsSummaries"]
        rows += page
        if len(page) < 10000:
            break
        skip += 10000
    f.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def geocode(lat: float, lon: float):
    q = urllib.parse.urlencode({"x": lon, "y": lat, "benchmark": "Public_AR_Current",
                                "vintage": "Current_Current", "layers": "Counties", "format": "json"})
    for _ in range(3):
        try:
            r = json.load(urllib.request.urlopen(f"{GEOCODER}?{q}", timeout=30))
            c = r["result"]["geographies"].get("Counties", [])
            return (c[0]["STATE"], c[0]["COUNTY"], c[0]["NAME"]) if c else None
        except Exception:
            time.sleep(2)
    return "ERR"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    decl = [d for d in fetch_declarations(a.cache_dir) if d["incidentType"] != "Biological"]
    p = lambda s: datetime.fromisoformat(s.replace("Z", "")[:19]) if s else None
    by_county = defaultdict(list)
    for d in decl:
        d["_b"] = p(d["incidentBeginDate"])
        d["_e"] = p(d["incidentEndDate"]) or d["_b"] + timedelta(days=60)
        by_county[(d["fipsStateCode"], d["fipsCountyCode"])].append(d)

    ex = {r["local_path"]: r for r in csv.DictReader(open(EXIF_CSV, newline="", encoding="utf-8"))}
    events = defaultdict(list)
    for r in csv.DictReader(open(ASSIGN_CSV, newline="", encoding="utf-8")):
        if r["split"] in ("train", "val"):
            e = ex[r["local_path"]]
            events[r["event_group"]].append((datetime.fromisoformat(e["timestamp"]),
                                             float(e["gps_lat"]), float(e["gps_lon"])))

    samples = []
    for ev in sorted(events):
        cells = defaultdict(list)
        for t, la, lo in sorted(events[ev]):
            cells[(round(la, 1), round(lo, 1))].append((t, la, lo))
        ordered = sorted(cells.values(), key=lambda c: (-len(c), c[0]))
        rest = ordered[4:]
        pick = [c[0] for c in ordered[:4]] + [c[0] for c in rest[::max(1, len(rest) // 2 or 1)][:2]]
        samples += [(ev,) + s for s in pick]

    with ThreadPoolExecutor(8) as pool:
        geo = list(pool.map(lambda s: geocode(s[2], s[3]), samples))

    stats = defaultdict(lambda: {"n": 0, "geo": 0, "any": 0, "m": Counter(), "counties": set()})
    for (ev, t, la, lo), g in zip(samples, geo):
        o = stats[ev]
        o["n"] += 1
        if not g or g == "ERR":
            continue
        o["geo"] += 1
        o["counties"].add(g[2])
        hits = [d for d in by_county.get((g[0], g[1]), []) + by_county.get((g[0], "000"), [])
                if d["_b"] - timedelta(days=3) <= t <= d["_e"] + timedelta(days=14)]
        o["any"] += bool(hits)
        for k in {(d["declarationType"], d["disasterNumber"], d["state"], d["declarationTitle"].strip(),
                   d["incidentType"]) for d in hits}:
            o["m"][k] += 1

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["event_group", "images", "points_sampled", "points_geocoded", "points_matched_best",
                    "points_matched_any", "status", "fema_declarations"])
        for ev in sorted(events, key=lambda e: (-len(events[e]), e)):
            o = stats[ev]
            top = o["m"].most_common()
            best = top[0][1] if top else 0
            if o["geo"] and best == o["geo"]:
                status = "verified_single_declaration"
            elif o["geo"] and o["any"] == o["geo"]:
                status = "verified_multi_declaration"  # e.g. one storm declared separately per state
            else:
                status = "partial" if o["any"] else "no_match"
            w.writerow([ev, len(events[ev]), o["n"], o["geo"], best, o["any"], status,
                        " | ".join(f"{k[0]}-{k[1]} {k[2]} {k[3]} ({k[4]}) [{n}/{o['geo']}]" for k, n in top)])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
