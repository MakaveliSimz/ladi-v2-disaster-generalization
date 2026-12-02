"""Build verified event groups, leakage-safe fold blocks, and the 5-fold grouped CV assignment.

Inputs (both git-ignored, produced earlier):
  data/metadata/ladi_v2_exif_metadata.csv      (src/extract_exif_metadata.py)
  data/metadata/ladi_v2_labels/ladi_v2a_labels_{train,val}_resized.csv

Output:
  configs/event_group_assignments.csv

Procedure (see docs/event_group_verification.md for the evidence):
  1. Each development image starts in its source folder.
  2. Folders verified as one physical disaster are merged (EVENT_MERGES).
  3. Images in mixed folders (SPLIT_FOLDERS) are reassigned one by one: to an
     existing event if the image date is within that event's date window
     (+/- WINDOW_PAD_DAYS) and it lies within LINK_KM of that event's images;
     otherwise to a new event formed by single-linkage clustering of the
     leftover images (<= LINK_DAYS apart and <= LINK_KM apart).
  4. Fold blocks: event groups are linked when their date windows are within
     LINK_DAYS of each other AND their nearest images are within LINK_KM.
     Linked events always share a fold, so near-duplicate scenes from adjacent
     disasters cannot sit on both sides of a train/validation split.
  5. Fold blocks are assigned to K folds greedily: largest block first, each
     to the fold that least increases imbalance in image count and in v2a
     damage-label positives. Ties are broken by fold index, so the result is
     deterministic.

Test images are listed with their source folder as event group and fold
"test_holdout". Test labels are never read.
"""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXIF_CSV = ROOT / "data/metadata/ladi_v2_exif_metadata.csv"
LABEL_DIR = ROOT / "data/metadata/ladi_v2_labels"
OUT_CSV = ROOT / "configs/event_group_assignments.csv"

K = 5
LINK_DAYS = 7
LINK_KM = 300.0
WINDOW_PAD_DAYS = 3

DAMAGE_LABELS = [
    "buildings_affected_or_greater", "buildings_minor_or_greater", "debris_any",
    "flooding_any", "flooding_structures", "roads_damage", "trees_damage",
]

# Folders verified (EXIF dates + GPS) to be one physical disaster.
# Names are author-derived descriptions, not official labels.
EVENT_MERGES = {
    "3042": "2016-10_hurricane_matthew", "3043": "2016-10_hurricane_matthew",
    "3045": "2016-10_hurricane_matthew", "3047": "2016-10_hurricane_matthew",
    "9157": "2019-09_hurricane_dorian", "9160": "2019-09_hurricane_dorian",
    "9161": "2019-09_hurricane_dorian",
    "9132": "2019-05_arkansas_river_flooding", "9142": "2019-05_arkansas_river_flooding",
    "2016": "2015-12_midwest_flooding", "2019": "2015-12_midwest_flooding",
    "9117": "2019-03_missouri_river_flooding", "9120": "2019-03_missouri_river_flooding",
    "9222": "2022-06_montana_flooding", "CAP_-_MT_Floods_2022": "2022-06_montana_flooding",
    "9227": "2022-07_kentucky_flooding", "CAP_-_KY_Flooding_July_2022": "2022-07_kentucky_flooding",
    "9213": "2021-08_hurricane_ida",
    "CAP_-_Hur_Ian_Sept_2022": "2022-09_hurricane_ian",
    "CAP_-_TS_Fiona_Sept_2022": "2022-09_hurricane_fiona",
    "3033": "2016-08_louisiana_flooding",
    "3": "2016-03_gulf_states_flooding", "2025": "2016-03_gulf_states_flooding",
    "9189": "2021-02_louisiana_winter_storm",
}

# Folders whose images come from more than one disaster; reassigned per image.
SPLIT_FOLDERS = {"5", "STG_Test_10062022", "CAP_-_Testing", "2024"}

# Image clusters (formed in step 3) that FEMA declaration records place in the same
# disaster as an existing event (pre-training QC, docs/event_group_verification.md §8).
CLUSTER_ALIASES = {
    "2016-03_split_2024_30.4_-90.3": "2016-03_gulf_states_flooding",    # both LA DR-4263
    "2021-02_split_5_32.7_-93.7": "2021-02_louisiana_winter_storm",     # both LA DR-4590 / EM-3556
    "2018-09_split_5_32.6_-80.5": "folder_9096",                        # SC EM-3400 / DR-4394 (Florence)
}

# Columns written to the committed config. Location, time and source URL stay in
# the git-ignored EXIF metadata file (data minimisation).
OUTPUT_COLUMNS = ["image_id", "local_path", "split", "source_folder", "event_group",
                  "assignment_basis", "fold_block", "cv_fold"]


def km(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def min_km(pa: list[tuple[float, float]], pb: list[tuple[float, float]]) -> float:
    # de-duplicate coordinates rounded to ~1 km to keep this fast
    ua = {(round(p[0], 2), round(p[1], 2)) for p in pa}
    ub = {(round(p[0], 2), round(p[1], 2)) for p in pb}
    return min(km(a, b) for a in ua for b in ub)


def day_gap(a: tuple[datetime, datetime], b: tuple[datetime, datetime]) -> int:
    return max((b[0] - a[1]).days, (a[0] - b[1]).days, 0)


class DSU:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def main() -> None:
    rows = list(csv.DictReader(open(EXIF_CSV, newline="", encoding="utf-8")))
    dev = [r for r in rows if r["split"] in ("train", "val")]
    test = [r for r in rows if r["split"] == "test"]
    for r in dev:
        r["_t"] = datetime.fromisoformat(r["timestamp"])
        r["_p"] = (float(r["gps_lat"]), float(r["gps_lon"]))

    # 1-2. base events from folders (+ verified merges)
    for r in dev:
        f = r["source_folder"]
        r["event_group"] = "" if f in SPLIT_FOLDERS else EVENT_MERGES.get(f, f"folder_{f}")
        r["assignment_basis"] = (
            "" if f in SPLIT_FOLDERS
            else ("folder_merge" if f in EVENT_MERGES else "folder")
        )

    def event_index(rs):
        ev = defaultdict(list)
        for r in rs:
            if r["event_group"]:
                ev[r["event_group"]].append(r)
        return ev

    base = event_index(dev)
    windows = {e: (min(r["_t"] for r in v), max(r["_t"] for r in v)) for e, v in base.items()}
    points = {e: [r["_p"] for r in v] for e, v in base.items()}

    # 3. reassign images from mixed folders
    pad = timedelta(days=WINDOW_PAD_DAYS)
    leftovers = []
    for r in (r for r in dev if r["source_folder"] in SPLIT_FOLDERS):
        best = None
        for e, (t0, t1) in windows.items():
            if t0 - pad <= r["_t"] <= t1 + pad:
                d = min(km(r["_p"], p) for p in set(points[e]))
                if d <= LINK_KM and (best is None or d < best[1]):
                    best = (e, d)
        if best:
            r["event_group"], r["assignment_basis"] = best[0], "image_matched_to_event"
        else:
            leftovers.append(r)

    dsu = DSU(range(len(leftovers)))
    for i, a in enumerate(leftovers):
        for j in range(i + 1, len(leftovers)):
            b = leftovers[j]
            if abs((a["_t"] - b["_t"]).days) <= LINK_DAYS and km(a["_p"], b["_p"]) <= LINK_KM:
                dsu.union(i, j)
    clusters = defaultdict(list)
    for i, r in enumerate(leftovers):
        clusters[dsu.find(i)].append(r)
    for members in clusters.values():
        t0 = min(r["_t"] for r in members)
        lat = sum(r["_p"][0] for r in members) / len(members)
        lon = sum(r["_p"][1] for r in members) / len(members)
        folders = "+".join(sorted({r["source_folder"] for r in members}))
        name = f"{t0:%Y-%m}_split_{folders}_{lat:.1f}_{lon:.1f}"
        alias = CLUSTER_ALIASES.get(name)
        for r in members:
            if alias:
                r["event_group"], r["assignment_basis"] = alias, "image_cluster_merged_fema"
            else:
                r["event_group"], r["assignment_basis"] = name, "image_cluster_new_event"

    # 4. fold blocks
    ev = event_index(dev)
    names = sorted(ev)
    win = {e: (min(r["_t"] for r in ev[e]), max(r["_t"] for r in ev[e])) for e in names}
    pts = {e: [r["_p"] for r in ev[e]] for e in names}
    dsu = DSU(names)
    links = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if day_gap(win[a], win[b]) <= LINK_DAYS:
                d = min_km(pts[a], pts[b])
                if d <= LINK_KM:
                    dsu.union(a, b)
                    links.append((a, b, day_gap(win[a], win[b]), round(d)))
    block_members = defaultdict(list)
    for e in names:
        block_members[dsu.find(e)].append(e)
    block_id = {}
    for root, members in sorted(block_members.items(), key=lambda kv: (-sum(len(ev[m]) for m in kv[1]), kv[0])):
        bid = f"B{len(set(block_id.values())) + 1:02d}"
        for m in members:
            block_id[m] = bid

    # 5. greedy fold assignment balanced on size + damage positives
    labels = {}
    for split in ("train", "val"):
        with open(LABEL_DIR / f"ladi_v2a_labels_{split}_resized.csv", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                labels[row["local_path"]] = {l: int(row[l]) for l in DAMAGE_LABELS}
    blocks = defaultdict(list)
    for r in dev:
        r["fold_block"] = block_id[r["event_group"]]
        blocks[r["fold_block"]].append(r)
    total_n = len(dev)
    total_pos = Counter()
    for r in dev:
        total_pos.update(labels[r["local_path"]])

    def dev_cost(n, pos):
        c = (n / (total_n / K) - 1) ** 2
        c += sum((pos[l] / (total_pos[l] / K) - 1) ** 2 for l in DAMAGE_LABELS) / len(DAMAGE_LABELS)
        return c

    fold_n = [0] * K
    fold_pos = [Counter() for _ in range(K)]
    fold_of = {}
    for b, members in sorted(blocks.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        pos = Counter()
        for r in members:
            pos.update(labels[r["local_path"]])
        i = min(range(K), key=lambda i: (dev_cost(fold_n[i] + len(members), fold_pos[i] + pos)
                                         - dev_cost(fold_n[i], fold_pos[i]), i))
        fold_of[b] = i
        fold_n[i] += len(members)
        fold_pos[i] += pos

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(dev, key=lambda r: r["local_path"]):
            w.writerow({**r, "image_id": r["local_path"].split("images_resized/", 1)[-1],
                        "cv_fold": fold_of[r["fold_block"]]})
        for r in sorted(test, key=lambda r: r["local_path"]):
            w.writerow({**r, "image_id": r["local_path"].split("images_resized/", 1)[-1],
                        "event_group": f"test_{r['source_folder']}", "assignment_basis": "official_test_folder",
                        "fold_block": "", "cv_fold": "test_holdout"})

    # report
    print(f"development images: {len(dev)}  event groups: {len(ev)}  fold blocks: {len(blocks)}")
    print("\nreassigned images from mixed folders:")
    for f in sorted(SPLIT_FOLDERS):
        c = Counter(r["event_group"] for r in dev if r["source_folder"] == f)
        print(f"  {f}: " + "; ".join(f"{e} ({n})" for e, n in c.most_common()))
    print("\nfold-block links (event_a, event_b, day_gap, min_km):")
    for l in links:
        print("  ", l)
    print("\nmulti-event fold blocks:")
    for b in sorted(blocks):
        es = sorted({r["event_group"] for r in blocks[b]})
        if len(es) > 1:
            print(f"  {b} ({len(blocks[b])} imgs): {es}")
    print(f"\n{'fold':>4} {'images':>6} {'%':>5} {'blocks':>6} {'events':>6} " + " ".join(f"{l[:12]:>12}" for l in DAMAGE_LABELS))
    for i in range(K):
        nb = sum(1 for b in fold_of if fold_of[b] == i)
        ne = len({r["event_group"] for r in dev if fold_of[r["fold_block"]] == i})
        print(f"{i:>4} {fold_n[i]:>6} {100 * fold_n[i] / total_n:5.1f} {nb:>6} {ne:>6} "
              + " ".join(f"{fold_pos[i][l]:>12}" for l in DAMAGE_LABELS))
    print("min damage positives in any fold:", min(fold_pos[i][l] for i in range(K) for l in DAMAGE_LABELS))


if __name__ == "__main__":
    main()
