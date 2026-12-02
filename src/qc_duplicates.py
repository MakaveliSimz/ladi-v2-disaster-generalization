"""Duplicate and near-duplicate QC for the event-grouped CV assignment.

One streaming pass over ladi_v2_resized.tar.gz:
  * every labelled image (development AND test): SHA-256 of the file bytes
    (exact-duplicate check; test pixels are NOT decoded)
  * development images only: decoded at reduced size to compute two
    perceptual difference hashes (64-bit and 256-bit dHash)

Reports exact duplicates within/between development folds and the test split,
identifier overlaps (URL, file name, identical EXIF capture), and near-duplicate
pairs between development folds. Writes per-image hashes to a git-ignored CSV.

Usage:
    python -P src/qc_duplicates.py --archive data/raw/ladi_v2_resized.tar.gz \
        --assignments configs/event_group_assignments.csv \
        --exif data/metadata/ladi_v2_exif_metadata.csv \
        --out data/metadata/qc_image_hashes.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def dhash(img: Image.Image, size: int) -> int:
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def popcount_u64(x: np.ndarray) -> np.ndarray:
    return np.bitwise_count(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--assignments", type=Path, required=True)
    ap.add_argument("--exif", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--near-threshold", type=int, default=6, help="max Hamming distance on 64-bit dHash")
    a = ap.parse_args()

    asg = {r["local_path"]: r for r in csv.DictReader(open(a.assignments, newline="", encoding="utf-8"))}
    exif = {r["local_path"]: r for r in csv.DictReader(open(a.exif, newline="", encoding="utf-8"))}

    sha, h64, h256 = {}, {}, {}
    with tarfile.open(a.archive, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile() or m.name not in asg:
                continue
            data = tar.extractfile(m).read()
            sha[m.name] = hashlib.sha256(data).hexdigest()
            if asg[m.name]["split"] in ("train", "val"):
                im = Image.open(io.BytesIO(data))
                im.draft("RGB", (128, 128))  # fast reduced-size JPEG decode
                h64[m.name] = dhash(im, 8)
                h256[m.name] = dhash(im, 16)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["local_path", "split", "cv_fold", "sha256", "dhash64", "dhash256"])
        for lp in sorted(sha):
            r = asg[lp]
            w.writerow([lp, r["split"], r["cv_fold"], sha[lp],
                        f"{h64[lp]:016x}" if lp in h64 else "", f"{h256[lp]:064x}" if lp in h256 else ""])

    unit = lambda lp: "test" if asg[lp]["split"] == "test" else f"fold{asg[lp]['cv_fold']}"
    print(f"hashed files: {len(sha)} (dev {len(h64)} perceptual)  missing: {len(asg) - len(sha)}")

    # exact duplicates
    groups = defaultdict(list)
    for lp, h in sha.items():
        groups[h].append(lp)
    dups = [g for g in groups.values() if len(g) > 1]
    kinds = Counter()
    for g in dups:
        us = {unit(lp) for lp in g}
        kinds["dev-test" if "test" in us and len(us) > 1 else "test-only" if us == {"test"}
              else "cross-fold" if len(us) > 1 else "within-fold"] += 1
    print(f"exact-duplicate groups (identical bytes): {len(dups)}  by type: {dict(kinds)}")
    for g in dups[:10]:
        print("   ", [(unit(lp), asg[lp]["event_group"], lp.split("images_resized/")[-1]) for lp in g])

    # identifier overlaps
    for name, key in (("URL", lambda lp: asg[lp]["url"]),
                      ("file name", lambda lp: lp.rsplit("/", 1)[-1].lower()),
                      ("EXIF capture (timestamp+lat+lon)",
                       lambda lp: (exif[lp]["timestamp"], exif[lp]["gps_lat"], exif[lp]["gps_lon"]))):
        idx = defaultdict(set)
        for lp in asg:
            idx[key(lp)].add(lp)
        multi = [v for v in idx.values() if len(v) > 1]
        cross = [v for v in multi if len({unit(lp) for lp in v}) > 1]
        print(f"{name}: shared by >1 image: {len(multi)} groups; spanning >1 fold/test: {len(cross)}")
        for v in cross[:5]:
            print("   ", sorted((unit(lp), lp.split("images_resized/")[-1]) for lp in v))

    # near duplicates among development images
    lps = sorted(h64)
    H = np.array([h64[lp] for lp in lps], dtype=np.uint64)
    folds = np.array([int(asg[lp]["cv_fold"]) for lp in lps])
    ev = [asg[lp]["event_group"] for lp in lps]
    pairs = []
    for i in range(len(lps)):
        d = popcount_u64(H[i + 1:] ^ H[i])
        for j in np.nonzero(d <= a.near_threshold)[0] + i + 1:
            d256 = bin(h256[lps[i]] ^ h256[lps[j]]).count("1")
            pairs.append((int(d[j - i - 1]), d256, i, int(j)))
    within_fold = [p for p in pairs if folds[p[2]] == folds[p[3]]]
    cross_fold = [p for p in pairs if folds[p[2]] != folds[p[3]]]
    print(f"\nnear-duplicate candidate pairs (dHash64 <= {a.near_threshold}): {len(pairs)}  "
          f"within fold: {len(within_fold)}  ACROSS folds: {len(cross_fold)}")
    same_event = sum(ev[p[2]] == ev[p[3]] for p in within_fold)
    print(f"  within-fold pairs from the same event: {same_event}")
    for p in sorted(cross_fold)[:40]:
        i, j = p[2], p[3]
        print(f"  d64={p[0]:2d} d256={p[1]:3d}  fold{folds[i]} {ev[i]} :: {lps[i].split('images_resized/')[-1]}"
              f"  <->  fold{folds[j]} {ev[j]} :: {lps[j].split('images_resized/')[-1]}")
    # distribution of 256-bit distances for cross-fold candidates
    if cross_fold:
        print("  cross-fold d256 values:", sorted(p[1] for p in cross_fold))


if __name__ == "__main__":
    main()
