"""Build the resized image cache for DEVELOPMENT images only (official train + val).

Streams the official archive once. For every image whose frozen assignment row
has split train/val, it decodes the JPEG (using reduced-size JPEG decoding),
resizes so the SHORTER side is CACHE_SHORT_SIDE px (aspect ratio kept), and
writes it under data/cache/dev_short<N>/<image_id>.

Test images (cv_fold == test_holdout) are skipped WITHOUT being read: the
training pipeline therefore has no test image files on disk to reach.
Unreadable images are logged in the manifest, never silently dropped
(methodology §3).

Usage:
    .venv/Scripts/python -P src/prepare_dev_cache.py --archive data/raw/ladi_v2_resized.tar.gz
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import tarfile
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladi import config as C  # noqa: E402
from ladi.integrity import verify_assignment_hash  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--quality", type=int, default=95)
    a = ap.parse_args()

    verify_assignment_hash()
    rows = list(csv.DictReader(open(C.ASSIGNMENTS_CSV, newline="", encoding="utf-8")))
    dev = {r["local_path"]: r for r in rows if r["split"] in C.DEV_SPLITS}
    test_paths = {r["local_path"] for r in rows if r["split"] not in C.DEV_SPLITS}
    assert all(r["cv_fold"] in {str(k) for k in range(C.N_FOLDS)} for r in dev.values())
    assert not (set(dev) & test_paths)

    out_dir = C.DEV_CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    t0 = time.time()
    with tarfile.open(a.archive, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile() or m.name not in dev:
                continue  # test images and CSVs are never extracted
            r = dev[m.name]
            rec = {"image_id": r["image_id"], "split": r["split"], "cv_fold": r["cv_fold"],
                   "src_sha256": "", "orig_w": "", "orig_h": "", "cache_w": "", "cache_h": "",
                   "status": "ok", "error": ""}
            try:
                data = tar.extractfile(m).read()
                rec["src_sha256"] = hashlib.sha256(data).hexdigest()
                im = Image.open(io.BytesIO(data))
                rec["orig_w"], rec["orig_h"] = im.size
                s = C.CACHE_SHORT_SIDE / min(im.size)
                target = (max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s)))
                im.draft("RGB", (target[0] * 2, target[1] * 2))  # fast DCT downscale, still >= 2x target
                im = im.convert("RGB").resize(target, Image.Resampling.LANCZOS)
                dst = out_dir / r["image_id"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.save(dst, format="JPEG", quality=a.quality, optimize=True)
                rec["cache_w"], rec["cache_h"] = im.size
            except Exception as e:  # logged, not dropped silently
                rec["status"], rec["error"] = "unreadable", repr(e)[:300]
            manifest.append(rec)
            if len(manifest) % 1000 == 0:
                print(f"  cached {len(manifest)} / {len(dev)}  ({time.time() - t0:.0f}s)", file=sys.stderr)

    missing = set(r["image_id"] for r in dev.values()) - {m["image_id"] for m in manifest}
    for image_id in sorted(missing):
        manifest.append({"image_id": image_id, "status": "missing_from_archive"})
    with open(C.DEV_CACHE_MANIFEST, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=["image_id", "split", "cv_fold", "src_sha256", "orig_w", "orig_h",
                                           "cache_w", "cache_h", "status", "error"])
        w.writeheader()
        w.writerows(sorted(manifest, key=lambda d: d["image_id"]))
    bad = [m for m in manifest if m.get("status") != "ok"]
    print(f"dev images cached: {len(manifest) - len(bad)} / {len(dev)}; problems: {len(bad)}; "
          f"time {time.time() - t0:.0f}s; dir {out_dir}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
