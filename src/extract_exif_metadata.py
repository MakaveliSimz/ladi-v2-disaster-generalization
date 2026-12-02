"""Extract EXIF timestamp and GPS metadata from the official LADI v2 resized archive.

Streams ``ladi_v2_resized.tar.gz`` and parses the EXIF header of each JPEG in
memory. No image is written to disk and no pixel data is decoded. Only the
standard library is used.

Usage:
    python src/extract_exif_metadata.py \
        --archive data/raw/ladi_v2_resized.tar.gz \
        --labels-dir data/metadata/ladi_v2_labels \
        --out data/metadata/ladi_v2_exif_metadata.csv

Output: one row per unique labelled image (test deduplicated by URL), with
split, URL, local path, source folder, and the EXIF fields. Labels are not
copied into the output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import struct
import sys
import tarfile
from datetime import datetime
from pathlib import Path

URL_PREFIX = "https://fema-cap-imagery.s3.amazonaws.com/Images/"
SPLITS = ("train", "val", "test")

# EXIF tag ids
TAG_DATETIME = 0x0132
TAG_EXIF_IFD = 0x8769
TAG_GPS_IFD = 0x8825
TAG_DT_ORIGINAL = 0x9003
TAG_DT_DIGITIZED = 0x9004
GPS_LAT_REF, GPS_LAT, GPS_LON_REF, GPS_LON, GPS_ALT_REF, GPS_ALT = 1, 2, 3, 4, 5, 6
GPS_TIME, GPS_DATE = 7, 29

TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}


def _find_tiff(jpeg: bytes) -> bytes | None:
    """Return the TIFF block of the first APP1 Exif segment, or None."""
    if jpeg[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 4 <= len(jpeg):
        if jpeg[i] != 0xFF:
            return None
        marker = jpeg[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker in (0xDA, 0xD9):  # start of scan / end of image
            return None
        (length,) = struct.unpack(">H", jpeg[i + 2:i + 4])
        if marker == 0xE1 and jpeg[i + 4:i + 10] == b"Exif\x00\x00":
            return jpeg[i + 10:i + 2 + length]
        i += 2 + length
    return None


def _read_ifd(t: bytes, off: int, e: str) -> dict[int, object]:
    """Read one IFD into {tag: value}. Values are decoded for types 2,3,4,5,10."""
    out: dict[int, object] = {}
    if off <= 0 or off + 2 > len(t):
        return out
    (n,) = struct.unpack(e + "H", t[off:off + 2])
    for k in range(n):
        p = off + 2 + 12 * k
        if p + 12 > len(t):
            break
        tag, typ, cnt = struct.unpack(e + "HHI", t[p:p + 8])
        size = TYPE_SIZES.get(typ, 0) * cnt
        if size == 0:
            continue
        if size <= 4:
            raw = t[p + 8:p + 8 + size]
        else:
            (vo,) = struct.unpack(e + "I", t[p + 8:p + 12])
            raw = t[vo:vo + size]
            if len(raw) < size:
                continue
        try:
            if typ == 2:
                out[tag] = raw.split(b"\x00", 1)[0].decode("ascii", "replace").strip()
            elif typ == 3:
                out[tag] = struct.unpack(e + "H" * cnt, raw)
            elif typ == 4:
                out[tag] = struct.unpack(e + "I" * cnt, raw)
            elif typ in (5, 10):
                fmt = "I" if typ == 5 else "i"
                nums = struct.unpack(e + fmt * (2 * cnt), raw)
                out[tag] = tuple(
                    (nums[2 * j] / nums[2 * j + 1]) if nums[2 * j + 1] else None
                    for j in range(cnt)
                )
            elif typ == 1:
                out[tag] = tuple(raw)
        except struct.error:
            continue
    return out


def _dms(v) -> float | None:
    if not isinstance(v, tuple) or len(v) < 3 or any(x is None for x in v[:3]):
        return None
    return v[0] + v[1] / 60.0 + v[2] / 3600.0


def _valid_ts(s: str | None) -> str | None:
    """Return ISO timestamp if s is a plausible EXIF datetime (2000-2024), else None."""
    if not s:
        return None
    try:
        d = datetime.strptime(s.strip()[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if not (2000 <= d.year <= 2024):
        return None
    return d.isoformat(sep=" ")


def parse_exif(jpeg: bytes) -> dict[str, object]:
    rec: dict[str, object] = {
        "exif_present": False, "timestamp": "", "timestamp_source": "",
        "timestamp_raw": "", "gps_lat": "", "gps_lon": "", "gps_alt": "",
        "gps_date": "", "valid_timestamp": False, "valid_gps": False,
    }
    t = _find_tiff(jpeg)
    if not t or len(t) < 8:
        return rec
    e = "<" if t[:2] == b"II" else ">"
    try:
        (ifd0_off,) = struct.unpack(e + "I", t[4:8])
    except struct.error:
        return rec
    rec["exif_present"] = True
    ifd0 = _read_ifd(t, ifd0_off, e)
    exif = _read_ifd(t, ifd0[TAG_EXIF_IFD][0], e) if TAG_EXIF_IFD in ifd0 else {}
    gps = _read_ifd(t, ifd0[TAG_GPS_IFD][0], e) if TAG_GPS_IFD in ifd0 else {}

    for src, tag, d in (("DateTimeOriginal", TAG_DT_ORIGINAL, exif),
                        ("DateTimeDigitized", TAG_DT_DIGITIZED, exif),
                        ("DateTime", TAG_DATETIME, ifd0)):
        raw = d.get(tag)
        if isinstance(raw, str) and raw:
            if not rec["timestamp_raw"]:
                rec["timestamp_raw"] = raw
            iso = _valid_ts(raw)
            if iso:
                rec.update(timestamp=iso, timestamp_source=src, valid_timestamp=True)
                break

    lat, lon = _dms(gps.get(GPS_LAT)), _dms(gps.get(GPS_LON))
    if lat is not None and lon is not None:
        if str(gps.get(GPS_LAT_REF, "N")).upper().startswith("S"):
            lat = -lat
        if str(gps.get(GPS_LON_REF, "E")).upper().startswith("W"):
            lon = -lon
        rec["gps_lat"], rec["gps_lon"] = round(lat, 7), round(lon, 7)
        if -90 <= lat <= 90 and -180 <= lon <= 180 and not (abs(lat) < 1e-6 and abs(lon) < 1e-6):
            rec["valid_gps"] = True
    alt = gps.get(GPS_ALT)
    if isinstance(alt, tuple) and alt and alt[0] is not None:
        ref = gps.get(GPS_ALT_REF, (0,))
        rec["gps_alt"] = round(-alt[0] if ref and ref[0] == 1 else alt[0], 2)
    if isinstance(gps.get(GPS_DATE), str):
        rec["gps_date"] = gps[GPS_DATE]
    return rec


def load_index(labels_dir: Path) -> dict[str, dict[str, str]]:
    """Map archive local_path -> {split, url, source_folder} from the resized v2a CSVs."""
    idx: dict[str, dict[str, str]] = {}
    for split in SPLITS:
        f = labels_dir / f"ladi_v2a_labels_{split}_resized.csv"
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                lp, url = row["local_path"], row["url"]
                if lp in idx:  # duplicate test rows: identical, keep first
                    continue
                folder = url[len(URL_PREFIX):].split("/")[0] if url.startswith(URL_PREFIX) else ""
                idx[lp] = {"split": split, "url": url, "source_folder": folder}
    return idx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", required=True, type=Path)
    ap.add_argument("--labels-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    idx = load_index(a.labels_dir)
    found: dict[str, dict[str, object]] = {}
    unlabelled = csv_checked = csv_mismatch = n_members = 0

    with tarfile.open(a.archive, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            n_members += 1
            name = m.name
            fh = tar.extractfile(m)
            if fh is None:
                continue
            if name.startswith("v2/") and name.endswith(".csv"):
                local = a.labels_dir / Path(name).name
                if local.exists():
                    csv_checked += 1
                    same = hashlib.sha256(fh.read()).digest() == hashlib.sha256(local.read_bytes()).digest()
                    csv_mismatch += not same
                    print(f"label CSV {Path(name).name}: {'identical' if same else 'DIFFERS'} to local copy", file=sys.stderr)
                continue
            if name not in idx:
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    unlabelled += 1
                continue
            # EXIF lives in the first segments; 256 KB covers APP1 (max 64 KB) with margin.
            found[name] = parse_exif(fh.read(262144))
            if len(found) % 1000 == 0:
                print(f"  parsed {len(found)} images", file=sys.stderr)

    cols = ["split", "url", "local_path", "source_folder", "in_archive", "exif_present",
            "timestamp", "timestamp_source", "timestamp_raw", "valid_timestamp",
            "gps_lat", "gps_lon", "gps_alt", "gps_date", "valid_gps"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=cols)
        w.writeheader()
        for lp, meta in idx.items():
            rec = found.get(lp)
            row = {"local_path": lp, **meta, "in_archive": rec is not None}
            row.update(rec or {"exif_present": False, "valid_timestamp": False, "valid_gps": False})
            w.writerow(row)

    print(f"archive file members: {n_members}", file=sys.stderr)
    print(f"labelled images: {len(idx)}  found in archive: {len(found)}  missing: {len(idx) - len(found)}", file=sys.stderr)
    print(f"unlabelled image files in archive: {unlabelled}", file=sys.stderr)
    print(f"label CSVs compared: {csv_checked}  differing: {csv_mismatch}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
