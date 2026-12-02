"""Download and verify the official LADI v2 resized JPEG archive (standard library only).

Source: MIT Lincoln Laboratory, https://ladi.s3.amazonaws.com/ladi_v2_resized.tar.gz
See docs/data_acquisition.md.

Behaviour
- If the destination already exists and matches the recorded size and SHA-256,
  it reports it as valid and downloads nothing.
- If the destination exists but fails verification, it stops with an error.
  It never overwrites an existing archive; move the bad file aside yourself.
- Downloads go to <destination>.part. An interrupted download resumes from that
  file using an HTTP Range request. The .part file is renamed to the destination
  only after its size and SHA-256 both verify.
- Nothing is extracted.

Usage
  python src/download_ladi_v2.py                      # download (or confirm) data/raw/ladi_v2_resized.tar.gz
  python src/download_ladi_v2.py --verify-only        # verify an existing archive, never download
  python src/download_ladi_v2.py --dest D:/data/ladi_v2_resized.tar.gz
Exit code: 0 = archive present and valid, 1 = verification or download failure.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://ladi.s3.amazonaws.com/ladi_v2_resized.tar.gz"
EXPECTED_SIZE = 3_486_931_242
EXPECTED_SHA256 = "c553c444680c871b31100abe733bc057d6c84c1944684906a5813a6faa40321f"
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "ladi_v2_resized.tar.gz"
USER_AGENT = "ladi-v2-download/1.0 (python-urllib)"
CHUNK = 8 << 20


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path) -> tuple[bool, str]:
    size = path.stat().st_size
    if size != EXPECTED_SIZE:
        return False, f"size {size:,} bytes, expected {EXPECTED_SIZE:,}"
    print(f"  size OK ({size:,} bytes); computing SHA-256 ...", flush=True)
    digest = sha256_of(path)
    if digest != EXPECTED_SHA256:
        return False, f"SHA-256 {digest}, expected {EXPECTED_SHA256}"
    return True, f"size {size:,} bytes, SHA-256 {digest}"


def fetch(part: Path, retries: int = 5) -> None:
    """Download URL into `part`, resuming from its current length; retries on network errors."""
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == EXPECTED_SIZE:
            return
        if have > EXPECTED_SIZE:
            raise RuntimeError(f"{part} is larger than the expected archive ({have:,} bytes); delete it and retry")
        req = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:
                    raise RuntimeError("server ignored the Range request; delete the .part file to restart")
                mode = "ab" if have else "wb"
                done, t0, last = have, time.time(), 0.0
                with open(part, mode) as f:
                    while chunk := resp.read(CHUNK):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 5:
                            rate = (done - have) / max(1e-9, time.time() - t0) / 1e6
                            print(f"  {done / 1e9:.2f} / {EXPECTED_SIZE / 1e9:.2f} GB  ({rate:.1f} MB/s)", flush=True)
                            last = time.time()
            if part.stat().st_size == EXPECTED_SIZE:
                return
            print(f"  connection ended early at {part.stat().st_size:,} bytes; resuming", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f"  attempt {attempt}/{retries} failed: {e}; resuming in {5 * attempt}s", flush=True)
            time.sleep(5 * attempt)
    raise RuntimeError(f"download incomplete after {retries} attempts; re-run to resume from {part}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--verify-only", action="store_true", help="verify an existing archive; never download")
    args = ap.parse_args()
    dest = args.dest.resolve()

    if dest.exists():
        print(f"Archive exists: {dest}")
        ok, msg = verify(dest)
        if ok:
            print(f"VALID: {msg}. Nothing to download.")
            return 0
        print(f"ERROR: existing archive FAILED verification ({msg}).\n"
              f"It was not modified. Move or delete it yourself, then re-run to download a fresh copy.",
              file=sys.stderr)
        return 1
    if args.verify_only:
        print(f"ERROR: {dest} does not exist", file=sys.stderr)
        return 1

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"Downloading {URL}\n  -> {part}" + (f" (resuming at {part.stat().st_size:,} bytes)" if part.exists() else ""))
    try:
        fetch(part)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    ok, msg = verify(part)
    if not ok:
        print(f"ERROR: downloaded file FAILED verification ({msg}). Kept as {part} for inspection.", file=sys.stderr)
        return 1
    os.replace(part, dest)
    print(f"VALID: {msg}\nSaved: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
