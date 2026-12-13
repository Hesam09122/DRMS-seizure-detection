"""Fetch individual members of BIDS_CHB-MIT.zip from Zenodo with HTTP range requests.

Used because the sequential download became very slow. Order: all events.tsv/json first,
then for each case its first recording (calibration period), then every recording that
contains a seizure, then the remaining recordings round-robin across cases.
Usage: python fetch_members.py --parts ../data/zenodo --out ../data/bids [--workers 3]
"""
import argparse
import io
import struct
import subprocess
import tempfile
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from unzip_partial import URL, SIZE, TAIL, PartsFile, available

NO_PARTS = False


def fetch(zi, out: Path, parts: Path):
    dst = out / zi.filename
    if dst.exists() and dst.stat().st_size == zi.file_size:
        return "have"
    # skip if the sequential download already holds it (unzip_partial will extract it)
    if not NO_PARTS and available(parts, zi.header_offset, min(SIZE, zi.header_offset + 30 + len(zi.filename) + 1024 + zi.compress_size)):
        return "in-parts"
    a = zi.header_offset
    b = min(SIZE - 1, a + 30 + len(zi.filename.encode()) + 512 + zi.compress_size)
    with tempfile.TemporaryDirectory() as td:
        tmpf = Path(td) / "m.bin"
        for _ in range(20):
            r = subprocess.run(["curl.exe", "-s", "-L", "--connect-timeout", "30", "--speed-limit", "20000",
                                "--speed-time", "60", "-r", f"{a}-{b}", URL, "-o", str(tmpf)])
            if r.returncode == 0 and tmpf.exists() and tmpf.stat().st_size == b - a + 1:
                break
        else:
            return "failed"
        raw = tmpf.read_bytes()
    sig, _, _, method, _, _, crc, csize, usize, nlen, xlen = struct.unpack("<IHHHHHIIIHH", raw[:30])
    assert sig == 0x04034B50, "bad local header"
    data = raw[30 + nlen + xlen: 30 + nlen + xlen + zi.compress_size]
    if zi.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(data)
    if zlib.crc32(data) & 0xFFFFFFFF != zi.CRC:
        return "crc-error"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dst)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-parts", action="store_true", help="fetch even if the sequential parts seem to hold it")
    a = ap.parse_args()
    global NO_PARTS
    NO_PARTS = a.no_parts
    pf = PartsFile(a.parts, (a.parts / "_tail.bin").read_bytes())
    z = zipfile.ZipFile(io.BufferedReader(pf, 1 << 20))
    infos = [zi for zi in z.infolist() if not zi.is_dir()]
    small = [zi for zi in infos if not zi.filename.endswith(".edf")]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda zi: fetch(zi, a.out, a.parts), small))
    print("metadata:", {k: res.count(k) for k in set(res)}, flush=True)
    edfs = [zi for zi in infos if zi.filename.endswith(".edf")]
    by_case = defaultdict(list)
    for zi in sorted(edfs, key=lambda zi: zi.filename):
        p = Path(zi.filename)
        by_case[(p.parts[-4], p.parts[-3])].append(zi)

    def has_sz(zi):
        ev = a.out / zi.filename.replace("_eeg.edf", "_events.tsv")
        return ev.exists() and "\tsz" in ev.read_text()

    first = [v[0] for v in by_case.values()]
    sz = [zi for v in by_case.values() for zi in v[1:] if has_sz(zi)]
    rest_lists = [[zi for zi in v[1:] if not has_sz(zi)] for v in by_case.values()]
    rest = [l[i] for i in range(max(map(len, rest_lists))) for l in rest_lists if i < len(l)]
    order = first + sz + rest
    print(f"{len(first)} first-runs, {len(sz)} seizure runs, {len(rest)} other runs", flush=True)
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for zi, r in zip(order, ex.map(lambda zi: fetch(zi, a.out, a.parts), order)):
            done += 1
            if r not in ("have", "in-parts"):
                print(f"{done}/{len(order)} {Path(zi.filename).name} {r}", flush=True)


if __name__ == "__main__":
    main()
