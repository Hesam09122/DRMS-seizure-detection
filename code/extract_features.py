"""Extract all feature sets for every CHB-MIT record (one .npz per record).

Usage: python extract_features.py --raw ../data/raw --out ../data/features [--cases chb01 chb02] [--jobs 3]
Records whose download is incomplete are skipped and can be processed on a later run.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from morse.data import list_records, load_record, preprocess, window_labels, SUBJECT_OF_CASE
from morse.features import extract_all


def expected_sizes(raw: Path):
    sizes = {}
    with open(raw / "_manifest.csv") as f:
        for row in csv.DictReader(f):
            sizes[row["Key"].split("1.0.0/")[-1].replace("/", "\\")] = int(row["Size"])
    return sizes


def process(rec, out_dir: Path):
    dst = out_dir / rec.case / f"{rec.name}.npz"
    if dst.exists():
        return rec.name, "exists"
    t0 = time.time()
    try:
        x = load_record(rec.path)
    except Exception as e:  # unreadable file
        return rec.name, f"error:{e}"
    if x is None:
        return rec.name, "excluded:montage"
    x = preprocess(x)
    feats = extract_all(x)
    nw = feats["bp"].shape[0]
    lab, sid, start = window_labels(nw, rec.seizures)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, label=lab, seizure_id=sid, start_s=start,
             seizures=np.array(rec.seizures, dtype=np.float64).reshape(-1, 2), **feats)
    tmp.replace(dst)
    return rec.name, f"ok {nw} windows {time.time() - t0:.1f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    recs = [r for r in list_records(a.raw) if not a.cases or r.case in a.cases]
    if (a.raw / "_manifest.csv").exists():  # PhysioNet layout: only fully downloaded files
        sizes = expected_sizes(a.raw)
        ready = [r for r in recs if r.path.stat().st_size == sizes.get(f"{r.case}\\{r.path.name}", -1)]
    else:  # BIDS copy: files appear atomically after extraction
        ready = recs
    print(f"{len(ready)}/{len(recs)} records fully downloaded", flush=True)
    res = Parallel(n_jobs=a.jobs, verbose=0)(delayed(process)(r, a.out) for r in ready)
    log = a.out / "extraction_log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["record", "status"])
        for name, status in res:
            if status != "exists":
                w.writerow([name, status])
                print(name, status, flush=True)


if __name__ == "__main__":
    main()
