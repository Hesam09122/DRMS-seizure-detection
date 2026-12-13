"""Check every feature file's seizure annotations against the events.tsv on disk; delete
mismatching feature files so that extract_features.py recomputes them (an EDF can be unpacked
before its events.tsv arrives during the incremental download)."""
import sys
from pathlib import Path

import numpy as np

from morse.data import list_records

raw, feat = Path(sys.argv[1]), Path(sys.argv[2])
bad = missing = ok = 0
for r in list_records(raw):
    f = feat / r.case / f"{r.name}.npz"
    ev = r.path.with_name(r.path.name.replace("_eeg.edf", "_events.tsv"))
    if not ev.exists():
        missing += 1
        print("no events.tsv:", r.name)
        continue
    if not f.exists():
        continue
    s = np.load(f)["seizures"].reshape(-1, 2)
    want = np.array(r.seizures, dtype=float).reshape(-1, 2)
    if s.shape != want.shape or not np.allclose(s, want):
        bad += 1
        print("mismatch:", r.name, s.tolist(), want.tolist())
        f.unlink()
    else:
        ok += 1
print(f"ok {ok}, mismatched (deleted) {bad}, events.tsv missing {missing}")
