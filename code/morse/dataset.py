"""Assemble per-record feature files into memory-mappable arrays plus a window table."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import subject_of, WIN_SEC

SETS = ["bp", "conv", "sp", "opf", "opms", "mop", "mts"]
POSTICTAL_SEC = 60  # alarms this long after a seizure end are not counted as false alarms


def _rec_order(name: str):
    m = re.match(r"(?:chb\d+[a-z]?_|.*run-)(\d+)([a-z+]*)", name)
    return (int(m.group(1)), m.group(2)) if m else (0, name)


def assemble(feat_dir: Path, out_dir: Path, cases: list[str] | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for case_dir in sorted(p for p in feat_dir.iterdir() if p.is_dir()):
        if cases and case_dir.name not in cases:
            continue
        files += sorted(case_dir.glob("*.npz"), key=lambda p: _rec_order(p.stem))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    metas, blocks = [], {s: [] for s in SETS}
    sz_global = 0
    for rid, f in enumerate(files):
        z = np.load(f)
        n = len(z["label"])
        case = f.parent.name
        start = z["start_s"].astype(float)
        ovl = -np.ones(n, dtype=np.int32)
        post = np.zeros(n, dtype=bool)
        sid = -np.ones(n, dtype=np.int32)
        for k, (s, e) in enumerate(z["seizures"]):
            g = sz_global + k
            m = (start < e) & (start + WIN_SEC > s)
            ovl[m] = g
            sid[z["seizure_id"] == k] = g
            post |= (start >= e) & (start < e + POSTICTAL_SEC)
        sz_global += len(z["seizures"])
        metas.append(pd.DataFrame({
            "case": case, "subject": subject_of(case), "record": f.stem, "rid": rid,
            "w": np.arange(n), "start_s": start, "label": z["label"].astype(np.int8),
            "sid": sid, "ovl_sid": ovl, "postictal": post}))
        for s in SETS:
            blocks[s].append(z[s])
    meta = pd.concat(metas, ignore_index=True)
    # chronological position within each case (for the label-free calibration period)
    meta["case_pos"] = meta.groupby("case").cumcount()
    meta.to_parquet(out_dir / "meta.parquet")
    for s in SETS:
        np.save(out_dir / f"{s}.npy", np.concatenate(blocks[s]).astype(np.float32))
    seiz = meta[meta.ovl_sid >= 0].groupby("ovl_sid").agg(case=("case", "first"), record=("record", "first"))
    print(f"{len(files)} records, {len(meta)} windows, {meta.label.sum()} ictal windows, "
          f"{len(seiz)} seizures, {meta.case.nunique()} cases, {meta.subject.nunique()} subjects")
    return meta


def load(asm_dir: Path):
    meta = pd.read_parquet(asm_dir / "meta.parquet")
    feats = {s: np.load(asm_dir / f"{s}.npy", mmap_mode="r") for s in SETS}
    return meta, feats

