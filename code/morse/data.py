"""CHB-MIT record handling: annotations, channel selection, preprocessing, windowing.

All feature sets are computed from exactly the same preprocessed signal.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

FS = 256  # Hz, all CHB-MIT records
WIN_SEC = 4  # non-overlapping analysis windows
WIN = FS * WIN_SEC

# 18 bipolar (double-banana) derivations present in (almost) every record
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",      # left temporal chain
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",      # left parasagittal chain
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",      # right parasagittal chain
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",      # right temporal chain
    "FZ-CZ", "CZ-PZ",                         # midline
]
REGIONS = {  # scalp regions (channel indices) used by the Markov-state block
    "LT": [0, 1, 2, 3], "LP": [4, 5, 6, 7], "RP": [8, 9, 10, 11],
    "RT": [12, 13, 14, 15], "MID": [16, 17],
}

# chb21 is the same patient as chb01, recorded 1.5 years later: they form one group.
SUBJECT_OF_CASE = {f"chb{i:02d}": f"chb{i:02d}" for i in range(1, 25)}
SUBJECT_OF_CASE["chb21"] = "chb01"


@dataclass
class Record:
    case: str
    name: str            # e.g. chb01_03
    path: Path
    seizures: list = field(default_factory=list)  # [(start_s, end_s), ...]


def parse_summary(case_dir: Path) -> dict[str, list[tuple[int, int]]]:
    """Return {record_name: [(start_s, end_s), ...]} from chbXX-summary.txt."""
    txt = (case_dir / f"{case_dir.name}-summary.txt").read_text(errors="replace")
    out: dict[str, list] = {}
    cur = None
    starts: list[int] = []
    for line in txt.splitlines():
        m = re.match(r"\s*File Name:\s*(\S+)\.edf", line)
        if m:
            cur = m.group(1)
            out[cur] = []
            starts = []
            continue
        if cur is None:
            continue
        m = re.match(r"\s*Seizure(?:\s*\d+)?\s*Start Time:\s*(\d+)\s*seconds", line)
        if m:
            starts.append(int(m.group(1)))
            continue
        m = re.match(r"\s*Seizure(?:\s*\d+)?\s*End Time:\s*(\d+)\s*seconds", line)
        if m:
            out[cur].append((starts.pop(0), int(m.group(1))))
    return out


def subject_of(case: str) -> str:
    """'chb21' -> 'chb01'; BIDS 'sub-01_ses-02' -> 'sub-01'."""
    if case.startswith("sub-"):
        return case.split("_")[0]
    return SUBJECT_OF_CASE[case]


def parse_events_tsv(path: Path) -> list[tuple[float, float]]:
    import pandas as pd
    ev = pd.read_csv(path, sep="\t")
    ev = ev[ev["eventType"].astype(str).str.lower().str.startswith("sz")]
    return [(float(o), float(o) + float(d)) for o, d in zip(ev["onset"], ev["duration"])]


def list_records(raw_dir: Path) -> list[Record]:
    """Supports the original PhysioNet layout (chbXX/chbXX_NN.edf + summary) and the BIDS
    version (sub-XX/ses-YY/eeg/*_eeg.edf + *_events.tsv; chb21 = sub-01/ses-02)."""
    bids = sorted(raw_dir.glob("sub-*/ses-*/eeg/*_eeg.edf"))
    if bids:
        recs = []
        for edf in bids:
            sub, ses = edf.parts[-4], edf.parts[-3]
            ev = edf.with_name(edf.name.replace("_eeg.edf", "_events.tsv"))
            recs.append(Record(f"{sub}_{ses}", edf.stem.replace("_eeg", ""), edf,
                               parse_events_tsv(ev) if ev.exists() else []))
        return recs
    recs = []
    for case_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.startswith("chb")):
        ann = parse_summary(case_dir)
        for edf in sorted(case_dir.glob("*.edf")):
            name = edf.stem
            recs.append(Record(case_dir.name, name, edf, ann.get(name, [])))
    return recs


def load_record(path: Path) -> np.ndarray | None:
    """Load the 18 standard derivations (in microvolts). Returns None if any is missing."""
    import mne
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    # old 10-20 names used in a few records (e.g. chb12_27-29): T3=T7, T5=P7, T4=T8, T6=P8
    old = {"T3": "T7", "T5": "P7", "T4": "T8", "T6": "P8"}
    labels = ["-".join(old.get(e, e) for e in c.upper().split("-")) for c in raw.ch_names]
    idx = []
    for ch in CHANNELS:
        cand = [i for i, l in enumerate(labels) if l == ch or l == ch + "-0"]
        if not cand:
            return None
        idx.append(cand[0])
    if abs(raw.info["sfreq"] - FS) > 1e-6:
        return None
    x = raw.get_data(picks=idx) * 1e6
    return x.astype(np.float64)


_SOS_BP = signal.butter(4, [0.5, 45.0], btype="bandpass", fs=FS, output="sos")


def preprocess(x: np.ndarray) -> np.ndarray:
    """Common preprocessing for every method: zero-phase 0.5-45 Hz Butterworth band-pass
    (removes 60 Hz mains and DC)."""
    return signal.sosfiltfilt(_SOS_BP, x, axis=-1)


def window_labels(n_windows: int, seizures: list[tuple[int, int]]):
    """Label a window ictal if its centre lies inside an annotated seizure.
    Returns (labels, seizure_index or -1, start_seconds)."""
    starts = np.arange(n_windows) * WIN_SEC
    centre = starts + WIN_SEC / 2
    lab = np.zeros(n_windows, dtype=np.int8)
    sid = -np.ones(n_windows, dtype=np.int16)
    for k, (s, e) in enumerate(seizures):
        m = (centre >= s) & (centre < e)
        lab[m] = 1
        sid[m] = k
    return lab, sid, starts
