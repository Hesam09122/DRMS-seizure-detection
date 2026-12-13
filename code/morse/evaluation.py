"""Nested leave-one-subject-out evaluation.

Outer loop: one subject held out (chb01 and chb21 are one subject). Everything that is
fitted (scaler, classifier, regularisation strength C, decision thresholds) is fitted on
the training subjects only. C and the thresholds are chosen by an inner subject-grouped
4-fold CV on the training subjects. The held-out subject is scored on ALL of its windows
(continuous recordings, natural class imbalance).

Per-subject alignment (optional) is label-free: each case is robustly standardised with
the median and IQR of its own first 60 minutes of recording, a calibration period that a
deployed system would also have.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10: C -> alpha rename
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import WIN_SEC

SEED = 0
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
N_INTERICTAL_PER_CASE = 1500
CALIB_WINDOWS = 900          # 60 min of 4-s windows
SMOOTH = 3                   # causal moving average over 3 windows (12 s)
MERGE_GAP = 7                # alarms closer than 7 windows (28 s) form one event
MAX_EVENT = 75               # events longer than 75 windows (5 min) are split (as in SzCORE),
                             # so a permanently raised alarm cannot hide false alarms
THRESHOLDS = np.r_[np.linspace(0.05, 0.95, 37), 0.97, 0.98, 0.99, 0.995, 0.999]


# ----------------------------------------------------------------------------- features
def pool_channels(a):
    """(n, C, k) -> (n, 4k): mean, SD, max, min over channels (montage-position invariant)."""
    return np.concatenate([a.mean(1), a.std(1), a.max(1), a.min(1)], 1)


def build_view(feats, spec):
    """spec: list of (set_name, mode) with mode in {'chan', 'pool', 'flat'}."""
    cols = []
    for name, mode in spec:
        a = np.asarray(feats[name], dtype=np.float32)
        if mode == "chan":
            cols.append(a.reshape(len(a), -1))
        elif mode == "pool":
            cols.append(pool_channels(a))
        else:
            cols.append(a.reshape(len(a), -1))
    return np.ascontiguousarray(np.concatenate(cols, 1), dtype=np.float32)


def align_per_case(X, meta, mode):
    if mode == "none":
        return X
    X = X.copy()
    for case, idx in meta.groupby("case").indices.items():
        if mode == "calib":
            ref = idx[meta.case_pos.values[idx] < CALIB_WINDOWS]
        else:  # 'all': whole recording of the case (transductive, reported for reference only)
            ref = idx
        med = np.median(X[ref], 0)
        iqr = np.subtract(*np.percentile(X[ref], [75, 25], 0))
        X[idx] = (X[idx] - med) / np.where(iqr > 1e-6, iqr, 1.0)
    return X


def context_relative(X, meta, w=75):
    """Deviation of each feature from its own median over the preceding w windows (5 min) of
    the same recording session (causal, label-free). Returned features are appended to X."""
    import pandas as pd
    R = np.zeros_like(X)
    for case, idx in meta.groupby("case").indices.items():
        idx = idx[np.argsort(meta.case_pos.values[idx])]
        med = pd.DataFrame(X[idx]).rolling(w, min_periods=1).median().shift(1).to_numpy(copy=True)
        med[0] = X[idx[0]]
        R[idx] = X[idx] - med
    return np.concatenate([X, R], 1)


# ----------------------------------------------------------------------------- post-processing
def smooth_causal(p, rid, k=SMOOTH):
    out = np.empty_like(p)
    bounds = np.flatnonzero(np.diff(rid)) + 1
    for seg in np.split(np.arange(len(p)), bounds):
        c = np.cumsum(np.r_[0.0, p[seg]])
        n = np.arange(1, len(seg) + 1)
        lo = np.maximum(n - k, 0)
        out[seg] = (c[n] - c[lo]) / (n - lo)
    return out


def subject_arrays(m):
    return (m.rid.values, m.ovl_sid.values, m.postictal.values, m.start_s.values)


def event_metrics(alarm, arrs):
    """alarm: bool per window; arrs: subject_arrays() of ONE subject (same order).
    Returns detected seizures, total seizures, false alarms, interictal hours, latencies."""
    rid, ovl, post, start = arrs
    n_sz = len(np.unique(ovl[ovl >= 0]))
    detected, lat = set(), {}
    fa = 0
    idx = np.flatnonzero(alarm)
    # group alarm windows into events (same record, gap <= MERGE_GAP windows)
    if len(idx):
        brk = np.flatnonzero((np.diff(idx) > MERGE_GAP) | (np.diff(rid[idx]) != 0)) + 1
        events = []
        for ev in np.split(idx, brk):
            chunk = (ev - ev[0]) // MAX_EVENT
            events += np.split(ev, np.flatnonzero(np.diff(chunk)) + 1)
        for ev in events:
            sz = ovl[ev]
            if (sz >= 0).any():
                for g in np.unique(sz[sz >= 0]):
                    detected.add(g)
                    first = ev[sz == g][0]
                    onset = start[ovl == g].min()
                    lat[g] = min(lat.get(g, np.inf), max(start[first] - onset, 0.0))
            elif post[ev].any():
                continue
            else:
                fa += 1
    inter_h = ((ovl < 0) & ~post).sum() * WIN_SEC / 3600.0
    return len(detected), n_sz, fa, inter_h, list(lat.values())


def threshold_table(ps, meta):
    """For smoothed probabilities ps over many subjects: per threshold, mean per-subject
    window balanced accuracy and pooled false alarms per hour."""
    rows = []
    groups = meta.groupby("subject").indices
    arrs = {s: subject_arrays(meta.iloc[idx]) for s, idx in groups.items()}
    y = meta.label.values
    for th in THRESHOLDS:
        a = ps >= th
        bacc, fa_tot, h_tot, det, nsz = [], 0, 0.0, 0, 0
        for s, idx in groups.items():
            yy, aa = y[idx], a[idx]
            if yy.sum() == 0:
                continue
            sen = aa[yy == 1].mean()
            spe = 1 - aa[yy == 0].mean()
            bacc.append((sen + spe) / 2)
            d, n, f, h, _ = event_metrics(aa, arrs[s])
            fa_tot += f; h_tot += h; det += d; nsz += n
        rows.append(dict(th=th, bacc=np.mean(bacc), fah=fa_tot / max(h_tot, 1e-9),
                         evsen=det / max(nsz, 1)))
    return pd.DataFrame(rows)


def choose_thresholds(tab):
    op1 = tab.loc[tab.bacc.idxmax(), "th"]
    ok = tab[tab.fah <= 1.0]
    op2 = ok.th.min() if len(ok) else tab.th.max()
    return float(op1), float(op2)


# ----------------------------------------------------------------------------- training
def training_sample(meta, idx, rng):
    """All ictal windows + up to N_INTERICTAL_PER_CASE random interictal windows per case."""
    sel = []
    m = meta.iloc[idx]
    for case, ii in m.groupby("case").indices.items():
        ii = idx[ii]
        y = meta.label.values[ii]
        ict = ii[y == 1]
        inter = ii[(y == 0) & (meta.ovl_sid.values[ii] < 0) & ~meta.postictal.values[ii]]
        if len(inter) > N_INTERICTAL_PER_CASE:
            inter = rng.choice(inter, N_INTERICTAL_PER_CASE, replace=False)
        sel += [ict, inter]
    return np.sort(np.concatenate(sel))


def make_model(C, kind="lr"):
    if kind == "lr":
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    else:
        raise ValueError(kind)
    return make_pipeline(StandardScaler(), clf)


def per_subject_scores(p, ps, meta, idx, op):
    y = meta.label.values[idx]
    out = dict(auroc=roc_auc_score(y, p[idx]), auprc=average_precision_score(y, p[idx]),
               prevalence=y.mean())
    arrs = subject_arrays(meta.iloc[idx])
    for name, th in op.items():
        a = ps[idx] >= th
        d, n, f, h, lat = event_metrics(a, arrs)
        out.update({f"{name}_th": th, f"{name}_sen_w": a[y == 1].mean(),
                    f"{name}_spe_w": 1 - a[y == 0].mean(), f"{name}_det": d, f"{name}_nsz": n,
                    f"{name}_fa": f, f"{name}_hours": h,
                    f"{name}_lat_med": np.median(lat) if lat else np.nan})
    return out


def nested_loso(X, meta, kind="lr", c_grid=C_GRID, log=print):
    rng = np.random.default_rng(SEED)
    subjects = np.array(sorted(meta.subject.unique()))
    sub = meta.subject.values
    rid = meta.rid.values
    p_all = np.full(len(meta), np.nan)
    rows = []
    for test in subjects:
        te = np.flatnonzero(sub == test)
        tr = np.flatnonzero(sub != test)
        tr_subj = subjects[subjects != test]
        # ---- inner CV: choose C (mean per-subject AUPRC) and thresholds on OOF predictions
        gkf = GroupKFold(n_splits=4)
        perm = rng.permutation(len(tr_subj))
        fold_of = {s: k % 4 for k, s in zip(range(len(tr_subj)), tr_subj[perm])}
        folds = np.array([fold_of[s] for s in sub[tr]])
        oof = {C: np.full(len(tr), np.nan) for C in c_grid}
        for k in range(4):
            itr, iva = tr[folds != k], tr[folds == k]
            samp = training_sample(meta, itr, rng)
            for C in c_grid:
                mdl = make_model(C, kind).fit(X[samp], meta.label.values[samp])
                oof[C][folds == k] = mdl.predict_proba(X[iva])[:, 1]
        mtr = meta.iloc[tr]
        score = {}
        for C in c_grid:
            aps = [average_precision_score(mtr.label.values[ii], oof[C][ii])
                   for _, ii in mtr.groupby("subject").indices.items()
                   if mtr.label.values[ii].sum() > 0]
            score[C] = np.mean(aps)
        bestC = max(score, key=score.get)
        tab = threshold_table(smooth_causal(oof[bestC], rid[tr]), mtr.reset_index(drop=True))
        op1, op2 = choose_thresholds(tab)
        # ---- outer fit on all training subjects
        samp = training_sample(meta, tr, rng)
        mdl = make_model(bestC, kind).fit(X[samp], meta.label.values[samp])
        p_all[te] = mdl.predict_proba(X[te])[:, 1]
        ps = smooth_causal(p_all, rid)  # smoothing is within-record, so other NaNs do not leak
        r = dict(subject=test, C=bestC, inner_auprc=score[bestC])
        r.update(per_subject_scores(p_all, ps, meta, te, {"op1": op1, "op2": op2}))
        rows.append(r)
        log(f"  {test}: C={bestC:g} AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} "
            f"op1 det {r['op1_det']}/{r['op1_nsz']} FA {r['op1_fa']} ({r['op1_hours']:.1f} h)")
    return pd.DataFrame(rows), p_all


def summarise(df):
    out = {}
    for k in ["auroc", "auprc"]:
        out[k] = df[k].mean()
        out[k + "_sd"] = df[k].std()
        out[k + "_median"] = df[k].median()
    for op in ["op1", "op2"]:
        out[f"{op}_sen_w"] = df[f"{op}_sen_w"].mean()
        out[f"{op}_spe_w"] = df[f"{op}_spe_w"].mean()
        out[f"{op}_evsen_pooled"] = df[f"{op}_det"].sum() / df[f"{op}_nsz"].sum()
        out[f"{op}_evsen_mean"] = (df[f"{op}_det"] / df[f"{op}_nsz"]).mean()
        out[f"{op}_fah_pooled"] = df[f"{op}_fa"].sum() / df[f"{op}_hours"].sum()
        out[f"{op}_fah_median"] = (df[f"{op}_fa"] / df[f"{op}_hours"]).median()
        out[f"{op}_lat_median"] = df[f"{op}_lat_med"].median()
    return out

