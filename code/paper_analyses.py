"""Additional analyses for the manuscript (all from saved nested-LOSO outputs or label-free
feature statistics; nothing here feeds back into model selection).

Usage: python paper_analyses.py --asm ../data/assembled --res ../results --bids <BIDS root>

Writes to <res>/paper/:
  event_curves.csv        pooled event sensitivity vs FA/h over a threshold sweep (test predictions)
  bootstrap_ci.csv        subject-level bootstrap 95% CIs of the main summary measures
  ablation_tests.csv      paired Wilcoxon tests of every configuration vs MORSE (Holm-adjusted)
  effect_sizes.csv        per-feature Cohen's d (ictal vs interictal), median over subjects
  coef_blocks.csv         |standardised LR coefficient| summed per feature block (full-data fit)
  peri_ictal.npz          onset-locked averages of the MTS features over all seizures
  example_record.npz      raw excerpt, band envelopes, states and MORSE probability of one seizure
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

from morse.data import CHANNELS, FS, REGIONS, WIN, WIN_SEC, list_records, load_record, preprocess
from morse.dataset import load
from morse.evaluation import (align_per_case, build_view, context_relative, event_metrics,
                              make_model, smooth_causal, subject_arrays, training_sample)
from morse.features import BANDS, EPS, band_signals

SEED = 0
MAIN = ["BP", "CONV+BP", "SP", "MSPE", "CONV+BP+align+pool+ctx", "MTS only", "MORSE"]
SWEEP = np.r_[np.linspace(0.02, 0.98, 49), 0.985, 0.99, 0.993, 0.995, 0.997, 0.999]
BANDN = list(BANDS)
STAT = ["mean", "sd", "max", "min"]
MTSN = ["H", "stay", "occmax", "occH", "surge", "surgemax"]


def safe(name):
    return name.replace("+", "_").replace(">", "_to_").replace(" ", "_")


def morse_names():
    mop = [f"MOP {b} {k}" for b in BANDN for k in ("PE", "mono")]
    bp = [f"BP {b} {k}" for k in ("logabs", "rel") for b in BANDN]
    names = [f"{n} [{s}]" for s in STAT for n in mop]
    names += [f"{n} [{s}]" for s in STAT for n in bp]
    names += [f"MTS {b} {k}" for b in BANDN for k in MTSN]
    return names + [f"ctx:{n}" for n in names]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def event_curves(meta, res, out):
    groups = meta.groupby("subject").indices
    arrs = {s: subject_arrays(meta.iloc[i]) for s, i in groups.items()}
    rid = meta.rid.values
    rows = []
    for cfg in MAIN:
        p = np.load(res / "predictions" / f"{safe(cfg)}.npy").astype(float)
        ps = smooth_causal(p, rid)
        for th in SWEEP:
            det = nsz = fa = 0
            h = 0.0
            for s, idx in groups.items():
                d, n, f, hh, _ = event_metrics(ps[idx] >= th, arrs[s])
                det += d; nsz += n; fa += f; h += hh
            rows.append(dict(config=cfg, th=th, evsen=det / nsz, fah=fa / h))
        print("curve", cfg, flush=True)
    pd.DataFrame(rows).to_csv(out / "event_curves.csv", index=False)


def bootstrap(res, out, B=2000):
    rng = np.random.default_rng(SEED)
    summ = pd.read_csv(res / "summary.csv")
    rows = []
    for cfg in summ.config:
        df = pd.read_csv(res / "per_subject" / f"{safe(cfg)}.csv")
        n = len(df)
        bs = rng.integers(0, n, (B, n))
        a, p = df.auroc.values[bs].mean(1), df.auprc.values[bs].mean(1)
        es = df.op2_det.values[bs].sum(1) / df.op2_nsz.values[bs].sum(1)
        fa = df.op2_fa.values[bs].sum(1) / df.op2_hours.values[bs].sum(1)
        r = dict(config=cfg)
        for k, v in dict(auroc=a, auprc=p, op2_evsen=es, op2_fah=fa).items():
            r[k + "_lo"], r[k + "_hi"] = np.percentile(v, [2.5, 97.5])
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "bootstrap_ci.csv", index=False)


def ablation_tests(res, out):
    summ = pd.read_csv(res / "summary.csv")
    ref = pd.read_csv(res / "per_subject" / "MORSE.csv").set_index("subject")
    rows = []
    for cfg in summ.config:
        if cfg == "MORSE":
            continue
        df = pd.read_csv(res / "per_subject" / f"{safe(cfg)}.csv").set_index("subject").loc[ref.index]
        r = dict(config=cfg)
        for k in ("auroc", "auprc"):
            d = df[k].values - ref[k].values
            r[f"d_{k}"] = d.mean()
            r[f"p_{k}"] = stats.wilcoxon(df[k].values, ref[k].values).pvalue
        ev_c = df.op2_det / df.op2_nsz
        ev_r = ref.op2_det / ref.op2_nsz
        r["d_evsen_mean"] = (ev_c - ev_r).mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    fam = {
        "baseline": ["BP", "CONV+BP", "SP", "OP-fixed", "MSPE", "BP+align", "CONV+BP+align",
                     "SP+align", "OP-fixed+align", "MSPE+align", "BP+align+pool",
                     "CONV+BP+align+pool", "SP+align+pool", "BP+align+pool+ctx",
                     "CONV+BP+align+pool+ctx"],
    }
    t["family"] = np.where(t.config.isin(fam["baseline"]), "baseline", "ablation")
    for k in ("auroc", "auprc"):
        t[f"p_{k}_holm"] = np.nan
        for f, g in t.groupby("family"):
            t.loc[g.index, f"p_{k}_holm"] = holm(g[f"p_{k}"].values)
    t.to_csv(out / "ablation_tests.csv", index=False)


def morse_matrix(meta, feats):
    X = build_view(feats, [("mop", "pool"), ("bp", "pool"), ("mts", "flat")])
    X = align_per_case(X, meta, "calib")
    return context_relative(X, meta)


def effect_sizes(meta, X, names, out):
    y = meta.label.values
    keep = ~meta.postictal.values & ((meta.ovl_sid.values < 0) | (y == 1))
    rows = []
    D = []
    for s, idx in meta.groupby("subject").indices.items():
        idx = idx[keep[idx]]
        if y[idx].sum() < 5:
            continue
        a, b = X[idx][y[idx] == 1], X[idx][y[idx] == 0]
        sp = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1))
                     / (len(a) + len(b) - 2))
        D.append((a.mean(0) - b.mean(0)) / np.where(sp > 1e-9, sp, np.nan))
    D = np.array(D)
    med = np.nanmedian(D, 0)
    agree = np.nanmean(np.sign(D) == np.sign(med)[None], 0)
    pd.DataFrame(dict(feature=names, d_median=med, sign_agreement=agree,
                      n_subjects=np.isfinite(D).sum(0))).to_csv(out / "effect_sizes.csv", index=False)
    np.save(out / "effect_sizes_per_subject.npy", D)


def coef_blocks(meta, X, names, res, out):
    per = pd.read_csv(res / "per_subject" / "MORSE.csv")
    C = per.C.mode().iloc[0]
    rng = np.random.default_rng(SEED)
    samp = training_sample(meta, np.arange(len(meta)), rng)
    mdl = make_model(C).fit(X[samp], meta.label.values[samp])
    w = mdl[-1].coef_.ravel()
    df = pd.DataFrame(dict(feature=names, coef=w))
    df.to_csv(out / "coef_all.csv", index=False)

    def block(n):
        ctx = n.startswith("ctx:")
        base = n[4:] if ctx else n
        return base.split()[0] + (" (context)" if ctx else " (level)")
    df["block"] = df.feature.map(block)
    g = df.assign(a=df.coef.abs()).groupby("block").a.agg(["sum", "count"])
    g["share"] = g["sum"] / g["sum"].sum()
    g.to_csv(out / "coef_blocks.csv")
    print("C used for full fit:", C)


def peri_ictal(meta, X, names, out, pre=45, post=45):
    """Onset-locked mean of selected features (aligned, level part) over all seizures."""
    sel = [i for i, n in enumerate(names) if not n.startswith("ctx:")]
    first = meta[meta.label == 1].groupby("sid").head(1)
    traces, keep = [], []
    pos = meta.index.values
    for _, r in first.iterrows():
        i0 = r.name
        rid = meta.rid.values
        lo, hi = i0 - pre, i0 + post
        if lo < 0 or hi > len(meta) or (rid[lo:hi] != rid[i0]).any():
            continue
        traces.append(X[lo:hi][:, sel])
        keep.append(r.sid)
    T = np.array(traces)
    np.savez(out / "peri_ictal.npz", mean=np.nanmean(T, 0), median=np.nanmedian(T, 0),
             q25=np.nanpercentile(T, 25, 0), q75=np.nanpercentile(T, 75, 0),
             names=np.array([names[i] for i in sel]), n=len(T), pre=pre, post=post)
    print("peri-ictal seizures:", len(T))


def example_record(meta, res, bids, out, subject="sub-01", pick=None):
    """MTS internals for one seizure record of the example subject."""
    p = np.load(res / "predictions" / "MORSE.npy").astype(float)
    ps = smooth_causal(p, meta.rid.values)
    m = meta[(meta.subject == subject) & (meta.label == 1)]
    rec = pick or m.record.iloc[0]
    mr = meta[meta.record == rec]
    recs = {r.name: r for r in list_records(bids)}
    R = recs[rec]
    x = preprocess(load_record(R.path))
    xb = band_signals(x)
    names = list(REGIONS)
    block = 16
    env_all, st_all = {}, {}
    for b in BANDS:
        env = np.abs(signal.hilbert(xb[b], axis=-1))
        nw = env.shape[1] // WIN
        env = env[:, : nw * WIN]
        reg = np.stack([env[REGIONS[r]].mean(0) for r in names]).reshape(len(names), -1, block).mean(-1)
        bpw = WIN // block
        wmed = np.median(reg.reshape(len(names), nw, bpw), -1)
        ref = np.empty_like(wmed)
        for w in range(nw):
            lo = max(0, w - 75)
            ref[:, w] = np.median(wmed[:, lo:w], 1) if w > 0 else wmed[:, 0]
        z = reg.reshape(len(names), nw, bpw) / (ref[:, :, None] + EPS)
        env_all[b] = z.reshape(len(names), -1).astype(np.float32)
        st_all[b] = z.argmax(0).ravel().astype(np.int8)
    on, off = R.seizures[0]
    t0 = max(0, int(on) - 180)
    t1 = int(off) + 180
    np.savez(out / "example_record.npz", record=rec, onset=on, offset=off, t0=t0, t1=t1,
             raw=x[:, t0 * FS: t1 * FS].astype(np.float32), channels=np.array(CHANNELS),
             **{f"env_{b}": env_all[b][:, t0 * 16: t1 * 16] for b in BANDS},
             **{f"st_{b}": st_all[b][t0 * 16: t1 * 16] for b in BANDS},
             regions=np.array(names), prob=ps[mr.index.values], p_raw=p[mr.index.values],
             win_start=mr.start_s.values, label=mr.label.values,
             op2=pd.read_csv(res / "per_subject" / "MORSE.csv").set_index("subject").loc[subject, "op2_th"])
    print("example", rec, on, off)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm", type=Path, required=True)
    ap.add_argument("--res", type=Path, required=True)
    ap.add_argument("--bids", type=Path, required=True)
    ap.add_argument("--steps", nargs="*", default=["curves", "boot", "tests", "feat", "example"])
    ap.add_argument("--example", default=None)
    a = ap.parse_args()
    out = a.res / "paper"
    out.mkdir(exist_ok=True)
    meta, feats = load(a.asm)
    if "curves" in a.steps:
        event_curves(meta, a.res, out)
    if "boot" in a.steps:
        bootstrap(a.res, out)
    if "tests" in a.steps:
        ablation_tests(a.res, out)
    if "feat" in a.steps:
        X = morse_matrix(meta, feats)
        names = morse_names()
        assert len(names) == X.shape[1], (len(names), X.shape)
        effect_sizes(meta, X, names, out)
        coef_blocks(meta, X, names, a.res, out)
        peri_ictal(meta, X, names, out)
    if "example" in a.steps:
        example_record(meta, a.res, a.bids, out, pick=a.example)


if __name__ == "__main__":
    main()
