"""Run every configuration under the same nested LOSO protocol.

Usage: python run_experiments.py --asm ../data/assembled --out ../results [--only NAME ...]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from morse.dataset import load
from morse.evaluation import align_per_case, build_view, context_relative, nested_loso, summarise

MORSE = [("mop", "pool"), ("bp", "pool"), ("mts", "flat")]
CONFIGS = {
    # ---------------- baselines, conventional protocol (per-channel features, no alignment)
    "BP":            dict(spec=[("bp", "chan")], align="none"),
    "CONV+BP":       dict(spec=[("conv", "chan"), ("bp", "chan")], align="none"),
    "SP":            dict(spec=[("sp", "chan")], align="none"),
    "OP-fixed":      dict(spec=[("opf", "chan")], align="none"),
    "MSPE":          dict(spec=[("opms", "chan")], align="none"),
    # ---------------- baselines with the same per-subject alignment as MORSE
    "BP+align":      dict(spec=[("bp", "chan")], align="calib"),
    "CONV+BP+align": dict(spec=[("conv", "chan"), ("bp", "chan")], align="calib"),
    "SP+align":      dict(spec=[("sp", "chan")], align="calib"),
    "OP-fixed+align": dict(spec=[("opf", "chan")], align="calib"),
    "MSPE+align":    dict(spec=[("opms", "chan")], align="calib"),
    # ---------------- baselines with alignment + channel pooling (MORSE's protocol, their features)
    "BP+align+pool": dict(spec=[("bp", "pool")], align="calib"),
    "CONV+BP+align+pool": dict(spec=[("conv", "pool"), ("bp", "pool")], align="calib"),
    "SP+align+pool": dict(spec=[("sp", "pool")], align="calib"),
    "BP+align+pool+ctx": dict(spec=[("bp", "pool")], align="calib", ctx=True),
    "CONV+BP+align+pool+ctx": dict(spec=[("conv", "pool"), ("bp", "pool")], align="calib", ctx=True),
    # ---------------- proposed method (pre-specified before any LOSO result was seen)
    "MORSE":         dict(spec=MORSE, align="calib", ctx=True),
    # ---------------- ablations (one component removed or replaced at a time)
    "MORSE-noctx":   dict(spec=MORSE, align="calib"),
    "MORSE-noalign": dict(spec=MORSE, align="none", ctx=True),
    "MORSE-alignall": dict(spec=MORSE, align="all", ctx=True),
    "MORSE-chan":    dict(spec=[("mop", "chan"), ("bp", "chan"), ("mts", "flat")], align="calib", ctx=True),
    "MORSE-noMTS":   dict(spec=[("mop", "pool"), ("bp", "pool")], align="calib", ctx=True),
    "MORSE-noMOP":   dict(spec=[("bp", "pool"), ("mts", "flat")], align="calib", ctx=True),
    "MORSE-noBP":    dict(spec=[("mop", "pool"), ("mts", "flat")], align="calib", ctx=True),
    "MORSE-MOP>MSPE": dict(spec=[("opms", "pool"), ("bp", "pool"), ("mts", "flat")], align="calib", ctx=True),
    "MTS only":      dict(spec=[("mts", "flat")], align="calib", ctx=True),
    "MOP only":      dict(spec=[("mop", "pool")], align="calib", ctx=True),
    "MORSE+CONV":    dict(spec=MORSE + [("conv", "pool")], align="calib", ctx=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "per_subject").mkdir(exist_ok=True)
    (a.out / "predictions").mkdir(exist_ok=True)
    meta, feats = load(a.asm)
    summ_path = a.out / "summary.csv"
    summ = pd.read_csv(summ_path) if summ_path.exists() else pd.DataFrame()
    for name, cfg in CONFIGS.items():
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        X = build_view(feats, cfg["spec"])
        X = align_per_case(X, meta, cfg["align"])
        if cfg.get("ctx"):
            X = context_relative(X, meta)
        print(f"== {name}: {X.shape[1]} features, align={cfg['align']}", flush=True)
        df, p = nested_loso(X, meta, log=lambda s: print(s, flush=True))
        safe = name.replace("+", "_").replace(">", "_to_").replace(" ", "_")
        df.to_csv(a.out / "per_subject" / f"{safe}.csv", index=False)
        np.save(a.out / "predictions" / f"{safe}.npy", p.astype(np.float32))
        row = dict(config=name, n_features=X.shape[1], align=cfg["align"],
                   spec=json.dumps(cfg["spec"]), minutes=(time.time() - t0) / 60)
        row.update(summarise(df))
        summ = pd.concat([summ[summ.get("config", pd.Series(dtype=str)) != name] if len(summ) else summ,
                          pd.DataFrame([row])], ignore_index=True)
        summ.to_csv(summ_path, index=False)
        print({k: row[k] for k in ["auroc", "auprc", "op1_evsen_pooled", "op1_fah_pooled",
                                   "op2_evsen_pooled", "op2_fah_pooled"]}, flush=True)


if __name__ == "__main__":
    main()
