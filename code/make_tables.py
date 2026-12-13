"""Summary tables and paired statistics (Wilcoxon signed-rank over subjects, Holm-corrected)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REFERENCE = "MORSE"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, required=True)
    a = ap.parse_args()
    summ = pd.read_csv(a.res / "summary.csv")
    per = {}
    for name in summ.config:
        safe = name.replace("+", "_").replace(">", "_to_").replace(" ", "_")
        per[name] = pd.read_csv(a.res / "per_subject" / f"{safe}.csv").set_index("subject")
    lines = ["| Configuration | #feat | AUROC | AUPRC | Sen_w (OP1) | Spe_w (OP1) | Event sen (OP1) | FA/h (OP1) | "
             "Event sen (OP2) | FA/h (OP2) | Latency s (OP1) | p AUROC vs MORSE (Holm) | p AUPRC vs MORSE (Holm) |",
             "|---" * 13 + "|"]
    others = [c for c in summ.config if c != REFERENCE and REFERENCE in per]
    def adj(metric):
        pv = []
        for c in others:
            d = per[REFERENCE][metric] - per[c][metric].reindex(per[REFERENCE].index)
            pv.append(wilcoxon(d.dropna()).pvalue if d.abs().sum() > 0 else 1.0)
        return dict(zip(others, holm(pv))) if others else {}
    padj, padj_roc = adj("auprc"), adj("auroc")
    for _, r in summ.iterrows():
        p = per[r.config]
        lines.append(
            f"| {r.config} | {r.n_features} | {p.auroc.mean():.3f} +/- {p.auroc.std():.3f} | "
            f"{p.auprc.mean():.3f} +/- {p.auprc.std():.3f} | {r.op1_sen_w:.3f} | {r.op1_spe_w:.4f} | "
            f"{r.op1_evsen_pooled:.3f} | {r.op1_fah_pooled:.2f} | {r.op2_evsen_pooled:.3f} | "
            f"{r.op2_fah_pooled:.2f} | {r.op1_lat_median:.0f} | "
            f"{'' if r.config == REFERENCE else f'{padj_roc.get(r.config, np.nan):.3g}'} | "
            f"{'' if r.config == REFERENCE else f'{padj.get(r.config, np.nan):.3g}'} |")
    out = "\n".join(lines)
    # per-subject AUPRC matrix
    mat = pd.DataFrame({c: per[c]["auprc"] for c in per}).round(3)
    md = ["| subject | " + " | ".join(mat.columns) + " |", "|---" * (len(mat.columns) + 1) + "|"]
    md += [f"| {s} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for s, row in mat.iterrows()]
    (a.res / "tables.md").write_text(out + "\n\nPer-subject AUPRC\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
