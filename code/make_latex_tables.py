"""LaTeX tables of the manuscript and the supplementary material, generated from the result
files so that no number is transcribed by hand.

Usage: python make_latex_tables.py --res ../results --out ../manuscript/tables
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DISPLAY = {
    "CONV+BP+align+pool+ctx": "CONV+BP, MORSE protocol", "BP+align+pool+ctx": "BP, MORSE protocol",
    "MTS only": "DRMS only", "MOP only": "OP only",
    "MORSE-noMTS": "without DRMS", "MORSE-noBP": "without BP", "MORSE-noMOP": "without OP",
    "MORSE-MOP>MSPE": "OP $\\rightarrow$ MSPE", "MORSE-noctx": "without context",
    "MORSE-noalign": "without alignment", "MORSE-alignall": "alignment on whole rec.$^\\dagger$",
    "MORSE-chan": "per channel, no pooling", "MORSE+CONV": "+ CONV",
}


def safe(n):
    return n.replace("+", "_").replace(">", "_to_").replace(" ", "_")


def disp(n):
    return DISPLAY.get(n, n).replace("+align", "+A").replace("+pool", "+P").replace("+ctx", "+C") \
        if n not in DISPLAY else DISPLAY[n]


def fp(p):
    if not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(a.res / "summary.csv").set_index("config")
    CI = pd.read_csv(a.res / "paper" / "bootstrap_ci.csv").set_index("config")
    T = pd.read_csv(a.res / "paper" / "ablation_tests.csv").set_index("config")
    per = {c: pd.read_csv(a.res / "per_subject" / f"{safe(c)}.csv").set_index("subject") for c in S.index}

    def row(c, ci=True, tests=True):
        r = S.loc[c]
        auroc = f"{r.auroc:.3f}"
        auprc = f"{r.auprc:.3f}"
        if ci:
            auroc += f" [{CI.loc[c, 'auroc_lo']:.3f}, {CI.loc[c, 'auroc_hi']:.3f}]"
            auprc += f" [{CI.loc[c, 'auprc_lo']:.3f}, {CI.loc[c, 'auprc_hi']:.3f}]"
        ev = f"{r.op2_evsen_pooled:.3f}"
        evm = f"{r.op2_evsen_mean:.3f}"
        fa = f"{r.op2_fah_pooled:.2f}"
        fam = f"{r.op2_fah_median:.2f}"
        cells = [disp(c), str(int(r.n_features)), auroc, auprc, ev, evm, fa, fam]
        if tests:
            if c == "MORSE":
                cells += ["--", "--"]
            else:
                cells += [fp(T.loc[c, "p_auroc_holm"]), fp(T.loc[c, "p_auprc_holm"])]
        return cells

    # ---------------- Table: main comparison
    main_cfg = ["BP", "CONV+BP", "SP", "OP-fixed", "MSPE", "BP+align+pool+ctx", "CONV+BP+align+pool+ctx",
                "MTS only", "MORSE"]
    lines = []
    for c in main_cfg:
        cells = row(c)
        if c == "MORSE":
            cells = [f"\\textbf{{{x}}}" if i in (0, 2, 3, 4, 5) else x for i, x in enumerate(cells)]
        lines.append(" & ".join(cells) + " \\\\")
        if c in ("MSPE", "CONV+BP+align+pool+ctx"):
            lines.append("\\midrule")
    (a.out / "tab_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Table: ablation
    abl = ["MORSE", "MORSE-noMTS", "MORSE-noBP", "MORSE-noMOP", "MORSE-MOP>MSPE", "MORSE-noctx",
           "MORSE-noalign", "MORSE-alignall", "MORSE-chan", "MTS only", "MOP only", "MORSE+CONV"]
    lines = []
    for c in abl:
        r = S.loc[c]
        if c == "MORSE":
            cells = ["MORSE (reference)", str(int(r.n_features)), f"{r.auroc:.3f}", "--", f"{r.auprc:.3f}", "--",
                     f"{r.op2_evsen_pooled:.3f}", f"{r.op2_fah_pooled:.2f}"]
        else:
            cells = [disp(c), str(int(r.n_features)), f"{r.auroc:.3f}", fp(T.loc[c, "p_auroc_holm"]),
                     f"{r.auprc:.3f}", fp(T.loc[c, "p_auprc_holm"]), f"{r.op2_evsen_pooled:.3f}",
                     f"{r.op2_fah_pooled:.2f}"]
        lines.append(" & ".join(cells) + " \\\\")
        if c == "MORSE":
            lines.append("\\midrule")
    (a.out / "tab_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Supplementary: all configurations, both operating points
    lines = []
    for c in S.index:
        r = S.loc[c]
        cells = [disp(c) if c in DISPLAY else c, str(int(r.n_features)), r["align"],
                 f"{r.auroc:.3f} $\\pm$ {r.auroc_sd:.3f}", f"{r.auprc:.3f} $\\pm$ {r.auprc_sd:.3f}",
                 f"{r.op1_sen_w:.3f}", f"{r.op1_spe_w:.3f}", f"{r.op1_evsen_pooled:.3f}", f"{r.op1_fah_pooled:.2f}",
                 f"{r.op2_sen_w:.3f}", f"{r.op2_spe_w:.3f}", f"{r.op2_evsen_pooled:.3f}", f"{r.op2_fah_pooled:.2f}",
                 f"{r.op1_lat_median:.0f}" if np.isfinite(r.op1_lat_median) else "--",
                 fp(T.loc[c, "p_auroc"]) if c != "MORSE" else "--",
                 fp(T.loc[c, "p_auprc"]) if c != "MORSE" else "--"]
        lines.append(" & ".join(cells) + " \\\\")
    (a.out / "tabS_all.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Supplementary: bootstrap CIs
    lines = []
    for c in S.index:
        q = CI.loc[c]
        lines.append(" & ".join([disp(c) if c in DISPLAY else c,
                                 f"[{q.auroc_lo:.3f}, {q.auroc_hi:.3f}]", f"[{q.auprc_lo:.3f}, {q.auprc_hi:.3f}]",
                                 f"[{q.op2_evsen_lo:.3f}, {q.op2_evsen_hi:.3f}]", f"[{q.op2_fah_lo:.2f}, {q.op2_fah_hi:.2f}]"]) + " \\\\")
    (a.out / "tabS_ci.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- Supplementary: per-subject MORSE and strongest baseline
    M, B, BP = per["MORSE"], per["CONV+BP+align+pool+ctx"], per["BP"]
    lines = []
    for s in M.index:
        m = M.loc[s]
        lines.append(" & ".join([
            s, str(int(m.op2_nsz)), f"{m.op2_hours:.1f}", f"{m.prevalence * 100:.2f}",
            f"{BP.loc[s, 'auroc']:.3f}", f"{B.loc[s, 'auroc']:.3f}", f"{m.auroc:.3f}",
            f"{BP.loc[s, 'auprc']:.3f}", f"{B.loc[s, 'auprc']:.3f}", f"{m.auprc:.3f}",
            f"{int(m.op1_det)}/{int(m.op1_nsz)}", str(int(m.op1_fa)),
            f"{int(m.op2_det)}/{int(m.op2_nsz)}", str(int(m.op2_fa)),
            f"{m.op2_lat_med:.0f}" if np.isfinite(m.op2_lat_med) else "--", f"{m.C:g}"]) + " \\\\")
    tot = [f"\\textbf{{All}}", str(int(M.op2_nsz.sum())), f"{M.op2_hours.sum():.1f}",
           f"{(M.prevalence * 0).sum():.0f}".replace("0", "--"),
           f"{BP.auroc.mean():.3f}", f"{B.auroc.mean():.3f}", f"{M.auroc.mean():.3f}",
           f"{BP.auprc.mean():.3f}", f"{B.auprc.mean():.3f}", f"{M.auprc.mean():.3f}",
           f"{int(M.op1_det.sum())}/{int(M.op1_nsz.sum())}", str(int(M.op1_fa.sum())),
           f"{int(M.op2_det.sum())}/{int(M.op2_nsz.sum())}", str(int(M.op2_fa.sum())),
           f"{M.op2_lat_med.median():.0f}", "--"]
    lines += ["\\midrule", " & ".join(tot) + " \\\\"]
    (a.out / "tabS_subjects.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- numbers used in the text
    m = S.loc["MORSE"]
    nums = {
        "morseAUROC": f"{m.auroc:.3f}", "morseAUROCsd": f"{m.auroc_sd:.3f}", "morseAUPRC": f"{m.auprc:.3f}",
        "morseEvsen": f"{m.op2_evsen_pooled * 100:.1f}", "morseEvsenMean": f"{m.op2_evsen_mean * 100:.1f}",
        "morseFAH": f"{m.op2_fah_pooled:.2f}", "morseFAHmed": f"{m.op2_fah_median:.2f}",
        "morseDet": str(int(M.op2_det.sum())), "morseNsz": str(int(M.op2_nsz.sum())),
        "morseFA": str(int(M.op2_fa.sum())), "morseHours": f"{M.op2_hours.sum():.1f}",
        "morseLat": f"{m.op2_lat_median:.0f}",
    }
    s9 = M.loc["sub-09"]
    nums["subNineFA"] = str(int(s9.op2_fa))
    rest = M.drop("sub-09")
    nums["faNoNine"] = f"{rest.op2_fa.sum() / rest.op2_hours.sum():.2f}"
    with open(a.out / "numbers.tex", "w", encoding="utf-8") as f:
        for k, v in nums.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(nums)


if __name__ == "__main__":
    main()
