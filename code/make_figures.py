"""Figures of the manuscript and of the supplementary material (pastel palette).

Usage: python make_figures.py --res ../results --out ../manuscript/figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- style
P = dict(blue="#A7C7E7", pink="#F4A7B9", mint="#A8DCC8", peach="#FFCFA0", lav="#CDB4DB",
         butter="#FBE7A1", sky="#BFE0F5", sage="#CFE8B5", gray="#D9D9D9", rose="#F9D5DD")
D = dict(blue="#4F7CAC", pink="#C25B78", mint="#3F8F74", peach="#C7843E", lav="#7E5A9B",
         butter="#B0952C", sky="#4A90B8", sage="#6B9A44", gray="#6E6E6E", rose="#B5707F")
INK = "#333333"
METHOD = {  # display name, fill, edge
    "BP": ("BP", P["blue"], D["blue"]),
    "CONV+BP": ("CONV+BP", P["sky"], D["sky"]),
    "SP": ("SP", P["peach"], D["peach"]),
    "MSPE": ("MSPE", P["sage"], D["sage"]),
    "CONV+BP+align+pool+ctx": ("CONV+BP (MORSE protocol)", P["lav"], D["lav"]),
    "MTS only": ("DRMS only", P["mint"], D["mint"]),
    "MORSE": ("MORSE", P["pink"], D["pink"]),
}
REGC = {"LT": P["blue"], "LP": P["mint"], "RP": P["peach"], "RT": P["lav"], "MID": P["pink"]}
REGD = {"LT": D["blue"], "LP": D["mint"], "RP": D["peach"], "RT": D["lav"], "MID": D["pink"]}
DIV = LinearSegmentedColormap.from_list("pastel_div", ["#6F9CCB", "#BCD4EC", "#F7F7F7", "#F5C1CE", "#D9728F"])
SEQ = LinearSegmentedColormap.from_list("pastel_seq", ["#FBFBFD", "#DCD0EA", "#B8A2D4", "#8C6BB8"])
SEQ2 = LinearSegmentedColormap.from_list("pastel_seq2", ["#FFFFFF", "#FCE3E9", "#F4A7B9", "#C25B78"])
W1, W2 = 3.5, 7.16  # IEEE column / page width (in)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "figure.titlesize": 8, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

OUT = None


def save(fig, name, tight=True):
    kw = {} if tight else dict(bbox_inches=None)
    fig.savefig(OUT / f"{name}.pdf", **kw)
    fig.savefig(OUT / f"{name}.png", dpi=300, **kw)
    plt.close(fig)
    print("saved", name)


def safe(name):
    return name.replace("+", "_").replace(">", "_to_").replace(" ", "_")


def panel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", va="bottom", ha="right")


def lighten(c, f=0.55):
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * f)


# ----------------------------------------------------------------------------- Fig. 1 workflow
def _person(ax, x, y, s, col):
    """Small person icon centred at (x, y) with height s (data units = inches)."""
    ax.add_patch(mpatches.Circle((x, y + 0.32 * s), 0.17 * s, fc=col, ec="none"))
    ax.add_patch(mpatches.FancyBboxPatch((x - 0.27 * s, y - 0.5 * s), 0.54 * s, 0.6 * s,
                                         boxstyle=f"round,pad=0,rounding_size={0.22 * s}", fc=col, ec="none"))


def _stage(ax, x, y, w, h, title, col=INK):
    ax.add_patch(mpatches.Rectangle((x, y), w, h, fc="none", ec=col, lw=1.1, ls=(0, (4, 2.5))))
    ax.text(x + w / 2, y + h + 0.05, title, ha="center", va="bottom", fontweight="bold", color=col)


def _sub(ax, x, y, w, h, title, edge, fill=None):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07",
                                         fc=fill if fill is not None else "white", ec=edge, lw=1.0))
    ax.text(x + w / 2, y + h - 0.1, title, ha="center", va="top", fontweight="bold", color=edge)


def _big_arrow(ax, pts, w=0.07):
    pts = np.asarray(pts, float)
    ax.plot(pts[:-1, 0].tolist() + [pts[-1, 0] - np.sign(pts[-1, 0] - pts[-2, 0]) * 0.12],
            pts[:-1, 1].tolist() + [pts[-1, 1] - np.sign(pts[-1, 1] - pts[-2, 1]) * 0.12],
            color=INK, lw=w * 72, solid_capstyle="butt", solid_joinstyle="miter")
    d = pts[-1] - pts[-2]; d = d / np.linalg.norm(d); n = np.array([-d[1], d[0]])
    tip = pts[-1]; base = tip - d * 0.16
    ax.add_patch(mpatches.Polygon([tip, base + n * 0.11, base - n * 0.11], fc=INK, ec="none"))


def _small_arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0,
                                                    shrinkA=0, shrinkB=0, mutation_scale=9))


def fig_workflow(res):
    from scipy import signal as sg
    z = np.load(res / "paper" / "example_record.npz")
    fs = 256; t0, on, off = int(z["t0"]), float(z["onset"]), float(z["offset"])
    raw = z["raw"]; regions = list(z["regions"])
    regions_idx = {"LT": [0, 1, 2, 3], "LP": [4, 5, 6, 7], "RP": [8, 9, 10, 11], "RT": [12, 13, 14, 15], "MID": [16, 17]}
    reg_of = {i: r for r, idx in regions_idx.items() for i in idx}
    W, H = W2, 6.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def inset(x, y, w, h, **kw):
        a = fig.add_axes([x / W, y / H, w / W, h / H], **kw); a.axis("off"); return a

    # ---------------- stage 1: data
    _stage(ax, 0.05, 5.0, 2.15, 1.5, "EEG Database")
    a = inset(0.12, 5.38, 1.0, 1.08); draw_montage(a, list(z["channels"]), regions_idx, labels=False, legend=False)
    ax.text(1.68, 6.18, "CHB-MIT", ha="center", va="center", fontweight="bold")
    for k, s_ in enumerate(["23 subjects", "198 seizures", "983 h, 256 Hz"]):
        ax.text(1.68, 5.95 - k * 0.2, s_, ha="center", va="center")
    for k, r in enumerate(regions):
        x0 = 0.13 + k * 0.39
        ax.add_patch(mpatches.FancyBboxPatch((x0, 5.12), 0.14, 0.12, boxstyle="round,pad=0,rounding_size=0.03",
                                             fc=REGD[r], ec="none"))
        ax.text(x0 + 0.18, 5.18, r, va="center")

    # ---------------- stage 2: preprocessing
    _stage(ax, 2.55, 5.0, 4.56, 1.5, "Preprocessing")
    _sub(ax, 2.65, 5.1, 1.95, 1.3, "Band-pass 0.5–45 Hz", D["blue"])
    i0 = int((on - 60 - t0) * fs); n = int(2.0 * fs)
    x = raw[5, i0:i0 + n]
    rng = np.random.default_rng(1)
    xn = x + 18 * np.sin(2 * np.pi * 60 * np.arange(n) / fs) + np.cumsum(rng.normal(0, 4, n)) * 0.6
    sos = sg.butter(4, [0.5, 45], btype="bandpass", fs=fs, output="sos"); xf = sg.sosfiltfilt(sos, xn)
    a = inset(2.72, 5.62, 1.8, 0.42); a.plot(xn, color=D["gray"], lw=0.5)
    a = inset(2.72, 5.16, 1.8, 0.42); a.plot(xf, color=D["blue"], lw=0.6)
    _small_arrow(ax, (2.76, 5.66), (2.76, 5.56))
    _sub(ax, 4.72, 5.1, 2.3, 1.3, "4-s windows", D["mint"])
    a = inset(4.8, 5.16, 2.14, 0.86)
    i0 = int((on - 12 - t0) * fs); i1 = int((on + 20 - t0) * fs); tt = np.arange(i1 - i0) / fs
    for k, c in enumerate([1, 5, 9, 13, 17]):
        a.plot(tt, raw[c, i0:i1] / 300 - k, color=REGD[reg_of[c]], lw=0.35)
    for b in np.arange(0, 33, 4):
        a.axvline(b, color=INK, lw=0.5, ls=(0, (2, 2)))
    a.axvspan(12, 32, color=P["rose"], alpha=0.75, lw=0, zorder=0)
    a.set_xlim(0, 32); a.set_ylim(-4.8, 0.9)
    ax.text(6.4, 6.09, "ictal", ha="center", va="center", color=D["pink"], fontweight="bold")

    # arrow 1 -> 2
    _big_arrow(ax, [(2.22, 5.75), (2.53, 5.75)])

    # ---------------- stage 3: feature extraction (right to left)
    red = D["pink"]
    _stage(ax, 0.05, 2.75, 7.06, 1.9, "MORSE Feature Extraction", col=red)
    bw, gap = 1.25, 0.17; y0, bh = 2.98, 1.52
    xs = [7.01 - bw - k * (bw + gap) for k in range(5)]
    titles = ["Band envelope", "Regional level", "Dominant region", "Markov chain", "Feature vector"]
    for k, (xb, t_) in enumerate(zip(xs, titles)):
        _sub(ax, xb, y0, bw, bh, t_, red)
        if k < 4:
            _small_arrow(ax, (xb - 0.02, y0 + bh / 2), (xb - gap + 0.02, y0 + bh / 2))
    # (1) envelope of one theta signal
    xb = xs[0]; a = inset(xb + 0.08, y0 + 0.35, bw - 0.16, 0.8)
    i0 = int((on + 4 - t0) * fs); n = int(1.5 * fs)
    sos = sg.butter(4, [4, 8], btype="bandpass", fs=fs, output="sos"); xt = sg.sosfiltfilt(sos, raw[14])[i0:i0 + n]
    en = np.abs(sg.hilbert(xt)); a.plot(xt, color=lighten(D["lav"], 0.35), lw=0.6); a.plot(en, color=D["lav"], lw=1.1)
    ax.text(xb + bw / 2, y0 + 0.18, "$a_c^b(n)$", ha="center", va="center")
    # (2) normalised regional envelopes
    xb = xs[1]; a = inset(xb + 0.08, y0 + 0.35, bw - 0.16, 0.8)
    env = z["env_theta"]; tq = t0 + np.arange(env.shape[1]) / 16.0
    m = (tq > on - 40) & (tq < off + 20)
    for k, r in enumerate(regions):
        a.plot(np.convolve(env[k], np.ones(16) / 16, mode="same")[m], color=REGD[r], lw=0.8)
    a.set_yscale("log"); a.axhline(1, color=INK, lw=0.4, ls=(0, (2, 2)))
    ax.text(xb + bw / 2, y0 + 0.18, "$z_r = e_r/\\rho_r$", ha="center", va="center")
    # (3) state raster
    xb = xs[2]; a = inset(xb + 0.08, y0 + 0.45, bw - 0.16, 0.6)
    st = z["st_theta"]; tt = tq[m] - on
    for k, r in enumerate(regions):
        sel = st[m] == k
        a.vlines(tt[sel], k, k + 0.8, color=REGD[r], lw=0.7)
    a.set_ylim(-0.1, 5)
    ax.text(xb + bw / 2, y0 + 0.18, "$s_k=\\arg\\max_r z_r$", ha="center", va="center")
    # (4) Markov graph of an ictal window
    xb = xs[3]; a = inset(xb + 0.1, y0 + 0.3, bw - 0.2, 0.9); a.set_aspect("equal")
    wc = int((on + 12 - t0) // 4); Pm, cnt = window_P(st[wc * 64:(wc + 1) * 64])
    ang = np.pi / 2 + np.arange(5) * 2 * np.pi / 5; pos = np.c_[np.cos(ang), np.sin(ang)]
    for i in range(5):
        for j in range(5):
            if i != j and cnt[i, j] > 0:
                a.annotate("", xy=pos[j] * 0.78, xytext=pos[i] * 0.78,
                           arrowprops=dict(arrowstyle="-|>", color=D["gray"], lw=0.4 + 2.5 * Pm[i, j],
                                           shrinkA=6, shrinkB=6, mutation_scale=6, connectionstyle="arc3,rad=0.15"))
    occ = np.bincount(st[wc * 64:(wc + 1) * 64], minlength=5) / 64
    for i, r in enumerate(regions):
        a.add_patch(mpatches.Circle(pos[i] * 0.78, 0.13 + 0.25 * occ[i], fc=REGC[r], ec=REGD[r], lw=0.8, zorder=3))
    a.set_xlim(-1.2, 1.2); a.set_ylim(-1.15, 1.2)
    ax.text(xb + bw / 2, y0 + 0.18, "$P_{ij}$, $h$, $\\pi_r$", ha="center", va="center")
    # (5) feature vector
    xb = xs[4]
    blocks = [("DRMS", 60, P["mint"], D["mint"]), ("OP", 80, P["peach"], D["peach"]), ("BP", 80, P["blue"], D["blue"])]
    yy = y0 + 0.32; tot = 220; hh = 0.92
    for name, nb, c, e in blocks[::-1]:
        h_ = hh * nb / tot
        ax.add_patch(mpatches.Rectangle((xb + 0.32, yy), 0.28, h_, fc=c, ec=e, lw=0.7))
        ax.text(xb + 0.66, yy + h_ / 2, name, va="center")
        yy += h_
    ax.text(xb + bw / 2, y0 + 0.18, "$\\mathbf{F}\\in\\mathbb{R}^{220}$", ha="center", va="center")
    ax.text(3.58, 2.84, "each band $b$ and 4-s window $w$", ha="center", va="center", style="italic", color=red)

    # arrow 2 -> 3
    _big_arrow(ax, [(6.85, 4.98), (6.85, 4.68)])

    # ---------------- stage 4: classification
    _stage(ax, 0.55, 1.08, 6.06, 1.3, "Classification")
    cw, cg = 1.82, 0.2; cx = [0.67 + k * (cw + cg) for k in range(3)]
    for k, t_ in enumerate(["Alignment", "Logistic regression", "Alarm events"]):
        e = [D["blue"], D["lav"], D["peach"]][k]
        _sub(ax, cx[k], 1.16, cw, 1.12, t_, e)
        if k < 2:
            _small_arrow(ax, (cx[k] + cw + 0.02, 1.72), (cx[k + 1] - 0.02, 1.72))
    a = inset(cx[0] + 0.15, 1.24, cw - 0.3, 0.72)
    g = np.linspace(-4, 4, 200)
    a.fill_between(g, np.exp(-(g + 1.2) ** 2 / 0.9), color=lighten(D["gray"], 0.6), lw=0)
    a.fill_between(g, np.exp(-(g - 1.0) ** 2 / 1.6) * 0.8, color=lighten(D["gray"], 0.75), lw=0)
    a.plot(g, np.exp(-g ** 2 / 1.2), color=D["blue"], lw=1.2); a.axvline(0, color=INK, lw=0.4, ls=(0, (2, 2)))
    a = inset(cx[1] + 0.15, 1.24, cw - 0.3, 0.72)
    g = np.linspace(-5, 5, 200); a.plot(g, 1 / (1 + np.exp(-1.4 * g)), color=D["lav"], lw=1.2)
    rr = np.random.default_rng(4)
    a.scatter(rr.normal(-2.2, 1.1, 18), rr.uniform(-0.02, 0.06, 18), s=5, color=D["blue"], lw=0)
    a.scatter(rr.normal(2.2, 1.0, 10), rr.uniform(0.94, 1.02, 10), s=5, color=D["pink"], lw=0)
    a = inset(cx[2] + 0.12, 1.24, cw - 0.24, 0.72)
    ws = z["win_start"]; sel = (ws > on - 360) & (ws < on + 300)
    a.fill_between(ws[sel], 0, z["label"][sel], step="post", color=P["rose"], lw=0)
    a.plot(ws[sel], z["prob"][sel], color=D["peach"], lw=0.9)
    a.axhline(float(z["op2"]), color=INK, lw=0.6, ls=(0, (3, 2))); a.set_ylim(0, 1.08)
    a.plot([on], [1.04], marker="v", ms=4, color=D["pink"])

    # arrow 3 -> 4
    _big_arrow(ax, [(0.3, 2.73), (0.3, 1.72), (0.53, 1.72)])

    # ---------------- stage 5: validation (right) and 6: performance (left)
    _stage(ax, 3.55, 0.05, 3.56, 0.78, "Nested Leave-One-Subject-Out")
    for k in range(7):
        col = D["pink"] if k == 0 else D["mint"]
        _person(ax, 3.85 + k * 0.27, 0.42, 0.42, col)
    ax.text(3.85, 0.13, "test", ha="center", va="center", color=D["pink"])
    ax.text(4.66, 0.13, "training", ha="center", va="center", color=D["mint"])
    ax.add_patch(mpatches.FancyBboxPatch((5.72, 0.2), 1.3, 0.45, boxstyle="round,pad=0,rounding_size=0.05",
                                         fc="white", ec=D["butter"], lw=0.9, ls=(0, (3, 2))))
    for k in range(4):
        ax.add_patch(mpatches.Rectangle((5.79 + k * 0.3, 0.3), 0.24, 0.25,
                                        fc=P["butter"] if k == 1 else P["mint"], ec="white", lw=0.5))
    ax.text(6.37, 0.13, "inner CV", ha="center", va="center", color=D["butter"])
    _big_arrow(ax, [(6.9, 1.06), (6.9, 0.86)])

    _stage(ax, 0.05, 0.05, 3.1, 0.78, "Performance")
    a = inset(0.15, 0.14, 0.6, 0.6); a.axis("on")
    q = np.linspace(0, 1, 50); a.plot(q, q ** 0.12, color=D["pink"], lw=1.2); a.plot(q, q, color=D["gray"], lw=0.5, ls=(0, (2, 2)))
    a.fill_between(q, q ** 0.12, color=P["rose"], lw=0); a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, 1); a.set_ylim(0, 1.02)
    ax.text(0.85, 0.53, "AUROC", va="center"); ax.text(0.85, 0.33, "AUPRC", va="center")
    a = inset(1.65, 0.2, 1.4, 0.5)
    a.axhline(0, color=INK, lw=0.6)
    for xx_ in (0.25, 0.7):
        a.add_patch(mpatches.Rectangle((xx_, 0), 0.08, 1, fc=P["rose"], ec="none"))
    for xx_, c in [(0.27, D["mint"]), (0.71, D["mint"]), (0.45, D["pink"])]:
        a.plot([xx_, xx_], [0, 0.85], color=c, lw=1.4); a.plot([xx_], [0.95], marker="v", ms=4, color=c)
    a.set_xlim(0, 1); a.set_ylim(-0.1, 1.2)
    ax.text(2.35, 0.13, "event Sen, FA/h, latency", ha="center", va="center")
    _big_arrow(ax, [(3.53, 0.44), (3.17, 0.44)])
    save(fig, "fig01_workflow", tight=False)


# ----------------------------------------------------------------------------- Fig. 2 DRMS
POS = {"FP1": (-0.31, 0.95), "FP2": (0.31, 0.95), "F7": (-0.81, 0.59), "F3": (-0.4, 0.52),
       "FZ": (0, 0.47), "F4": (0.4, 0.52), "F8": (0.81, 0.59), "T7": (-1, 0), "C3": (-0.5, 0),
       "CZ": (0, 0), "C4": (0.5, 0), "T8": (1, 0), "P7": (-0.81, -0.59), "P3": (-0.4, -0.52),
       "PZ": (0, -0.47), "P4": (0.4, -0.52), "P8": (0.81, -0.59), "O1": (-0.31, -0.95),
       "O2": (0.31, -0.95)}


def draw_montage(ax, channels, regions, labels=False, legend=True):
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(mpatches.Circle((0, 0), 1.18, fc="none", ec=INK, lw=0.7))
    ax.plot([-0.12, 0, 0.12], [1.17, 1.32, 1.17], color=INK, lw=0.7)
    reg_of = {}
    for r, idx in regions.items():
        for i in idx:
            reg_of[i] = r
    for i, ch in enumerate(channels):
        a, b = ch.split("-")
        (x1, y1), (x2, y2) = POS[a] * np.array(0.92), POS[b] * np.array(0.92)
        r = reg_of[i]
        ax.plot([x1, x2], [y1, y2], color=REGD[r], lw=2.6, solid_capstyle="round", alpha=0.85)
    for e, (x, y) in POS.items():
        ax.add_patch(mpatches.Circle((x * 0.92, y * 0.92), 0.07, fc="white", ec=INK, lw=0.5, zorder=3))
    if not legend:
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.25, 1.38)
        return
    for k, r in enumerate(regions):
        ax.add_patch(mpatches.Rectangle((-1.25 + k * 0.52, -1.55), 0.16, 0.12, fc=REGC[r], ec=REGD[r], lw=0.6))
        ax.text(-1.05 + k * 0.52, -1.49, r, fontsize=8, va="center")
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.65, 1.38)


def window_P(st, R=5):
    cnt = np.zeros((R, R))
    np.add.at(cnt, (st[:-1], st[1:]), 1)
    return (cnt + 0.5) / (cnt.sum(1, keepdims=True) + 0.5 * R), cnt


def fig_drms(res):
    z = np.load(res / "paper" / "example_record.npz")
    regions = list(z["regions"]); R = len(regions)
    band = "theta"
    env, st = z[f"env_{band}"], z[f"st_{band}"]
    t0, on, off = int(z["t0"]), float(z["onset"]), float(z["offset"])
    t = t0 + np.arange(env.shape[1]) / 16.0
    a, b = on - 50, off + 30
    m = (t >= a) & (t < b)
    regions_idx = {"LT": [0, 1, 2, 3], "LP": [4, 5, 6, 7], "RP": [8, 9, 10, 11], "RT": [12, 13, 14, 15], "MID": [16, 17]}

    fig = plt.figure(figsize=(W2, 3.9))
    gs = fig.add_gridspec(3, 5, width_ratios=[1.05, 2.4, 0.32, 0.85, 0.85], height_ratios=[1.3, 0.38, 1.0],
                          hspace=0.55, wspace=0.42, left=0.02, right=0.99, top=0.93, bottom=0.1)
    ax = fig.add_subplot(gs[:2, 0]); draw_montage(ax, list(z["channels"]), regions_idx, legend=False)
    panel(ax, "(a)", 0.08, 0.98)
    # (b) normalised regional envelopes
    ax = fig.add_subplot(gs[0, 1])
    for k, r in enumerate(regions):
        sm = np.convolve(env[k], np.ones(16) / 16, mode="same")
        ax.plot(t[m] - on, sm[m], color=REGD[r], lw=0.7, label=r)
    ax.axvspan(0, off - on, color=P["rose"], alpha=0.6, lw=0)
    ax.set_ylabel("$z_r(t)$, $\\theta$ band"); ax.set_xlim(a - on, b - on)
    ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"]); ax.minorticks_off()
    ax.legend(ncol=5, loc="upper left", handlelength=1.2, columnspacing=0.8,
                                     bbox_to_anchor=(0, 1.18))
    ax.tick_params(labelbottom=False)
    panel(ax, "(b)", -0.07)
    # (c) state raster
    ax2 = fig.add_subplot(gs[1, 1], sharex=ax)
    tt = t[m] - on
    for k, r in enumerate(regions):
        sel = st[m] == k
        ax2.vlines(tt[sel], 0, 1, color=REGC[r], lw=0.9)
    ax2.set_yticks([]); ax2.set_ylim(0, 1)
    ax2.set_ylabel("$s_t$", rotation=0, va="center", labelpad=8)
    ax2.tick_params(labelbottom=False)
    for s in ("left",):
        ax2.spines[s].set_visible(False)
    panel(ax2, "(c)", -0.07)
    # (e) window features over time
    ax3 = fig.add_subplot(gs[2, 1], sharex=ax)
    nwin = env.shape[1] // 64
    feats = []
    for w in range(nwin):
        s = st[w * 64:(w + 1) * 64]
        Pm, cnt = window_P(s)
        rows = cnt.sum(1); pi = rows / rows.sum()
        H = -(pi * (Pm * np.log(Pm)).sum(1)).sum() / np.log(R)
        stay = np.trace(cnt) / cnt.sum()
        surge = np.log(env[:, w * 64:(w + 1) * 64].max(0)).max()
        feats.append((H, stay, surge))
    feats = np.array(feats)
    tw = t0 + np.arange(nwin) * 4 + 2 - on
    mw = (tw >= a - on) & (tw < b - on)
    ax3.axvspan(0, off - on, color=P["rose"], alpha=0.6, lw=0)
    ax3.plot(tw[mw], feats[mw, 0], "-o", ms=2, color=D["lav"], lw=0.9, label="entropy rate $h$")
    ax3.plot(tw[mw], feats[mw, 1], "-s", ms=2, color=D["mint"], lw=0.9, label="stay probability")
    ax3b = ax3.twinx(); ax3b.spines["right"].set_visible(True)
    ax3b.plot(tw[mw], feats[mw, 2], "-^", ms=2, color=D["peach"], lw=0.9, label="max log surge")
    ax3b.set_ylabel("log surge", color=D["peach"])
    ax3.set_ylabel("$h$, stay"); ax3.set_xlabel("Time from seizure onset (s)")
    h1, l1 = ax3.get_legend_handles_labels(); h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.25), handlelength=1.5, columnspacing=0.8)
    panel(ax3, "(e)", -0.07)
    # (d) transition matrices for one interictal and one ictal window
    wi = int((on - 40 - t0) // 4); wc = int((on + 12 - t0) // 4)
    for j, (w, ttl) in enumerate([(wi, "pre-ictal window"), (wc, "ictal window")]):
        axm = fig.add_subplot(gs[0, 3 + j])
        Pm, _ = window_P(st[w * 64:(w + 1) * 64])
        axm.imshow(Pm, cmap=SEQ2, vmin=0, vmax=1)
        axm.set_xticks(range(R)); axm.set_yticks(range(R))
        axm.set_xticklabels(regions, rotation=90); axm.set_yticklabels(regions if j == 0 else [])
        axm.set_title(ttl, fontsize=8)
        axm.spines[:].set_visible(True)
        if j == 0:
            panel(axm, "(d)", -0.25)
    # occupancy bars under the matrices
    axo = fig.add_subplot(gs[1:, 3:])
    occ = np.array([[np.mean(st[w * 64:(w + 1) * 64] == k) for k in range(R)] for w in (wi, wc)])
    xx = np.arange(R)
    axo.bar(xx - 0.2, occ[0], 0.38, color=[lighten(REGC[r], 0.4) for r in regions], ec=[REGD[r] for r in regions], lw=0.5, label="pre-ictal")
    axo.bar(xx + 0.2, occ[1], 0.38, color=[REGC[r] for r in regions], ec=[REGD[r] for r in regions], lw=0.5, hatch="////", label="ictal")
    axo.set_xticks(xx); axo.set_xticklabels(regions); axo.set_ylabel("Occupancy")
    axo.legend(loc="upper left", handlelength=1.2)
    panel(axo, "(f)", -0.12)
    save(fig, "fig02_drms")


# ----------------------------------------------------------------------------- Fig. 3 ordinal patterns
def fig_ordinal(res):
    from itertools import permutations
    z = np.load(res / "paper" / "example_record.npz")
    from scipy import signal as sg
    fs = 256
    on = float(z["onset"]); t0 = int(z["t0"])
    x = z["raw"][2]  # T7-P7
    sos = sg.butter(4, [4, 8], btype="bandpass", fs=fs, output="sos")
    xt = sg.sosfiltfilt(sos, x)
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.75), gridspec_kw=dict(width_ratios=[2.2, 1.1, 1.3], wspace=0.35))
    ax = axs[0]
    i0 = int((on - t0 - 30) * fs); n = int(0.6 * fs)
    seg = xt[i0:i0 + n]; tt = np.arange(n) / fs * 1000
    ax.plot(tt, seg, color=D["blue"], lw=0.9)
    tau = 11; j = 40
    pts = [j + k * tau for k in range(4)]
    ax.plot(tt[pts], seg[pts], "o", ms=4, mfc=P["pink"], mec=D["pink"], zorder=3)
    offs = [(-9, 5), (0, 7), (-9, -11), (9, -11)]
    labs = ["$x_j$", "$x_{j+\\tau}$", "$x_{j+2\\tau}$", "$x_{j+3\\tau}$"]
    for k, p in enumerate(pts):
        ax.annotate(labs[k], (tt[p], seg[p]), textcoords="offset points", xytext=offs[k], ha="center", fontsize=8)
    yb = seg.min() * 1.12
    ax.annotate("", xy=(tt[pts[1]], yb), xytext=(tt[pts[0]], yb), arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK))
    ax.text(tt[pts[1]] + 8, yb, "$\\tau_\\theta=11$ samples (43 ms)", ha="left", va="center", fontsize=8)
    ax.set_ylim(seg.min() * 1.3, seg.max() * 1.2)
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Theta-band signal ($\\mu$V)")
    panel(ax, "(a)", -0.1)
    # (b) the pattern of the marked samples and the two monotone patterns
    ax = axs[1]; ax.axis("off"); ax.set_xlim(0, 3.2); ax.set_ylim(0, 3)
    vals = seg[pts]
    rank = np.argsort(np.argsort(vals))
    def glyph(x0, y0, r, col, ttl):
        xs = x0 + np.arange(4) * 0.22; ys = y0 + np.array(r) * 0.17
        ax.plot(xs, ys, "-o", ms=2.5, color=col, lw=0.9)
        ax.text(x0 + 0.33, y0 - 0.2, ttl, ha="center", va="top", fontsize=8)
    glyph(0.15, 2.2, rank, D["pink"], "observed\n" + "(" + ",".join(str(int(v)) for v in rank) + ")")
    glyph(1.85, 2.2, [0, 1, 2, 3], D["mint"], "monotone\nincreasing")
    glyph(1.0, 0.75, [3, 2, 1, 0], D["mint"], "monotone\ndecreasing")
    panel(ax, "(b)", 0.08)
    # (c) band delays
    ax = axs[2]
    bands = ["delta", "theta", "alpha", "beta", "gamma"]; taus = [26, 11, 6, 3, 2]
    span = [3 * t / fs * 1000 for t in taus]
    cols = [P["blue"], P["mint"], P["peach"], P["lav"], P["pink"]]
    eds = [D["blue"], D["mint"], D["peach"], D["lav"], D["pink"]]
    ax.barh(range(5), span, color=cols, edgecolor=eds, lw=0.6)
    for k, (s, tt_) in enumerate(zip(span, taus)):
        ax.text(s + 8, k, f"$\\tau$={tt_}", va="center", fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(["$\\delta$ 1-4", "$\\theta$ 4-8", "$\\alpha$ 8-13", "$\\beta$ 13-30", "$\\gamma$ 30-45"])
    ax.invert_yaxis(); ax.set_xlabel("Pattern span $3\\tau_b$ (ms)"); ax.set_xlim(0, 400)
    panel(ax, "(c)", -0.25)
    save(fig, "fig03_ordinal")


# ----------------------------------------------------------------------------- Fig. 4 protocol
def fig_protocol():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9), gridspec_kw=dict(wspace=0.25))
    nS, nT = 8, 10
    rng = np.random.default_rng(3)
    for k, ax in enumerate(axs):
        ax.set_xlim(-0.6, nT); ax.set_ylim(-0.8, nS + 0.4); ax.set_aspect("equal"); ax.axis("off")
        for s in range(nS):
            ax.text(-0.35, nS - 1 - s + 0.4, f"S{s + 1}", ha="right", va="center", fontsize=8)
            for j in range(nT):
                if k == 0:
                    test = rng.random() < 0.1
                    c = P["pink"] if test else P["blue"]
                elif k == 1:
                    c = P["pink"] if s == 2 else P["blue"]
                else:
                    if s == 2:
                        c = P["pink"]
                    else:
                        inner = [0, 1, 0, 1, 2, 3, 2, 3][s]
                        c = P["butter"] if inner == 1 else P["blue"]
                ax.add_patch(mpatches.Rectangle((j, nS - 1 - s), 0.9, 0.85, fc=c, ec="white", lw=0.5))
                if k == 2 and j < 2:
                    ax.add_patch(mpatches.Rectangle((j, nS - 1 - s), 0.9, 0.85, fc="none", ec=D["mint"], lw=0.0, hatch="/////"))
        ttl = ["(a) Window-level 10-fold CV", "(b) Leave-one-subject-out", "(c) Nested LOSO (this study)"][k]
        ax.text(nT / 2 - 0.3, nS + 0.15, ttl, ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.text(nT / 2 - 0.3, -0.45, "recording time $\\rightarrow$", ha="center", va="center", fontsize=8)
    h = [mpatches.Patch(fc=P["blue"], label="training"), mpatches.Patch(fc=P["pink"], label="test"),
         mpatches.Patch(fc=P["butter"], label="inner validation"),
         mpatches.Patch(fc="white", ec=D["mint"], hatch="/////", label="first 60 min: label-free calibration")]
    fig.legend(handles=h, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.07), handlelength=1.4)
    save(fig, "fig04_protocol")


# ----------------------------------------------------------------------------- Fig. 5 per-subject
def fig_subjects(res):
    order = ["BP", "CONV+BP", "SP", "MSPE", "CONV+BP+align+pool+ctx", "MTS only", "MORSE"]
    per = {c: pd.read_csv(res / "per_subject" / f"{safe(c)}.csv").set_index("subject") for c in order}
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.35), gridspec_kw=dict(wspace=0.22))
    rng = np.random.default_rng(0)
    for ax, k, lab in zip(axs, ["auroc", "auprc"], ["AUROC", "AUPRC"]):
        data = [per[c][k].values for c in order]
        bp = ax.boxplot(data, positions=range(len(order)), widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        for p_, c in zip(bp["boxes"], order):
            p_.set_facecolor(lighten(METHOD[c][1], 0.3)); p_.set_edgecolor(METHOD[c][2]); p_.set_lw(0.7)
        jit = rng.uniform(-0.16, 0.16, len(per["MORSE"]))
        for i, c in enumerate(order):
            ax.scatter(i + jit, per[c][k].values, s=6, color=METHOD[c][2], alpha=0.8, lw=0, zorder=3)
            ax.scatter(i, per[c][k].mean(), marker="D", s=16, color="white", edgecolor=INK, lw=0.7, zorder=4)
        # connect MORSE and the strongest baseline per subject
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([METHOD[c][0].replace(" (MORSE protocol)", "$^\\ast$") for c in order], rotation=35, ha="right")
        ax.set_ylabel(lab)
        if k == "auroc":
            ax.axhline(0.5, ls=":", color=D["gray"], lw=0.6); ax.set_ylim(0.2, 1.02)
        else:
            ax.set_ylim(-0.02, 1.0)
        panel(ax, "(a)" if k == "auroc" else "(b)", -0.08)
    save(fig, "fig05_subjects")


# ----------------------------------------------------------------------------- Fig. 6 event curves
def fig_event_curves(res):
    cur = pd.read_csv(res / "paper" / "event_curves.csv")
    summ = pd.read_csv(res / "summary.csv").set_index("config")
    order = ["BP", "CONV+BP", "SP", "MSPE", "CONV+BP+align+pool+ctx", "MTS only", "MORSE"]
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    for c in order:
        d = cur[cur.config == c].sort_values(["fah", "evsen"])
        env = np.maximum.accumulate(d.evsen.values)
        ax.plot(d.fah.values, env, color=METHOD[c][2], lw=1.4 if c == "MORSE" else 0.9, label=METHOD[c][0])
        ax.plot(summ.loc[c, "op2_fah_pooled"], summ.loc[c, "op2_evsen_pooled"], "o", ms=4.5,
                mfc=METHOD[c][1], mec=METHOD[c][2], mew=0.8, zorder=4)
        ax.plot(summ.loc[c, "op1_fah_pooled"], summ.loc[c, "op1_evsen_pooled"], "s", ms=3.8,
                mfc=METHOD[c][1], mec=METHOD[c][2], mew=0.8, zorder=4)
    ax.axvline(1.0, ls=":", color=D["gray"], lw=0.6)
    ax.set_xscale("log"); ax.set_xlim(0.05, 30); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False alarms per hour (pooled)"); ax.set_ylabel("Event sensitivity (pooled)")
    ax.legend(loc="upper left", fontsize=8, handlelength=1.4)
    ax.text(0.98, 0.04, "circle: OP2, square: OP1\n(thresholds from inner CV)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8)
    save(fig, "fig06_event_curves")


# ----------------------------------------------------------------------------- Fig. 7 ablation
ABL = [("MORSE-noMTS", "without DRMS"), ("MORSE-noBP", "without band power"),
       ("MORSE-noMOP", "without ordinal patterns"), ("MORSE-MOP>MSPE", "ordinal patterns $\\rightarrow$ MSPE"),
       ("MORSE-noctx", "without context deviation"), ("MORSE-noalign", "without subject alignment"),
       ("MORSE-alignall", "alignment on whole recording$^\\dagger$"), ("MORSE-chan", "per-channel (no pooling)"),
       ("MTS only", "DRMS only"), ("MOP only", "ordinal patterns only"), ("MORSE+CONV", "+ conventional features")]


def fig_ablation(res):
    t = pd.read_csv(res / "paper" / "ablation_tests.csv").set_index("config")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.16))
    y = np.arange(len(ABL))[::-1]
    for ax, (k, lab) in zip(axs, [("auroc", "$\\Delta$ AUROC"), ("auprc", "$\\Delta$ AUPRC"), ("evsen_mean", "$\\Delta$ event sensitivity (OP2)")]):
        vals = np.array([t.loc[c, f"d_{k}"] for c, _ in ABL])
        sig = np.array([t.loc[c, f"p_{k}_holm"] < 0.05 if k != "evsen_mean" else False for c, _ in ABL])
        for yy, v, s in zip(y, vals, sig):
            base = P["pink"] if v > 0 else P["blue"]; edge = D["pink"] if v > 0 else D["blue"]
            ax.barh(yy, v, 0.68, color=base if s else lighten(base, 0.55), edgecolor=edge, lw=0.6)
            if s:
                ax.text(v + (0.004 if v > 0 else -0.004) * (3 if k == "evsen_mean" else 1), yy, "*",
                        va="center", ha="left" if v > 0 else "right", fontsize=9, color=edge)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_xlabel(lab)
        if k == "auroc":
            ax.set_yticks(y); ax.set_yticklabels([n for _, n in ABL])
        lim = np.abs(vals).max() * 1.35
        ax.set_xlim(-lim, lim * 0.6 if vals.max() < lim * 0.4 else lim)
    panel(axs[0], "(a)", -0.02); panel(axs[1], "(b)", -0.02); panel(axs[2], "(c)", -0.02)
    save(fig, "fig07_ablation")


# ----------------------------------------------------------------------------- Fig. 8 example
def fig_example(res):
    z = np.load(res / "paper" / "example_record.npz")
    on, off, t0 = float(z["onset"]), float(z["offset"]), int(z["t0"])
    raw = z["raw"]; ch = list(z["channels"])
    fig = plt.figure(figsize=(W2, 4.1))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0], hspace=0.42, left=0.08, right=0.99, top=0.97, bottom=0.12)
    ax = fig.add_subplot(gs[0])
    fs = 256
    a, b = on - 25, off + 15
    i0, i1 = int((a - t0) * fs), int((b - t0) * fs)
    tt = np.arange(i0, i1) / fs + t0 - on
    reg_of = {i: r for r, idx in {"LT": [0, 1, 2, 3], "LP": [4, 5, 6, 7], "RP": [8, 9, 10, 11], "RT": [12, 13, 14, 15], "MID": [16, 17]}.items() for i in idx}
    sc = 250.0
    for k in range(18):
        ax.plot(tt, raw[k, i0:i1] / sc - k, color=REGD[reg_of[k]], lw=0.35)
    ax.axvspan(0, off - on, color=P["rose"], alpha=0.5, lw=0)
    ax.set_yticks(-np.arange(18)); ax.set_yticklabels(ch, fontsize=8)
    ax.set_xlim(a - on, b - on); ax.set_ylim(-18, 1)
    ax.plot([b - on - 3, b - on - 3], [-17.6, -17.6 + 200 / sc], color=INK, lw=1)
    ax.text(b - on - 3.4, -17.6 + 100 / sc, "200 $\\mu$V", ha="right", va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_xlabel("Time from seizure onset (s)")
    panel(ax, "(a)", -0.04)
    ax = fig.add_subplot(gs[1])
    ws = z["win_start"] / 60.0; pr = z["prob"]
    ax.fill_between(ws, 0, z["label"], step="post", color=P["rose"], lw=0, label="annotated seizure")
    ax.plot(ws + 4 / 60, z["p_raw"], color=lighten(D["pink"], 0.55), lw=0.4, label="window probability")
    ax.plot(ws + 4 / 60, pr, color=D["pink"], lw=0.9, label="smoothed (12 s)")
    ax.axhline(float(z["op2"]), ls="--", color=D["lav"], lw=0.7, label=f"OP2 threshold ({float(z['op2']):.2f})")
    ax.set_xlim(0, ws.max() + 4 / 60); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Time in recording (min)"); ax.set_ylabel("$p$(seizure)")
    ax.legend(ncol=2, loc="upper left", handlelength=1.4)
    panel(ax, "(b)", -0.04)
    save(fig, "fig08_example")


# ----------------------------------------------------------------------------- Fig. 9 interpretation
def pretty(n):
    n = n.replace("ctx:", "$\\Delta$ ")
    rep = {"delta": "$\\delta$", "theta": "$\\theta$", "alpha": "$\\alpha$", "beta": "$\\beta$", "gamma": "$\\gamma$",
           "logabs": "log power", "rel": "rel. power", "occmax": "max occupancy", "occH": "occupancy entropy",
           "surgemax": "max surge", "surge": "mean surge", "stay": "stay prob.", " H": " entropy rate",
           "mono": "monotone frac.", "PE": "perm. entropy", "MTS": "DRMS"}
    for k, v in rep.items():
        n = n.replace(k, v)
    return n


def fig_interpret(res):
    es = pd.read_csv(res / "paper" / "effect_sizes.csv")
    pi = np.load(res / "paper" / "peri_ictal.npz", allow_pickle=True)
    cb = pd.read_csv(res / "paper" / "coef_blocks.csv", index_col=0)
    fig = plt.figure(figsize=(W2, 3.3))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.2, 0.75], hspace=0.55, wspace=1.0,
                          left=0.07, right=0.99, top=0.93, bottom=0.12)
    names = list(pi["names"]); pre = int(pi["pre"])
    tt = (np.arange(pi["median"].shape[0]) - pre) * 4
    sel = [("MTS theta surge", D["peach"]), ("MTS delta surge", D["pink"]),
           ("MTS theta occH", D["blue"]), ("MTS theta H", D["lav"]), ("MTS theta stay", D["mint"])]
    for j, grp in enumerate([sel[:2], sel[2:]]):
        ax = fig.add_subplot(gs[j, 0])
        for n, c in grp:
            i = names.index(n)
            ax.fill_between(tt, pi["q25"][:, i], pi["q75"][:, i], color=lighten(c, 0.7), lw=0)
            ax.plot(tt, pi["median"][:, i], color=c, lw=1, label=pretty(n).replace("DRMS ", ""))
        ax.axvline(0, color=INK, lw=0.6, ls=":")
        ax.set_ylabel("Aligned value")
        ax.set_ylim((-1, 5.2) if j == 0 else (-3.4, 1.6))
        ax.legend(loc="upper left" if j == 0 else "lower left", handlelength=1.2, borderaxespad=0.1, labelspacing=0.2)
        if j == 1:
            ax.set_xlabel("Time from onset (s)")
        else:
            panel(ax, "(a)", -0.25)
    # (b) top features by |median d|
    ax = fig.add_subplot(gs[:, 1])
    top = es.reindex(es.d_median.abs().sort_values(ascending=False).index).head(16)[::-1]
    cols = [P["pink"] if v > 0 else P["blue"] for v in top.d_median]
    eds = [D["pink"] if v > 0 else D["blue"] for v in top.d_median]
    ax.barh(range(len(top)), top.d_median, color=cols, edgecolor=eds, lw=0.5)
    for k, (v, a) in enumerate(zip(top.d_median, top.sign_agreement)):
        ax.text(v + (0.05 if v > 0 else -0.05), k, f"{a * 100:.0f}%", va="center", ha="left" if v > 0 else "right", fontsize=8)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([pretty(n) for n in top.feature], fontsize=8)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("Median Cohen's $d$ (ictal $-$ interictal)")
    lim = top.d_median.abs().max() * 1.18; ax.set_xlim(-lim if (top.d_median < 0).any() else 0, lim)
    panel(ax, "(b)", -0.02)
    # (c) coefficient shares
    ax = fig.add_subplot(gs[:, 2])
    order = ["MTS (level)", "MTS (context)", "BP (level)", "BP (context)", "MOP (level)", "MOP (context)"]
    labels = ["DRMS", "DRMS $\\Delta$", "BP", "BP $\\Delta$", "OP", "OP $\\Delta$"]
    cc = [P["mint"], lighten(P["mint"], 0.5), P["blue"], lighten(P["blue"], 0.5), P["peach"], lighten(P["peach"], 0.5)]
    ee = [D["mint"], D["mint"], D["blue"], D["blue"], D["peach"], D["peach"]]
    sh = [cb.loc[o, "share"] if o in cb.index else 0 for o in order]
    nfe = [int(cb.loc[o, "count"]) if o in cb.index else 0 for o in order]
    ax.bar(range(6), np.array(sh) * 100, color=cc, edgecolor=ee, lw=0.6)
    for k, (s, n) in enumerate(zip(sh, nfe)):
        ax.text(k, s * 100 + 0.8, f"{n}", ha="center", fontsize=8)
    ax.set_xticks(range(6)); ax.set_xticklabels(labels, rotation=60, ha="right")
    ax.set_ylabel("Share of $\\Sigma|w|$ (%)")
    pos = ax.get_position(); ax.set_position([pos.x0 - 0.07, pos.y0, pos.width + 0.04, pos.height])
    panel(ax, "(c)", -0.15)
    save(fig, "fig09_interpret")


# ----------------------------------------------------------------------------- Fig. 10 leakage
def fig_leakage(res):
    d = pd.read_csv(res / "leakage_demo.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W1, 2.3), gridspec_kw=dict(width_ratios=[2.2, 1], wspace=0.5))
    ax = axs[0]
    sets = ["SP", "BP", "MORSE features"]; clfs = ["1-NN", "LR"]
    x = 0; ticks = []; tl = []
    for s in sets:
        for c in clfs:
            a = d[(d.features == s) & (d.classifier == c) & d.protocol.str.startswith("10-fold")].bacc.iloc[0]
            b = d[(d.features == s) & (d.classifier == c) & d.protocol.str.startswith("LOSO")].bacc.iloc[0]
            ax.bar(x - 0.19, a, 0.36, color=P["peach"], edgecolor=D["peach"], lw=0.6)
            ax.bar(x + 0.19, b, 0.36, color=P["mint"], edgecolor=D["mint"], lw=0.6)
            ax.text(x, max(a, b) + 0.02, f"$-${(a - b) * 100:.0f}", ha="center", fontsize=8)
            ticks.append(x); tl.append(c.replace("1-NN", "NN"))
            x += 1
        from matplotlib.transforms import blended_transform_factory as btf
        ax.text(x - 1.5, -0.2, s.replace(" features", ""), transform=btf(ax.transData, ax.transAxes), ha="center", fontsize=8)
        x += 0.4
    ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=8)
    ax.set_ylim(0.5, 1.05); ax.set_ylabel("Balanced accuracy")
    ax.legend(handles=[mpatches.Patch(fc=P["peach"], ec=D["peach"], label="window-level 10-fold"),
                       mpatches.Patch(fc=P["mint"], ec=D["mint"], label="LOSO")], loc="lower left",
              bbox_to_anchor=(-0.05, 1.04), ncol=2, handlelength=1.2, columnspacing=0.8)
    panel(ax, "(a)", -0.12, 1.2)
    ax = axs[1]
    sid = d[d.protocol.str.startswith("subject")]
    ax.bar(range(3), sid.bacc.values, color=[P["peach"], P["blue"], P["pink"]], edgecolor=[D["peach"], D["blue"], D["pink"]], lw=0.6)
    ax.axhline(sid.chance.iloc[0], ls=":", color=D["gray"], lw=0.7)
    ax.set_xticks(range(3)); ax.set_xticklabels(["SP", "BP", "MORSE"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Subject-ID accuracy"); ax.set_ylim(0, 1)
    panel(ax, "(b)", -0.3, 1.2)
    save(fig, "fig10_leakage")


# ----------------------------------------------------------------------------- supplementary
def figS_heatmap(res):
    summ = pd.read_csv(res / "summary.csv")
    M = []; names = []
    for c in summ.config:
        df = pd.read_csv(res / "per_subject" / f"{safe(c)}.csv").set_index("subject")
        M.append(df.auprc); names.append(c)
    M = pd.concat(M, axis=1); M.columns = names
    for k, ttl, fn in [("auprc", "AUPRC", "figS1_auprc_heatmap"), ("auroc", "AUROC", "figS2_auroc_heatmap")]:
        M = pd.concat([pd.read_csv(res / "per_subject" / f"{safe(c)}.csv").set_index("subject")[k] for c in names], axis=1)
        M.columns = names
        fig, ax = plt.subplots(figsize=(W2, 4.6))
        im = ax.imshow(M.T.values, aspect="auto", cmap=SEQ if k == "auprc" else SEQ2, vmin=0 if k == "auprc" else 0.4, vmax=1)
        ax.set_xticks(range(len(M))); ax.set_xticklabels(M.index, rotation=90, fontsize=8)
        ax.set_yticks(range(len(names))); ax.set_yticklabels([n.replace("MTS", "DRMS").replace("MOP", "OP").replace(">", " to ") for n in names], fontsize=8)
        for i in range(len(names)):
            for j in range(len(M)):
                v = M.iloc[j, i]
                ax.text(j, i, f"{v:.2f}"[1:] if v < 1 else "1", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.75 else INK)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label(ttl)
        ax.spines[:].set_visible(False)
        save(fig, fn)


def figS_events(res):
    df = pd.read_csv(res / "per_subject" / "MORSE.csv")
    fig, axs = plt.subplots(2, 1, figsize=(W2, 2.9), sharex=True, gridspec_kw=dict(hspace=0.15))
    x = np.arange(len(df))
    for op, off, c, e in [("op1", -0.2, P["blue"], D["blue"]), ("op2", 0.2, P["pink"], D["pink"])]:
        axs[0].bar(x + off, df[f"{op}_det"] / df[f"{op}_nsz"], 0.38, color=c, edgecolor=e, lw=0.5, label=op.upper())
        axs[1].bar(x + off, df[f"{op}_fa"] / df[f"{op}_hours"], 0.38, color=c, edgecolor=e, lw=0.5)
    axs[0].set_ylabel("Event sensitivity"); axs[0].legend(ncol=2, loc="upper right", bbox_to_anchor=(1, 1.2))
    axs[1].set_yscale("symlog", linthresh=0.1); axs[1].set_ylabel("FA/h")
    axs[1].set_xticks(x); axs[1].set_xticklabels(df.subject, rotation=90, fontsize=8)
    for k, n in enumerate(df.op2_nsz):
        axs[0].text(k, 1.03, str(n), ha="center", fontsize=8)
    axs[0].set_ylim(0, 1.12)
    save(fig, "figS3_morse_events")


def figS_effects(res):
    es = pd.read_csv(res / "paper" / "effect_sizes.csv").set_index("feature")
    bands = ["delta", "theta", "alpha", "beta", "gamma"]
    feats = ["H", "stay", "occmax", "occH", "surge", "surgemax"]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 1.9), gridspec_kw=dict(wspace=0.35))
    for ax, pre, ttl in zip(axs, ["", "ctx:"], ["level", "context deviation"]):
        M = np.array([[es.loc[f"{pre}MTS {b} {f}", "d_median"] for f in feats] for b in bands])
        im = ax.imshow(M, cmap=DIV, vmin=-1.5, vmax=1.5)
        for i in range(5):
            for j in range(6):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(6)); ax.set_xticklabels(["entropy\nrate", "stay\nprob.", "max\nocc.", "occ.\nentropy", "mean\nsurge", "max\nsurge"], fontsize=8)
        ax.set_yticks(range(5)); ax.set_yticklabels(["$\\delta$", "$\\theta$", "$\\alpha$", "$\\beta$", "$\\gamma$"])
        ax.set_title(f"DRMS, {ttl}"); ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01); cb.set_label("median $d$")
    save(fig, "figS4_drms_effects")


def figS_curves_ablation(res):
    """Window-level threshold sweep of the ablations is not stored; plot OP1/OP2 points."""
    summ = pd.read_csv(res / "summary.csv")
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for _, r in summ.iterrows():
        isM = r.config.startswith("MORSE") or r.config.endswith("only")
        c, e = (P["pink"], D["pink"]) if isM else (P["blue"], D["blue"])
        ax.plot(r.op2_fah_pooled, r.op2_evsen_pooled, "o", ms=4, mfc=c, mec=e, mew=0.6)
        if r.config in ("MORSE", "BP", "SP", "CONV+BP+align+pool+ctx", "MORSE-alignall", "MORSE-noMTS"):
            ax.annotate(r.config.replace("MTS", "DRMS"), (r.op2_fah_pooled, r.op2_evsen_pooled), fontsize=8, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("FA/h at OP2 (pooled)"); ax.set_ylabel("Event sensitivity at OP2 (pooled)")
    save(fig, "figS5_op2_all")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    OUT = a.out; OUT.mkdir(parents=True, exist_ok=True)
    jobs = dict(workflow=lambda: fig_workflow(a.res), drms=lambda: fig_drms(a.res), ordinal=lambda: fig_ordinal(a.res),
                protocol=fig_protocol, subjects=lambda: fig_subjects(a.res),
                curves=lambda: fig_event_curves(a.res), ablation=lambda: fig_ablation(a.res),
                example=lambda: fig_example(a.res), interpret=lambda: fig_interpret(a.res),
                leakage=lambda: fig_leakage(a.res), heat=lambda: figS_heatmap(a.res),
                sevents=lambda: figS_events(a.res), seffects=lambda: figS_effects(a.res),
                sop2=lambda: figS_curves_ablation(a.res))
    for k, f in jobs.items():
        if a.only and k not in a.only:
            continue
        f()


if __name__ == "__main__":
    main()
