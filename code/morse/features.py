"""Feature extractors. Every function takes the preprocessed record x (C, N) and returns an
array with one row per non-overlapping 4-s window: (n_windows, C, k) for channel-wise
features, (n_windows, k) for montage-level features.

Baselines
  bp    log absolute + relative band power (Welch)                         10 / channel
  conv  line length, variance, Hjorth mob./compl., skew, kurt., ZCR, TEO    8 / channel
  sp    Spider Pattern (UP+DOWN 32-bin histogram, sqrt), S=8, W=25          32 / channel
  opf   ordinal-pattern histogram, broadband, m=4, tau=1                    24 / channel
  opms  multiscale permutation entropy, broadband, m=4, tau in {1,2,4,8,16}  5 / channel
MORSE blocks
  mop   band-adaptive ordinal patterns: per band, m=4 with delay matched to the band
        period; normalised permutation entropy and monotone-pattern fraction  10 / channel
  mts   dominant-region Markov transition states on causally normalised band
        envelopes (5 regions x 5 bands)                                     30 / record
"""
from __future__ import annotations

from itertools import permutations

import numpy as np
from scipy import signal, stats

from .data import FS, WIN, REGIONS

BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}
BP_EDGES = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
M_ORD = 4
N_PAT = 24
# delay so that the pattern span (m-1)*tau covers ~3/4 of the band's centre period
BAND_TAU = {b: max(1, int(round(FS / (M_ORD * (lo + hi) / 2)))) for b, (lo, hi) in BANDS.items()}
_SOS_BANDS = {b: signal.butter(4, e, btype="bandpass", fs=FS, output="sos") for b, e in BANDS.items()}
EPS = 1e-12


def _windows(x):
    nw = x.shape[1] // WIN
    return x[:, : nw * WIN].reshape(x.shape[0], nw, WIN), nw


# ----------------------------------------------------------------------------- baselines
def band_power(x):
    xw, nw = _windows(x)
    f, p = signal.welch(xw, fs=FS, nperseg=FS, noverlap=FS // 2, axis=-1)  # 1 Hz bins
    df = f[1] - f[0]
    pw = np.stack([p[..., (f >= lo) & (f < hi)].sum(-1) * df for lo, hi in BP_EDGES], -1)
    tot = pw.sum(-1, keepdims=True)
    out = np.concatenate([np.log(pw + EPS), pw / (tot + EPS)], -1)  # (C, nw, 10)
    return out.transpose(1, 0, 2)


def conventional(x):
    xw, nw = _windows(x)
    d1 = np.diff(xw, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = xw.var(-1), d1.var(-1), d2.var(-1)
    mob = np.sqrt(v1 / (v0 + EPS))
    comp = np.sqrt(v2 / (v1 + EPS)) / (mob + EPS)
    ll = np.log(np.abs(d1).mean(-1) + EPS)
    xc = xw - xw.mean(-1, keepdims=True)
    zcr = (np.diff(np.signbit(xc), axis=-1) != 0).mean(-1)
    teo = xw[..., 1:-1] ** 2 - xw[..., :-2] * xw[..., 2:]
    out = np.stack([ll, np.log(v0 + EPS), mob, comp, stats.skew(xw, axis=-1),
                    stats.kurtosis(xw, axis=-1), zcr, np.log(np.abs(teo).mean(-1) + EPS)], -1)
    return out.transpose(1, 0, 2)


def spider_pattern(x, S=8):
    """Spider Pattern on the first-difference signal (per channel), as specified in the
    original SP papers: W = 3S+1, two data-dependent spokes, ternary coding of five edge
    differences against the signed adaptive threshold T = d_{j+W-1}; UP and DOWN 5-bit codes;
    32-bin histogram H_up + H_down per window, normalised, square-root stabilised."""
    W = 3 * S + 1
    C, N = x.shape
    nw = N // WIN
    out = np.zeros((nw, C, 32), dtype=np.float64)
    pw = 2 ** np.arange(5)
    for c in range(C):
        d = np.diff(x[c])
        dw = np.lib.stride_tricks.sliding_window_view(d, W)
        nstart = min(dw.shape[0], nw * WIN)
        dw = dw[:nstart]
        outer = np.array(dw[:, :S])
        pa = outer.argmax(1)                       # largest spoke (first index on ties)
        outer[np.arange(nstart), pa] = -np.inf
        pb = outer.argmax(1)                       # second largest
        E = np.stack([pa, pa + S, pa + 2 * S, pb + 2 * S, pb + S, pb], 1)
        v = np.take_along_axis(dw, E, axis=1)
        e = np.diff(v, axis=1)
        T = dw[:, W - 1][:, None]
        up = e >= T
        down = (~up) & (e <= -T)
        cu = (up * pw).sum(1)
        cd = (down * pw).sum(1)
        win = np.arange(nstart) // WIN
        h = (np.bincount(win * 32 + cu, minlength=nw * 32)
             + np.bincount(win * 32 + cd, minlength=nw * 32)).reshape(nw, 32)
        out[:, c] = np.sqrt(h / (2.0 * np.maximum(h.sum(1, keepdims=True) / 2, 1)))
    return out


# ordinal patterns of order 4 from the six pairwise comparisons (ties -> earlier index first)
_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
_LUT = np.full(64, -1, dtype=np.int64)
for _k, _perm in enumerate(permutations(range(4))):
    _vals = np.array(_perm)
    _code = sum(int(_vals[i] > _vals[j]) << b for b, (i, j) in enumerate(_PAIRS))
    _LUT[_code] = _k
_MONO = [_LUT[0], _LUT[63]]


def ordinal_codes(x1d, tau):
    n = x1d.shape[0] - 3 * tau
    a = [x1d[k * tau: k * tau + n] for k in range(4)]
    code = np.zeros(n, dtype=np.int64)
    for b, (i, j) in enumerate(_PAIRS):
        code |= (a[i] > a[j]).astype(np.int64) << b
    return _LUT[code]


def ordinal_hist(x, tau):
    C, N = x.shape
    nw = N // WIN
    out = np.zeros((nw, C, N_PAT))
    for c in range(C):
        k = ordinal_codes(x[c], tau)
        n = min(k.shape[0], nw * WIN)
        win = np.arange(n) // WIN
        out[:, c] = np.bincount(win * N_PAT + k[:n], minlength=nw * N_PAT).reshape(nw, N_PAT)
    return out / np.maximum(out.sum(-1, keepdims=True), 1)


def perm_entropy(h):
    return -(h * np.log(h + EPS)).sum(-1) / np.log(N_PAT)


def op_fixed(x):
    return ordinal_hist(x, 1)


def op_multiscale(x):
    return np.stack([perm_entropy(ordinal_hist(x, t)) for t in (1, 2, 4, 8, 16)], -1)


# ----------------------------------------------------------------------------- MORSE
def band_signals(x):
    return {b: signal.sosfiltfilt(sos, x, axis=-1) for b, sos in _SOS_BANDS.items()}


def morse_op(xb):
    feats = []
    for b in BANDS:
        h = ordinal_hist(xb[b], BAND_TAU[b])
        feats += [perm_entropy(h), h[..., _MONO].sum(-1)]
    return np.stack(feats, -1)  # (nw, C, 10)


def morse_mts(xb, block=16, ref_windows=75):
    """Dominant-region Markov states. Band envelopes (Hilbert) are averaged within each
    region and block-averaged to 16 Hz. Each region is normalised by the median of its
    own window-medians over the preceding ref_windows windows (5 min; causal, label-free).
    The state at each 1/16 s step is the region with the largest normalised envelope."""
    names = list(REGIONS)
    R = len(names)
    feats = []
    for b in BANDS:
        env = np.abs(signal.hilbert(xb[b], axis=-1))
        nw = env.shape[1] // WIN
        env = env[:, : nw * WIN]
        reg = np.stack([env[REGIONS[r]].mean(0) for r in names])            # (R, N)
        reg = reg.reshape(R, -1, block).mean(-1)                             # (R, Nb)
        bpw = WIN // block                                                   # blocks / window
        wmed = np.median(reg.reshape(R, nw, bpw), -1)                        # (R, nw)
        ref = np.empty_like(wmed)
        for w in range(nw):
            lo = max(0, w - ref_windows)
            ref[:, w] = np.median(wmed[:, lo:w], 1) if w > 0 else wmed[:, 0]
        z = reg.reshape(R, nw, bpw) / (ref[:, :, None] + EPS)               # (R, nw, bpw)
        st = z.argmax(0)                                                     # (nw, bpw)
        surge = np.log(z.max(0) + EPS)                                       # (nw, bpw)
        # transition counts within each window
        idx = (np.arange(nw)[:, None] * R * R + st[:, :-1] * R + st[:, 1:]).ravel()
        cnt = np.bincount(idx, minlength=nw * R * R).reshape(nw, R, R).astype(float)
        rows = cnt.sum(-1)
        P = (cnt + 0.5) / (rows[..., None] + 0.5 * R)
        pi = rows / rows.sum(-1, keepdims=True)
        h_rate = -(pi * (P * np.log(P)).sum(-1)).sum(-1) / np.log(R)
        stay = np.trace(cnt, axis1=1, axis2=2) / rows.sum(-1)
        occ = np.stack([(st == r).mean(1) for r in range(R)], 1)
        occ_max = occ.max(1)
        occ_ent = -(occ * np.log(occ + EPS)).sum(1) / np.log(R)
        feats += [h_rate, stay, occ_max, occ_ent, surge.mean(1), surge.max(1)]
    return np.stack(feats, -1)  # (nw, 30)


def extract_all(x):
    """x: preprocessed (18, N). Returns dict of float32 arrays."""
    xb = band_signals(x)
    out = {
        "bp": band_power(x), "conv": conventional(x), "sp": spider_pattern(x),
        "opf": op_fixed(x), "opms": op_multiscale(x),
        "mop": morse_op(xb), "mts": morse_mts(xb),
    }
    return {k: np.nan_to_num(v).astype(np.float32) for k, v in out.items()}
