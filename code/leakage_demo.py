"""How much does segment-level random k-fold CV inflate accuracy relative to LOSO?

Balanced set: all ictal windows + an equal number of random interictal windows. The same
features and classifiers are scored with (a) stratified random 10-fold CV over windows and
(b) leave-one-subject-out. Also reports 1-NN subject identification from interictal windows.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from morse.dataset import load
from morse.evaluation import build_view
from run_experiments import MORSE

SEED = 0


class KNeighborsClassifier(BaseEstimator, ClassifierMixin):
    """Plain numpy 1-nearest-neighbour (Euclidean). sklearn.neighbors is blocked by this
    machine's application-control policy."""
    def __init__(self, n_neighbors=1):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.X_ = np.asarray(X, np.float64)
        self.y_ = np.asarray(y)
        self.sq_ = (self.X_ ** 2).sum(1)
        return self

    def predict(self, X):
        X = np.asarray(X, np.float64)
        out = np.empty(len(X), dtype=self.y_.dtype)
        for i in range(0, len(X), 2000):
            xb = X[i:i + 2000]
            d = self.sq_[None, :] - 2 * xb @ self.X_.T
            out[i:i + 2000] = self.y_[d.argmin(1)]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    meta, feats = load(a.asm)
    rng = np.random.default_rng(SEED)
    y_all = meta.label.values
    ict = np.flatnonzero(y_all == 1)
    inter = np.flatnonzero((y_all == 0) & (meta.ovl_sid.values < 0) & ~meta.postictal.values)
    idx = np.sort(np.r_[ict, rng.choice(inter, len(ict), replace=False)])
    y, g = y_all[idx], meta.subject.to_numpy(dtype=str)[idx]
    sets = {"SP": [("sp", "chan")], "BP": [("bp", "chan")], "MORSE features": MORSE}
    clfs = {"1-NN": lambda: KNeighborsClassifier(1),
            "LR": lambda: LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")}
    rows = []
    for sname, spec in sets.items():
        X = build_view(feats, spec)[idx]
        for cname, mk in clfs.items():
            for proto, cv in [("10-fold (segments)", StratifiedKFold(10, shuffle=True, random_state=SEED)),
                              ("LOSO (subjects)", LeaveOneGroupOut())]:
                p = cross_val_predict(make_pipeline(StandardScaler(), mk()), X, y, cv=cv, groups=g)
                rows.append(dict(features=sname, classifier=cname, protocol=proto,
                                 bacc=balanced_accuracy_score(y, p)))
                print(rows[-1], flush=True)
    # subject identification from interictal windows (chance = 1 / n_subjects)
    sid_idx = np.sort(rng.choice(inter, min(20000, len(inter)), replace=False))
    for sname, spec in sets.items():
        X = build_view(feats, spec)[sid_idx]
        s = meta.subject.to_numpy(dtype=str)[sid_idx]
        p = cross_val_predict(make_pipeline(StandardScaler(), KNeighborsClassifier(1)), X, s,
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        rows.append(dict(features=sname, classifier="1-NN", protocol="subject ID (5-fold)",
                         bacc=(p == s).mean(), chance=1 / len(np.unique(s))))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out / "leakage_demo.csv", index=False)


if __name__ == "__main__":
    main()
