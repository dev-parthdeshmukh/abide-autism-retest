"""Stronger features with the same leak-free splits.

Plan fixed before looking at any score:
  primary   = combined  (equal-weight Pearson + tangent + Tangent Pearson kernels, linear SVM)
  secondary = each feature alone, and combined plus age and sex
Head motion is deliberately left out as an input, because it is a scan artefact.
The tangent reference, centring, scaling and C all come from training people only.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import SVC

import data

GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def shrunk_corr(x):
    """Ledoit-Wolf correlation of the columns of x. Constant columns stay finite."""
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd > 1e-8, sd, 1.0)
    c = ledoit_wolf(z)[0]
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def eig_apply(S, f):
    w, V = np.linalg.eigh(S)
    return (V * f(np.maximum(w, 1e-8))[..., None, :]) @ np.swapaxes(V, -1, -2)


def matrices(ids):
    """Per-person matrices. Nothing here is shared between people."""
    cache = data.DATA / "spd.npz"
    if cache.exists():
        z = np.load(cache)
        return z["first"], z["second"]
    first = np.stack([shrunk_corr(np.loadtxt(data.DATA / "rois" / f"{i}.1D")) for i in ids])
    second = np.stack([shrunk_corr(c) for c in first])
    np.savez(cache, first=first, second=second)
    return first, second


def tangent(S, logs, fit):
    """Tangent vectors at the log-Euclidean mean of the fitting people."""
    ref = _expm(logs[fit].mean(0))
    white = eig_apply(ref, lambda w: w ** -0.5)
    T = eig_apply(white @ S @ white, np.log)
    iu = np.triu_indices(S.shape[1], 1)
    return np.c_[T[:, iu[0], iu[1]] * np.sqrt(2), np.diagonal(T, axis1=1, axis2=2)].astype(np.float32)


def _expm(L):
    w, V = np.linalg.eigh(L)
    return (V * np.exp(w)) @ V.T


def kernel(F, fit):
    """Linear kernel, centred and scaled with the fitting people only."""
    F = F - F[fit].mean(0)
    K = (F @ F.T).astype(np.float64)
    return K / np.mean(np.diag(K)[fit])


def fit_predict(K, y, fit, te, groups):
    """Choose C by inner cross-validation on training people, then score the test people."""
    cv = (GroupKFold(5).split(fit, y[fit], groups[fit]) if groups is not None
          else StratifiedKFold(5, shuffle=True, random_state=0).split(fit, y[fit]))
    acc = np.zeros(len(GRID))
    for a, b in cv:
        a, b = fit[a], fit[b]
        for j, C in enumerate(GRID):
            m = SVC(C=C, kernel="precomputed").fit(K[np.ix_(a, a)], y[a])
            acc[j] += (m.predict(K[np.ix_(b, a)]) == y[b]).sum()
    m = SVC(C=GRID[int(acc.argmax())], kernel="precomputed").fit(K[np.ix_(fit, fit)], y[fit])
    return m.decision_function(K[np.ix_(te, fit)])


def main(design):
    X, table = data.load()
    y, site = table.asd.to_numpy(), table.site.to_numpy()
    first, second = matrices(table.id)
    logs = [eig_apply(S, np.log) for S in (first, second)]
    demo = np.c_[table.age, table.male].astype(float)
    Z = np.arctanh(np.clip(X, -0.999, 0.999))
    splits = ([(0, *s) for s in data.leave_site_out(table)] if design == "loso"
              else [(r, *s) for r in range(3) for s in data.kfold(table, r)])
    rows = []
    for rep, name, tr, va, te in splits:
        fit = np.sort(np.r_[tr, va])
        assert not set(fit) & set(te)
        Ks = {"pearson": kernel(Z, fit), "tangent": kernel(tangent(first, logs[0], fit), fit),
              "tangent_pearson": kernel(tangent(second, logs[1], fit), fit)}
        Ks["combined"] = sum(Ks.values()) / 3
        Ks["combined_age_sex"] = Ks["combined"] + 0.1 * kernel((demo - demo[fit].mean(0)) / demo[fit].std(0), fit)
        for m, K in Ks.items():
            s = fit_predict(K, y, fit, te, site if design == "loso" else None)
            rows += [(m, rep, name, i, y[i], q, int(q > 0)) for i, q in zip(te, s)]
        print(design, rep, name, flush=True)
    p = pd.DataFrame(rows, columns=["model", "repeat", "split", "idx", "y", "score", "pred"])
    p.to_csv(data.ROOT / "results" / f"improved_{design}.csv", index=False)
    p["ok"] = p.y == p.pred
    print(p.groupby("model").ok.mean().round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
