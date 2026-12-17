"""Our paper 1 model (combined connectivity + age, sex) for the test UI."""
import hashlib
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import improve  # noqa: E402

IU = np.triu_indices(200, 1)
DEMO_WEIGHT = 0.1
HEAVY = threading.Lock()  # one heavy job at a time keeps memory use low


@lru_cache(maxsize=1)
def base():
    """Load features and matrices once per process."""
    X, t = data.load()
    first, second = improve.matrices(t.id)
    logs = [improve.eig_apply(S, np.log) for S in (first, second)]
    return X, t, first, second, logs


def tangent(S, white):
    T = improve.eig_apply(white @ S @ white, np.log)
    return np.c_[T[:, IU[0], IU[1]] * np.sqrt(2), np.diagonal(T, axis1=1, axis2=2)].astype(np.float32)


def parse_timeseries(text):
    rows = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    ts = np.array(rows, dtype=float)
    if ts.ndim != 2 or ts.shape[1] != 200:
        raise ValueError(f"Expected 200 columns (CC200 atlas), got {ts.shape[1] if ts.ndim == 2 else 0}.")
    if ts.shape[0] < 50:
        raise ValueError(f"Expected at least 50 time points, got {ts.shape[0]}.")
    return ts


def file_hash(text):
    return hashlib.sha1(parse_timeseries(text).round(4).tobytes()).hexdigest()


class FinalModel:
    """Trained on all 1,035 people. Only for scoring new scans."""

    def __init__(self):
        X, t, first, second, logs = base()
        self.table, y, site = t, t.asd.to_numpy(), t.site.to_numpy()
        self.white, feats = [], [np.arctanh(np.clip(X, -0.999, 0.999))]
        for S, L in zip((first, second), logs):
            ref = improve._expm(L.mean(0))
            W = improve.eig_apply(ref, lambda w: w ** -0.5)
            self.white.append(W)
            feats.append(tangent(S, W))
        demo = np.c_[t.age, t.male].astype(float)
        self.dmu, self.dsd = demo.mean(0), demo.std(0)
        feats.append((demo - self.dmu) / self.dsd)
        self.mu = [F.mean(0) for F in feats]
        self.F = [(F - m).astype(np.float32) for F, m in zip(feats, self.mu)]
        self.scale = [float(np.mean(np.einsum("ij,ij->i", F, F))) for F in self.F]
        K = self.kernel(self.F)
        acc = np.zeros(len(improve.GRID))
        for a, b in GroupKFold(5).split(K, y, site):
            for j, C in enumerate(improve.GRID):
                m = SVC(C=C, kernel="precomputed").fit(K[np.ix_(a, a)], y[a])
                acc[j] += (m.predict(K[np.ix_(b, a)]) == y[b]).sum()
        self.C = improve.GRID[int(acc.argmax())]
        self.svm = SVC(C=self.C, kernel="precomputed").fit(K, y)
        self.hashes = {}
        for i in t.id:
            self.hashes[file_hash((data.DATA / "rois" / f"{i}.1D").read_text())] = i

    def kernel(self, Fq):
        Kc = sum(Fq[i].astype(np.float64) @ self.F[i].T.astype(np.float64) / self.scale[i] for i in range(3)) / 3
        return Kc + DEMO_WEIGHT * (Fq[3] @ self.F[3].T) / self.scale[3]

    def score(self, text, age, male):
        ts = parse_timeseries(text)
        first = improve.shrunk_corr(ts)
        second = improve.shrunk_corr(first)
        z = np.arctanh(np.clip(data.connectivity(ts), -0.999, 0.999))[None]
        raw = [z, tangent(first[None], self.white[0]), tangent(second[None], self.white[1]),
               (np.array([[age, male]], float) - self.dmu) / self.dsd]
        Fq = [(F - m).astype(np.float32) for F, m in zip(raw, self.mu)]
        s = float(self.svm.decision_function(self.kernel(Fq))[0])
        return s, ts.shape[0], self.hashes.get(file_hash(text))


def live_site_test(site_name):
    """Retrain without one site and predict it, exactly as improve.py does."""
    X, t, first, second, logs = base()
    y, site = t.asd.to_numpy(), t.site.to_numpy()
    demo = np.c_[t.age, t.male].astype(float)
    Z = np.arctanh(np.clip(X, -0.999, 0.999))
    for name, tr, va, te in data.leave_site_out(t):
        if name != site_name:
            continue
        fit = np.sort(np.r_[tr, va])
        K = (improve.kernel(Z, fit) + improve.kernel(improve.tangent(first, logs[0], fit), fit)
             + improve.kernel(improve.tangent(second, logs[1], fit), fit)) / 3
        K = K + DEMO_WEIGHT * improve.kernel((demo - demo[fit].mean(0)) / demo[fit].std(0), fit)
        s = improve.fit_predict(K, y, fit, te, site)
        return pd.DataFrame({"idx": te, "score": s, "pred": (s > 0).astype(int)})
    raise KeyError(site_name)
