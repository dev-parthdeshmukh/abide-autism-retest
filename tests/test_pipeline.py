import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
import models as M


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 240
    y = np.tile([0, 1], n // 2)
    X = rng.normal(0, 0.3, (n, 300)).astype(np.float32)
    X[:, :30] += (y[:, None] * 0.4).astype(np.float32)
    t = pd.DataFrame(dict(asd=y, site=np.repeat(list("ABCD"), n // 4), age=rng.uniform(8, 30, n),
                          male=rng.integers(0, 2, n), fd=rng.uniform(0, 1, n)))
    return X, y, t


def test_connectivity_matches_numpy_and_handles_constant_region():
    ts = np.random.default_rng(1).normal(size=(50, 4))
    assert np.allclose(data.connectivity(ts)[0], np.corrcoef(ts[:, 0], ts[:, 1])[0, 1])
    ts[:, 2] = 1.0
    assert np.isfinite(data.connectivity(ts)).all()


@pytest.mark.parametrize("fn", [data.kfold, data.leave_site_out, data.released_code_site_out])
def test_splits_never_overlap(toy, fn):
    for _, tr, va, te in fn(toy[2], 0):
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))


def test_kfold_tests_everyone_once(toy):
    te = np.concatenate([s[3] for s in data.kfold(toy[2], 0)])
    assert sorted(te) == list(range(len(toy[2])))


def test_loso_tests_only_the_left_out_site(toy):
    site = toy[2].site.to_numpy()
    for name, tr, va, te in data.leave_site_out(toy[2]):
        assert set(site[te]) == {name} and name not in set(site[np.r_[tr, va]])


def test_released_design_never_tests_the_dropped_site(toy):
    site = toy[2].site.to_numpy()
    for name, tr, va, te in data.released_code_site_out(toy[2]):
        assert name.split("/")[0] not in set(site[np.r_[tr, va, te]])


def test_test_labels_cannot_change_predictions(toy):
    X, y, t = toy
    _, tr, va, te = next(iter(data.kfold(t, 0)))
    y2 = y.copy()
    y2[te] = 1 - y2[te]
    K = (X @ X.T).astype(float)
    for f in (lambda q: M.fit_svm(K, q, tr, va, te, True), lambda q: M.fit_pheno(t, q, tr, va, te),
              lambda q: M.fit_dnn(X, q, tr, va, te, 0)):
        assert np.allclose(f(y), f(y2), atol=1e-3)


def test_only_leaky_pretraining_depends_on_other_test_scans(toy):
    X, y, t = toy
    _, tr, va, te = next(iter(data.kfold(t, 0)))
    X2 = X.copy()
    X2[te[1:]] += 5.0  # change every test person except the first
    run = lambda Z, leaky: M.fit_dnn(Z, y, tr, va, te, 0, M.MODERN, leaky)[0]
    assert abs(run(X, False) - run(X2, False)) < 1e-3
    assert abs(run(X, True) - run(X2, True)) > 1e-3


def test_models_learn_signal_and_not_noise(toy):
    X, y, t = toy
    rng = np.random.default_rng(3)
    for labels, lo, hi in ((y, 0.8, 1.01), (rng.permutation(y), 0.3, 0.7)):
        K = (X @ X.T).astype(float)
        svm, dnn = [], []
        for _, tr, va, te in data.kfold(t, 0, 5):
            svm += list((M.fit_svm(K, labels, tr, va, te, True) > 0) == labels[te])
            dnn += list((M.fit_dnn(X, labels, tr, va, te, 0) > 0.5) == labels[te])
        assert lo <= np.mean(svm) <= hi and lo <= np.mean(dnn) <= hi


def test_pretraining_does_not_collapse():
    """Guards against saturated units, which once made the network score everyone the same."""
    X, table = data.load()
    _, tr, va, te = next(iter(data.leave_site_out(table)))
    s = M.fit_dnn(X, table.asd.to_numpy(), tr, va, te, 0, M.MODERN)
    assert s.std() > 0.05
