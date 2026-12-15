"""Heinsfeld network (PyTorch port) and simple baselines. Every fit uses train/valid only."""
import math

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- network
def _uniform(a, b, c=6.0):
    lim = c / math.sqrt(a + b)
    return ((torch.rand(a, b, device=DEV) * 2 - 1) * lim).requires_grad_()


def _zeros(n):
    return torch.zeros(n, device=DEV, requires_grad=True)


def _sparsity(h, p=0.2, coeff=0.5):
    q = h.abs().mean(0).clamp(1e-6, 1 - 1e-6)
    return coeff * (p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))).sum()


def pretrain_layer(X, Xval, size, cfg):
    """Train one denoising autoencoder and return the encoder with the best validation cost."""
    d = X.shape[1]
    W, b, V, c = _uniform(d, size, cfg.get("init", 6.0)), _zeros(size), _uniform(size, d, cfg.get("init", 6.0)), _zeros(d)
    params = [W, b, V, c]
    opt = torch.optim.Adam(params, cfg["lr"]) if cfg["adam"] else torch.optim.SGD(params, cfg["lr"])

    def cost(x):
        if cfg["adam"]:  # standard masking noise
            noisy = x * (torch.rand_like(x) > cfg["corruption"])
        else:  # released code: multiply by U(0, 1 - corruption)
            noisy = x * torch.rand_like(x) * (1 - cfg["corruption"])
        h = torch.tanh(noisy @ W + b)
        out = torch.sqrt(((x - (h @ V + c)) ** 2).mean())
        return out + _sparsity(h) if cfg["sparse"] else out

    best, keep = float("inf"), (W.detach().clone(), b.detach().clone())
    bs = cfg["batch"]
    for _ in range(cfg["epochs"]):
        for i in range(len(X) // bs):
            opt.zero_grad(set_to_none=True)
            cost(X[i * bs:(i + 1) * bs]).backward()
            opt.step()
        with torch.no_grad():
            v = cost(Xval).item()
        if v < best:
            best, keep = v, (W.detach().clone(), b.detach().clone())
    return keep


# Settings from the released nn.py
RELEASED = [
    dict(lr=1e-4, corruption=0.7, epochs=700, batch=100, sparse=True, adam=False),
    dict(lr=1e-4, corruption=0.9, epochs=2000, batch=10, sparse=False, adam=False),
]
# A modern optimiser, so that pretraining has a fair chance to help
MODERN = [
    dict(lr=1e-4, corruption=0.2, epochs=100, batch=100, sparse=False, adam=True, init=1.0),
    dict(lr=1e-4, corruption=0.3, epochs=100, batch=100, sparse=False, adam=True),
]


def fit_dnn(X, y, tr, va, te, seed, pretrain=None, leaky=False):
    """Return P(autism) for the test people.

    leaky=True lets PRETRAINING see unlabelled test scans. It exists only to measure that effect.
    """
    torch.manual_seed(seed)
    Xt = torch.as_tensor(X, device=DEV)
    if pretrain is not None and pretrain[0]["adam"]:
        # Without centring, Adam drives every tanh unit into saturation and all people look the same
        Xt = Xt - Xt[tr].mean(0)
        Xt = Xt / Xt[tr].std()
    xtr, xva, xte = Xt[tr], Xt[va], Xt[te]
    ytr = torch.as_tensor(y[tr], device=DEV)
    yva = torch.as_tensor(y[va], device=DEV)
    d, s1, s2 = X.shape[1], 1000, 600

    if pretrain is None:
        W1, b1, W2, b2 = _uniform(d, s1), _zeros(s1), _uniform(s1, s2), _zeros(s2)
    else:
        pool = torch.cat([xtr, xte])[torch.randperm(len(tr) + len(te), device=DEV)] if leaky else xtr
        W1, b1 = pretrain_layer(pool, xva, s1, pretrain[0])
        W2, b2 = pretrain_layer(torch.tanh(pool @ W1 + b1), torch.tanh(xva @ W1 + b1), s2, pretrain[1])
        for p in (W1, b1, W2, b2):
            p.requires_grad_()
    W3, b3 = _uniform(s2, 2, 3.0), _zeros(2)
    params = [W1, b1, W2, b2, W3, b3]
    opt = torch.optim.SGD(params, lr=5e-4, momentum=0.1)

    def forward(x, train=False):
        h = torch.nn.functional.dropout(torch.tanh(x @ W1 + b1), 0.4, train)  # keep 0.6
        h = torch.nn.functional.dropout(torch.tanh(h @ W2 + b2), 0.2, train)  # keep 0.8
        return h @ W3 + b3

    best, keep, bs = -1.0, None, 10
    for epoch in range(100):
        opt.param_groups[0]["momentum"] = 0.1 + 0.8 * epoch / 100
        for i in range(len(tr) // bs):
            opt.zero_grad(set_to_none=True)
            sl = slice(i * bs, (i + 1) * bs)
            torch.nn.functional.cross_entropy(forward(xtr[sl], True), ytr[sl]).backward()
            opt.step()
        if epoch > 20:
            with torch.no_grad():
                acc = (forward(xva).argmax(1) == yva).float().mean().item()
                if acc > best:
                    best, keep = acc, forward(xte).softmax(1)[:, 1].cpu().numpy()
    return keep


# ---------------------------------------------------------------- baselines
def _svm_scores(K, y, fit, ev, C):
    m = SVC(C=C, kernel="precomputed").fit(K[np.ix_(fit, fit)], y[fit])
    return m.decision_function(K[np.ix_(ev, fit)])


def fit_svm(K, y, tr, va, te, refit):
    """Linear SVM. C is picked on the validation people. refit=True then trains on train+valid."""
    grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    accs = [((_svm_scores(K, y, tr, va, C) > 0) == y[va]).mean() for C in grid]
    C = grid[int(np.argmax(accs))]
    return _svm_scores(K, y, np.r_[tr, va] if refit else tr, te, C)


def pheno_matrix(table, fit):
    """Age, sex, head motion and site. Sites and fill values come from the fitting people only."""
    fd = table.fd.fillna(table.fd.iloc[fit].median())
    sites = sorted(table.site.iloc[fit].unique())
    onehot = np.stack([(table.site == s).to_numpy(float) for s in sites], 1)
    return np.c_[table.age, table.age ** 2, table.male, fd, onehot]


def fit_pheno(table, y, tr, va, te):
    fit = np.r_[tr, va]
    P = pheno_matrix(table, fit)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(P[fit], y[fit])
    return m.decision_function(P[te])
