"""Load ABIDE I connectivity features and build leak-free splits."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def connectivity(ts):
    """Upper triangle of the Pearson matrix. Constant regions become 0, as in the original code."""
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(ts.T))
    return corr[np.triu_indices(corr.shape[0], k=1)].astype(np.float32)


def load():
    """Return (features, table). In the table, asd is 1 for autism and 0 for control."""
    df = pd.read_csv(DATA / "phenotypic.csv")
    df = df[df.FILE_ID != "no_filename"].reset_index(drop=True)
    out = pd.DataFrame({
        "id": df.FILE_ID,
        "asd": (df.DX_GROUP == 1).astype(int),  # ABIDE codes 1 = autism, 2 = control
        "site": [re.sub(r"_\d$", "", s) for s in df.SITE_ID],  # 20 scans sites merged to 17, as in the paper
        "age": df.AGE_AT_SCAN.astype(float),
        "male": (df.SEX == 1).astype(int),
        "fd": df.func_mean_fd.astype(float),
    })
    cache = DATA / "cc200_corr.npy"
    if cache.exists():
        X = np.load(cache)
    else:
        X = np.stack([connectivity(np.loadtxt(DATA / "rois" / f"{i}.1D")) for i in out.id])
        np.save(cache, X)
    assert len(X) == len(out) and np.isfinite(X).all()
    return X, out


def _split_valid(idx, strat, seed):
    """Hold out 33% of the training people for model selection, as the original code does."""
    counts = pd.Series(strat[idx]).value_counts()
    s = strat[idx] if counts.min() >= 2 else None
    tr, va = train_test_split(idx, test_size=0.33, random_state=seed, stratify=s)
    return tr, va


def kfold(table, seed, k=10):
    """Mixed-site k-fold, stratified by site and diagnosis."""
    strat = (table.site + "_" + table.asd.astype(str)).to_numpy()
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    for i, (rest, te) in enumerate(skf.split(strat, strat)):
        tr, va = _split_valid(rest, strat, seed)
        yield f"fold{i}", tr, va, te


def leave_site_out(table, seed=0):
    """Train on all other sites and test on the left-out site."""
    strat = (table.site + "_" + table.asd.astype(str)).to_numpy()
    for site in sorted(table.site.unique()):
        te = np.flatnonzero(table.site == site)
        rest = np.flatnonzero(table.site != site)
        tr, va = _split_valid(rest, strat, seed)
        yield site, tr, va, te


def released_code_site_out(table, seed=0, k=5):
    """Reproduce the released code: drop a site, then run k-fold on the REMAINING sites.

    The dropped site is never tested, so this does not measure unseen-site accuracy.
    """
    for site in sorted(table.site.unique()):
        keep = np.flatnonzero(table.site != site)
        for name, tr, va, te in kfold(table.iloc[keep].reset_index(drop=True), seed, k):
            yield f"{site}/{name}", keep[tr], keep[va], keep[te]
