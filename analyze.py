"""Summarise saved predictions into tables, tests and charts."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as tdist
from sklearn.metrics import roc_auc_score

import data

RES = data.ROOT / "results"
NAMES = {
    "pheno_only": "Age, sex, motion, site only",
    "svm_same_split": "Linear SVM (same training people as network)",
    "svm_refit": "Linear SVM",
    "dnn_random": "Network, no pretraining",
    "dnn_released_pretrain": "Network, authors' pretraining",
    "dnn_modern_pretrain": "Network, modern pretraining",
    "dnn_modern_leaky": "Network, pretraining saw test scans",
    "combined": "Combined features",
    "combined_age_sex": "Combined features + age, sex",
}
# Heinsfeld et al. Table 3 (network, leave-site-out accuracy)
PAPER = dict(CALTECH=.68, CMU=.66, KKI=.67, LEUVEN=.65, MAX_MUN=.68, NYU=.66, OHSU=.64, OLIN=.64, PITT=.66,
             SBL=.66, SDSU=.63, STANFORD=.66, TRINITY=.65, UCLA=.66, UM=.64, USM=.64, YALE=.64)


def load(design):
    p = pd.read_csv(RES / f"pred_{design}.csv")
    extra = RES / f"improved_{design}.csv"
    if extra.exists():
        e = pd.read_csv(extra)
        p = pd.concat([p, e[e.model.isin(list(NAMES))]], ignore_index=True)
    p["ok"] = (p.y == p.pred).astype(float)
    return p


def summary(p, boots=2000):
    """Mean accuracy with a 95% interval from resampling people."""
    rng = np.random.default_rng(0)
    rows = []
    for m in [k for k in NAMES if k in set(p.model)]:
        g = p[p.model == m]
        per = g.groupby("idx").ok.mean().to_numpy()
        b = per[rng.integers(0, len(per), (boots, len(per)))].mean(1)
        auc = np.mean([roc_auc_score(q.y, q.score) for _, q in g.groupby("repeat")])
        rows.append(dict(model=NAMES[m], accuracy=per.mean(), low=np.quantile(b, .025), high=np.quantile(b, .975),
                         sens_autism=g[g.y == 1].ok.mean(), spec_control=g[g.y == 0].ok.mean(), auc=auc))
    return pd.DataFrame(rows).round(3)


def corrected_t(p, a, b, k=10):
    """Nadeau-Bengio corrected t-test on repeated k-fold accuracies."""
    w = p.pivot_table(index=["repeat", "split"], columns="model", values="ok")
    d = (w[a] - w[b]).to_numpy()
    se = np.sqrt(d.var(ddof=1) * (1 / len(d) + 1 / (k - 1)))
    return d.mean(), 2 * tdist.sf(abs(d.mean() / se), len(d) - 1)


def mcnemar(p, a, b):
    w = p.pivot(index="idx", columns="model", values="ok")
    x, y = int(((w[a] == 1) & (w[b] == 0)).sum()), int(((w[a] == 0) & (w[b] == 1)).sum())
    return (w[a] - w[b]).mean(), binomtest(x, x + y).pvalue


def main():
    _, table = data.load()
    kf, lo, rel = load("kfold"), load("loso"), load("released")
    out = {"kfold": summary(kf), "loso": summary(lo)}
    for k, v in out.items():
        v.to_csv(RES / f"table_{k}.csv", index=False)
        print(k, "\n", v.to_string(index=False), "\n")

    pairs = [("dnn_random", "svm_refit"), ("dnn_random", "svm_same_split"), ("dnn_released_pretrain", "dnn_random"),
             ("dnn_modern_pretrain", "dnn_random"), ("dnn_modern_leaky", "dnn_modern_pretrain"), ("svm_refit", "pheno_only"),
             ("combined", "dnn_random"), ("combined", "svm_refit"), ("combined_age_sex", "dnn_random"), ("combined_age_sex", "svm_refit")]
    tests = [dict(design=n, a=NAMES[a], b=NAMES[b], diff=f(p, a, b)[0], p=f(p, a, b)[1])
             for n, p, f in (("kfold", kf, corrected_t), ("loso", lo, mcnemar)) for a, b in pairs]
    tests = pd.DataFrame(tests).round(4)
    tests.to_csv(RES / "table_tests.csv", index=False)
    print(tests.to_string(index=False), "\n")

    rel["split"] = rel.split.str.split("/").str[0]
    sites = pd.DataFrame({"n": table.site.value_counts(), "paper": pd.Series(PAPER)})
    for m in ("svm_refit", "dnn_random"):
        sites[f"true_{m}"] = lo[lo.model == m].groupby("split").ok.mean()
        sites[f"released_{m}"] = rel[rel.model == m].groupby("split").ok.mean()
    sites = sites.sort_values("true_dnn_random")
    sites.round(3).to_csv(RES / "table_sites.csv")
    print(sites.round(2).to_string(), "\n", sites.std().round(3).to_dict())
    # How far apart would site accuracies be by luck alone, if every site were truly 65%?
    rng = np.random.default_rng(0)
    sd = np.std(rng.binomial(sites.n.to_numpy(), .65, (20000, len(sites))) / sites.n.to_numpy(), axis=1, ddof=1)
    luck = dict(paper_sd=float(sites.paper.std()), chance_sd_mean=float(sd.mean()), chance_sd_min=float(sd.min()),
                p_as_small=float((sd <= sites.paper.std()).mean()))
    print(luck)
    (RES / "site_spread.json").write_text(json.dumps(luck, indent=1))

    sex = table.male.to_numpy()
    for m in ("svm_refit", "dnn_random", "pheno_only"):
        g = lo[lo.model == m]
        print(m, "unseen-site accuracy male", round(g.ok[sex[g.idx] == 1].mean(), 3), "female", round(g.ok[sex[g.idx] == 0].mean(), 3))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 5.6))
    yy = np.arange(len(sites))
    ax.hlines(yy, sites.true_dnn_random, sites.released_dnn_random, color="#cfcfcf", lw=2, zorder=1)
    ax.scatter(sites.released_dnn_random, yy, color="#8a8a8a", s=34, label="Authors' public code (left-out site never tested)", zorder=2)
    ax.scatter(sites.paper, yy, facecolors="none", edgecolors="#333", s=46, label="Published Table 3", zorder=3)
    ax.scatter(sites.true_dnn_random, yy, color="#0b6bcb", s=44, label="Our retest (tested on the left-out site)", zorder=4)
    ax.axvline(.5, color="#999", lw=1, ls=":")
    ax.set_yticks(yy, [f"{s} (n={n})" for s, n in zip(sites.index, sites.n)])
    ax.set_xlabel("Accuracy")
    ax.set_title("Accuracy at a truly unseen site varies far more than published", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.11), ncol=1)
    fig.savefig(RES / "fig_sites.png", dpi=170, bbox_inches="tight")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, sharex=True)
    for ax, (k, title) in zip(axes, (("kfold", "Mixed sites (10-fold, 3 repeats)"), ("loso", "Unseen sites"))):
        v = out[k].iloc[::-1].reset_index(drop=True)
        col = ["#8a8a8a" if "only" in m else "#e07b00" if "SVM" in m or "Combined" in m else "#0b6bcb" for m in v.model]
        ax.errorbar(v.accuracy, v.index, xerr=[v.accuracy - v.low, v.high - v.accuracy], fmt="none", ecolor="#aaa")
        ax.scatter(v.accuracy, v.index, color=col, zorder=3)
        for i, acc in enumerate(v.accuracy):
            ax.text(acc, i + .18, f"{acc:.1%}", ha="center", fontsize=8.5)
        ax.axvline(530 / 1035, color="#999", lw=1, ls=":")
        ax.set_yticks(v.index, v.model)
        ax.set_ylim(-.5, len(v) - .3)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Accuracy (95% interval)")
    fig.text(0.99, -0.02, "Dotted line: always guess control (51.2%)", ha="right", fontsize=8.5, color="#555")
    fig.tight_layout()
    fig.savefig(RES / "fig_models.png", dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    main()
