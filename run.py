"""Run the experiments. Predictions are appended as they finish, so a stopped run can resume."""
import argparse
import csv
import time

import numpy as np

import data
import models as M

DNN = {
    "dnn_random": dict(),
    "dnn_released_pretrain": dict(pretrain=M.RELEASED),
    "dnn_modern_pretrain": dict(pretrain=M.MODERN),
    "dnn_modern_leaky": dict(pretrain=M.MODERN, leaky=True),
}
SIMPLE = ["svm_same_split", "svm_refit", "pheno_only"]


def splits(table, design, repeats):
    if design == "kfold":
        for r in range(repeats):
            for name, *s in data.kfold(table, seed=r):
                yield r, name, s
    else:
        fn = data.leave_site_out if design == "loso" else data.released_code_site_out
        for name, *s in fn(table):
            yield 0, name, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design", choices=["kfold", "loso", "released"])
    ap.add_argument("--models", nargs="+", default=SIMPLE + list(DNN))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()

    X, table = data.load()
    y = table.asd.to_numpy()
    K = (X @ X.T).astype(np.float64)
    out = data.ROOT / "results" / (a.out or f"pred_{a.design}.csv")
    new = not out.exists()
    done = set()
    if not new:
        with open(out, newline="") as f:
            done = {(r["model"], int(r["repeat"]), r["split"]) for r in csv.DictReader(f)}
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "repeat", "split", "idx", "y", "score", "pred"])
        for n, (rep, name, (tr, va, te)) in enumerate(splits(table, a.design, a.repeats)):
            if a.limit and n >= a.limit:
                break
            for m in a.models:
                if (m, rep, name) in done:
                    continue
                t = time.time()
                if m in DNN:
                    s = M.fit_dnn(X, y, tr, va, te, seed=1000 * rep + n, **DNN[m])
                    p = (s > 0.5).astype(int)
                else:
                    s = (M.fit_pheno(table, y, tr, va, te) if m == "pheno_only"
                         else M.fit_svm(K, y, tr, va, te, refit=m == "svm_refit"))
                    p = (s > 0).astype(int)
                w.writerows([m, rep, name, i, y[i], f"{q:.5f}", z] for i, q, z in zip(te, s, p))
                f.flush()
                print(f"{a.design} r{rep} {name} {m}: acc {np.mean(p == y[te]):.3f} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
