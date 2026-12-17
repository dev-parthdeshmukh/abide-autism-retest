"""Local test UI for the paper 1 model. Run: python app/server.py, then open http://localhost:8765"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve

import model as M

HERE = Path(__file__).resolve().parent
RES = M.ROOT / "results"
MODELS = {"ours": ("combined_age_sex", "Ours: combined connectivity + age, sex"),
          "svm": ("svm_refit", "Linear SVM (Pearson)"),
          "network": ("dnn_random", "Heinsfeld network")}
STATE = {"final": None, "error": None, "started": time.time()}


def load_predictions():
    _, t = M.data.load()
    ours = pd.read_csv(RES / "improved_loso.csv")
    rest = pd.read_csv(RES / "pred_loso.csv")
    p = pd.concat([ours, rest], ignore_index=True)
    p = p[p.model.isin([v[0] for v in MODELS.values()])].copy()
    p["ok"] = (p.y == p.pred).astype(int)
    p = p.merge(t[["id", "site", "age", "male"]].reset_index().rename(columns={"index": "idx"}), on="idx")
    return t, p


TABLE, PRED = load_predictions()
OURS = PRED[PRED.model == "combined_age_sex"]


def metrics(g):
    tp = int(((g.y == 1) & (g.pred == 1)).sum()); tn = int(((g.y == 0) & (g.pred == 0)).sum())
    fp = int(((g.y == 0) & (g.pred == 1)).sum()); fn = int(((g.y == 1) & (g.pred == 0)).sum())
    auc = float(roc_auc_score(g.y, g.score)) if g.y.nunique() == 2 else None
    return dict(n=len(g), accuracy=float(g.ok.mean()), sensitivity=tp / max(tp + fn, 1),
                specificity=tn / max(tn + fp, 1), auc=auc, tp=tp, tn=tn, fp=fp, fn=fn)


def overview(key):
    g = PRED[PRED.model == MODELS[key][0]]
    sites = [dict(site=s, **metrics(q)) for s, q in g.groupby("site")]
    return dict(model=MODELS[key][1], overall=metrics(g), sites=sorted(sites, key=lambda r: -r["accuracy"]),
                models={k: v[1] for k, v in MODELS.items()})


def site_detail(key, site):
    g = PRED[(PRED.model == MODELS[key][0]) & (PRED.site == site)].sort_values("score")
    people = [dict(idx=int(r.idx), id=r.id, age=round(float(r.age), 1), sex="M" if r.male else "F",
                   truth="ASD" if r.y else "Control", predicted="ASD" if r.pred else "Control",
                   score=round(float(r.score), 3), correct=bool(r.ok)) for r in g.itertuples()]
    return dict(site=site, metrics=metrics(g), people=people)


def compare():
    """Everything the Compare models tab draws, from saved leave-one-site-out predictions."""
    rng = np.random.default_rng(0)
    ref = PRED[PRED.model == MODELS["ours"][0]].set_index("idx").sort_index()
    draws = rng.integers(0, len(ref), (2000, len(ref)))
    models, sites = [], {}
    for key, (name, label) in MODELS.items():
        g = PRED[PRED.model == name].set_index("idx").loc[ref.index]
        ok = g.ok.to_numpy()
        boot = ok[draws].mean(1)
        fpr, tpr, _ = roc_curve(g.y, g.score)
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(300, len(fpr))).astype(int))
        lo, hi = np.quantile(g.score, [0.01, 0.99])
        edges = np.linspace(lo, hi, 25)
        clipped = g.score.clip(lo, hi)
        hist = {c: np.histogram(clipped[g.y == v], edges)[0].tolist() for c, v in (("asd", 1), ("control", 0))}
        vs = None
        if key != "ours":
            a = int(((ref.ok == 1) & (g.ok == 0)).sum()); b = int(((ref.ok == 0) & (g.ok == 1)).sum())
            vs = dict(ours_only=a, other_only=b, p=float(binomtest(a, a + b).pvalue), diff=float(ref.ok.mean() - g.ok.mean()))
        models.append(dict(key=key, label=label, **metrics(g.reset_index()), low=float(np.quantile(boot, .025)),
                           high=float(np.quantile(boot, .975)), roc=dict(fpr=fpr[keep].round(4).tolist(), tpr=tpr[keep].round(4).tolist()),
                           hist=dict(edges=edges.round(4).tolist(), threshold=0.5 if key == "network" else 0.0, **hist),
                           score_kind="P(ASD)" if key == "network" else "SVM score", vs_ours=vs))
        for s, q in g.groupby("site"):
            sites.setdefault(s, dict(site=s, n=len(q)))[key] = float(q.ok.mean())
    return dict(models=models, sites=sorted(sites.values(), key=lambda r: -r["ours"]))


COMPARE = compare()


def reliability(score, k=150):
    d = (OURS.score.abs() - abs(score)).abs().to_numpy()
    near = OURS.iloc[np.argsort(d)[:k]]
    return dict(accuracy=float(near.ok.mean()), n=len(near), low=float(near.score.abs().min()), high=float(near.score.abs().max()))


def build_final():
    try:
        with M.HEAVY:
            STATE["final"] = M.FinalModel()
    except Exception as e:  # shown in the UI
        STATE["error"] = repr(e)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self.send((HERE / "index.html").read_bytes(), ctype="text/html; charset=utf-8")
            if u.path == "/api/status":
                return self.send(dict(ready=STATE["final"] is not None, error=STATE["error"],
                                      C=getattr(STATE["final"], "C", None), seconds=round(time.time() - STATE["started"])))
            if u.path == "/api/overview":
                return self.send(overview(q.get("model", "ours")))
            if u.path == "/api/compare":
                return self.send(COMPARE)
            if u.path == "/api/site":
                return self.send(site_detail(q.get("model", "ours"), q["name"]))
            if u.path == "/api/examples":
                rows = TABLE.reset_index()[["index", "id", "site", "age", "male", "asd"]]
                return self.send([dict(idx=int(r.index), id=r.id, site=r.site, age=float(r.age), sex="M" if r.male else "F",
                                       truth="ASD" if r.asd else "Control") for r in rows.itertuples()])
            if u.path == "/api/example":
                i = int(q["idx"]); r = TABLE.iloc[i]
                return self.send(dict(text=(M.data.DATA / "rois" / f"{r.id}.1D").read_text(), age=float(r.age),
                                      sex="M" if r.male else "F", id=r.id))
            if u.path == "/api/live":
                site = q["name"]; t0 = time.time()
                with M.HEAVY:
                    live = M.live_site_test(site)
                saved = OURS[OURS.site == site].set_index("idx").loc[live.idx]
                live["y"] = saved.y.to_numpy()
                live["ok"] = (live.y == live.pred).astype(int)
                return self.send(dict(site=site, seconds=round(time.time() - t0, 1), metrics=metrics(live),
                                      agreement=float((live.pred.to_numpy() == saved.pred.to_numpy()).mean())))
            self.send({"error": "not found"}, 404)
        except Exception as e:
            self.send({"error": str(e)}, 400)

    def do_POST(self):
        try:
            if urlparse(self.path).path != "/api/predict":
                return self.send({"error": "not found"}, 404)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            final = STATE["final"]
            if final is None:
                return self.send({"error": "The model is still loading. Try again in a few seconds."}, 503)
            s, n_tp, seen = final.score(body["text"], float(body["age"]), 1 if body["sex"] == "M" else 0)
            truth = None
            if seen:
                truth = "ASD" if int(TABLE.set_index("id").loc[seen, "asd"]) else "Control"
            self.send(dict(score=s, predicted="ASD" if s > 0 else "Control", timepoints=n_tp,
                           in_training=seen, truth=truth, reliability=reliability(s)))
        except Exception as e:
            self.send({"error": str(e)}, 400)


if __name__ == "__main__":
    threading.Thread(target=build_final, daemon=True).start()
    print("Serving on http://localhost:8765", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
