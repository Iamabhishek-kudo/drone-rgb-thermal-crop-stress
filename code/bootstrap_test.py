"""
Step 5 (optional): is the difference between two models real or just luck?
Scene-level (cluster) bootstrap: resample the 375 scenes with replacement 1000 times,
recompute AUC of each model on the pooled out-of-fold predictions, and report the
95 % interval of the AUC difference. If the interval does not contain 0, the difference
is unlikely to be due to which scenes happened to be in the dataset.
Usage: python bootstrap_test.py
"""
import argparse, json, os
import numpy as np
from sklearn.metrics import roc_auc_score


def main(a):
    d = np.load(a.data); y = (d["frac"] >= a.thr).astype(int); img = d["img"].astype(int)
    P = {n: np.load(os.path.join(a.res, f)) for n, f in
         [("CNN-RGB", "pred_rgb.npy"), ("CNN-Thermal", "pred_thermal.npy"), ("CNN-EarlyFusion", "pred_fusion.npy")]}
    P["CNN-LateFusion"] = (P["CNN-RGB"] + P["CNN-Thermal"]) / 2
    pairs = [("CNN-RGB", "CNN-Thermal"), ("CNN-EarlyFusion", "CNN-RGB"), ("CNN-EarlyFusion", "CNN-LateFusion")]
    idx_of = [np.where(img == s)[0] for s in range(img.max() + 1)]
    rng = np.random.default_rng(a.seed); diffs = {p: [] for p in pairs}
    for _ in range(a.n):
        idx = np.concatenate([idx_of[s] for s in rng.integers(0, len(idx_of), len(idx_of))])
        auc = {n: roc_auc_score(y[idx], p[idx]) for n, p in P.items()}
        for p in pairs: diffs[p].append(auc[p[0]] - auc[p[1]])
    out = {}
    for (m1, m2), v in diffs.items():
        v = np.array(v); lo, hi = np.percentile(v, [2.5, 97.5])
        d0 = roc_auc_score(y, P[m1]) - roc_auc_score(y, P[m2])
        out[f"{m1} - {m2}"] = dict(diff=float(d0), ci95=[float(lo), float(hi)])
        print(f"AUC({m1}) - AUC({m2}) = {d0:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    json.dump(out, open(os.path.join(a.res, "bootstrap.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patches.npz"); ap.add_argument("--res", default="results")
    ap.add_argument("--thr", type=float, default=0.02); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
