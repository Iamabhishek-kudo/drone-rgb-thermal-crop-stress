"""
Step 2: simple, explainable baseline.
Hand-made features per patch + Random Forest, same 3 scene-block folds as the CNN.
  RGB features    : mean/std of R,G,B, Excess Green (ExG = 2g - r - b) mean/std/p90,
                    share of green pixels (ExG > 0.05), mean HSV saturation and value.
  Thermal features: the thermal JPEG is a colour palette (hot = bright/yellow, cool = dark/purple).
                    We use palette brightness (luma) mean/std/p10/p50/p90 and R,G,B means.
                    NOTE: these are relative brightness values, not calibrated temperature.
Usage: python baseline_rf.py
"""
import argparse, json, os
import numpy as np, cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, accuracy_score


def rgb_feats(p):
    x = p.astype(np.float32) / 255.0
    s = x.sum(2) + 1e-6
    r, g, b = x[..., 0] / s, x[..., 1] / s, x[..., 2] / s
    exg = 2 * g - r - b
    hsv = cv2.cvtColor(p, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    f = [x[..., c].mean() for c in range(3)] + [x[..., c].std() for c in range(3)]
    f += [exg.mean(), exg.std(), np.percentile(exg, 90), (exg > 0.05).mean(), hsv[..., 1].mean(), hsv[..., 2].mean()]
    return f


def tir_feats(p):
    x = p.astype(np.float32) / 255.0
    luma = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    return [luma.mean(), luma.std(), *np.percentile(luma, [10, 50, 90])] + [x[..., c].mean() for c in range(3)]


def main(a):
    d = np.load(a.data)
    y = (d["frac"] >= a.thr).astype(int)
    fold_of = np.minimum(d["img"].astype(int) // 125, 2)
    FR = np.array([rgb_feats(p) for p in d["rgb"]]); FT = np.array([tir_feats(p) for p in d["tir"]])
    sets = {"rgb": FR, "thermal": FT, "fusion": np.hstack([FR, FT])}
    os.makedirs(a.out, exist_ok=True); allres = {}
    for name, X in sets.items():
        preds = np.zeros(len(y)); res = []
        for k in range(3):
            tr, te = fold_of != k, fold_of == k
            rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                        n_jobs=-1, random_state=a.seed).fit(X[tr], y[tr])
            p = rf.predict_proba(X[te])[:, 1]; preds[te] = p; yh = p >= 0.5
            res.append(dict(fold=k, acc=accuracy_score(y[te], yh), bacc=balanced_accuracy_score(y[te], yh),
                            f1=f1_score(y[te], yh), auc=roc_auc_score(y[te], p)))
        np.save(os.path.join(a.out, f"pred_rf_{name}.npy"), preds)
        allres[name] = res
        print(name, {m: round(float(np.mean([r[m] for r in res])), 3) for m in ["acc", "bacc", "f1", "auc"]})
    json.dump(dict(args=vars(a), results=allres), open(os.path.join(a.out, "rf_results.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patches.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--thr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
