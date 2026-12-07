"""
Step 4: collect all results into tables and figures.
 - mean +- std over the 3 folds for every model (RF and CNN; RGB, thermal, early fusion)
 - late fusion = average of the RGB-CNN and thermal-CNN probabilities
 - recall split by stress severity (mild: 2-10 % of the patch marked, severe: >=10 %)
 - a "trivial" baseline: the share of green pixels in the RGB patch (no learning at all).
   Stress is only marked on plants, so a patch with more plants is more likely to be "stressed".
   Any useful model must beat this number.
 - AUC on vegetated patches only (green share >= 10 %), to check that models detect stress
   and not only "is there a plant here"
 - AUC on "vine-row-like" patches only: some plants AND bare soil in the patch
   (5 % <= green share < 50 % and >= 30 % reddish soil pixels). Many stressed patches
   are trees and shrubs around the vineyard; this subset is mostly vine rows.
 - ROC curves figure and example patches figure
Usage: python evaluate.py
"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, accuracy_score, roc_curve, precision_score, recall_score


def metrics(y, p):
    yh = p >= 0.5
    return dict(acc=accuracy_score(y, yh), bacc=balanced_accuracy_score(y, yh), prec=precision_score(y, yh, zero_division=0),
                rec=recall_score(y, yh), f1=f1_score(y, yh), auc=roc_auc_score(y, p))


def main(a):
    d = np.load(a.data); frac = d["frac"]; y = (frac >= a.thr).astype(int)
    fold_of = np.minimum(d["img"].astype(int) // 125, 2)
    R = a.res; preds = {}
    for name, f in [("RF-RGB", "pred_rf_rgb.npy"), ("RF-Thermal", "pred_rf_thermal.npy"), ("RF-Fusion", "pred_rf_fusion.npy"),
                    ("CNN-RGB", "pred_rgb.npy"), ("CNN-Thermal", "pred_thermal.npy"), ("CNN-EarlyFusion", "pred_fusion.npy")]:
        if os.path.exists(os.path.join(R, f)): preds[name] = np.load(os.path.join(R, f))
    x = d["rgb"].astype(np.float32) / 255.0; ssum = x.sum(-1) + 1e-6
    green = ((2 * x[..., 1] - x[..., 0] - x[..., 2]) / ssum > 0.05).mean((1, 2))
    preds = {"GreenShare (no learning)": green, **preds}
    veg = green >= 0.10
    soil = ((x[..., 0] > x[..., 1] + 15 / 255) & (x[..., 0] > x[..., 2] + 25 / 255)).mean((1, 2))
    vine = (green >= 0.05) & (green < 0.50) & (soil >= 0.30)
    if "CNN-RGB" in preds and "CNN-Thermal" in preds:
        preds["CNN-LateFusion"] = (preds["CNN-RGB"] + preds["CNN-Thermal"]) / 2
    table = {}
    for name, p in preds.items():
        per = [metrics(y[fold_of == k], p[fold_of == k]) for k in range(3)]
        row = {m: (float(np.mean([r[m] for r in per])), float(np.std([r[m] for r in per]))) for m in per[0]}
        mild = (frac >= a.thr) & (frac < 0.10); severe = frac >= 0.10
        row["rec_mild"] = float((p[mild] >= 0.5).mean()); row["rec_severe"] = float((p[severe] >= 0.5).mean())
        row["n_mild"], row["n_severe"] = int(mild.sum()), int(severe.sum())
        row["auc_veg"] = [float(roc_auc_score(y[(fold_of == k) & veg], p[(fold_of == k) & veg])) for k in range(3)]
        row["auc_veg"] = (float(np.mean(row["auc_veg"])), float(np.std(row["auc_veg"])))
        av = [float(roc_auc_score(y[(fold_of == k) & vine], p[(fold_of == k) & vine])) for k in range(3)]
        row["auc_vine"] = (float(np.mean(av)), float(np.std(av)))
        table[name] = row
    json.dump(dict(thr=a.thr, n=int(len(y)), pos_rate=float(y.mean()), table=table), open(os.path.join(R, "summary.json"), "w"), indent=1)
    print(f"N={len(y)} positives={y.sum()} ({100*y.mean():.1f}%)  vegetated patches={veg.sum()} (positives {100*y[veg].mean():.1f}%)  vine-row-like patches={vine.sum()} (positives {100*y[vine].mean():.1f}%)")
    print(f"{'model':24s} {'Acc':>12s} {'BalAcc':>12s} {'Prec':>12s} {'Recall':>12s} {'F1':>12s} {'AUC':>12s} {'AUC-veg':>12s} {'AUC-vine':>12s} {'Rec-mild':>9s} {'Rec-sev':>8s}")
    for n, r in table.items():
        print(f"{n:24s} " + " ".join(f"{r[m][0]:.3f}±{r[m][1]:.3f}" for m in ["acc", "bacc", "prec", "rec", "f1", "auc", "auc_veg", "auc_vine"]) +
              f" {r['rec_mild']:9.3f} {r['rec_severe']:8.3f}")
    # ROC figure (pooled out-of-fold predictions)
    plt.figure(figsize=(3.5, 3.2))
    for n in ["CNN-RGB", "CNN-Thermal", "CNN-EarlyFusion", "CNN-LateFusion", "RF-RGB", "RF-Thermal", "GreenShare (no learning)"]:
        if n in preds:
            fpr, tpr, _ = roc_curve(y, preds[n]); plt.plot(fpr, tpr, ("--" if n.startswith("RF") else (":" if n.startswith("Green") else "-")),
                                                           lw=1.2, label=f"{n} ({roc_auc_score(y, preds[n]):.3f})")
    plt.plot([0, 1], [0, 1], ":", c="gray", lw=0.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.legend(fontsize=6, loc="lower right"); plt.tight_layout(); plt.savefig(os.path.join(R, "roc.pdf")); plt.savefig(os.path.join(R, "roc.png"), dpi=200)
    # example patches: 4 stressed, 4 not stressed
    rng = np.random.default_rng(1)
    groups = [("stressed, row", np.where(vine & (frac >= 0.05))[0]), ("stressed, dense", np.where((green >= 0.6) & (frac >= 0.05))[0]),
              ("not stressed, row", np.where(vine & (frac == 0))[0]), ("not stressed, dense", np.where((green >= 0.6) & (frac == 0))[0])]
    sel = [(name, i) for name, ids in groups for i in rng.choice(ids, 2, replace=False)]
    fig, ax = plt.subplots(2, 8, figsize=(7.2, 2.1))
    for j, (name, i) in enumerate(sel):
        ax[0, j].imshow(d["rgb"][i]); ax[1, j].imshow(d["tir"][i])
        ax[0, j].set_title(f"{name}\n{100*frac[i]:.0f}% marked", fontsize=6)
        ax[0, j].axis("off"); ax[1, j].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(R, "examples.pdf")); plt.savefig(os.path.join(R, "examples.png"), dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patches.npz"); ap.add_argument("--res", default="results")
    ap.add_argument("--thr", type=float, default=0.02)
    main(ap.parse_args())
