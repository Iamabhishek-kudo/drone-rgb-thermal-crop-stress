"""
compare_models.py  -  try many ML / deep-learning / computer-vision models and pick the best.

Every model uses exactly the same 30,000 patches, the same labels (stressed if >= 2 % of the
patch is marked) and the same 3 scene-block folds (scenes 1-125 / 126-250 / 251-375) as the
main paper, and is run on three inputs: RGB only, thermal only, RGB+thermal (fusion).

Classical machine learning (on the hand-made colour / brightness features of baseline_rf.py):
  LogReg        logistic regression
  kNN           k-nearest neighbours (k = 15)
  SVM-RBF       support vector machine with RBF kernel
  RandomForest  300 trees
  XGBoost       gradient-boosted trees
  LightGBM      gradient-boosted trees (another fast library)

Deep learning (on the image patches themselves, 96x96, same training recipe for all):
  SmallCNN      4-layer CNN trained from scratch (no pre-training)
  MobileNetV3   MobileNetV3-Small, ImageNet weights (made for phones / low power)
  EfficientNetB0  EfficientNet-B0, ImageNet weights
  ResNet18      ResNet-18, ImageNet weights (the model used in the paper)
  For fusion the first convolution takes 6 channels (RGB + thermal stacked = early fusion).

Output (in --out):
  compare_<model>_<input>.json     per-fold metrics for each run
  model_comparison.csv / .md       one table with mean +- std over the folds, sorted by AUC

Usage examples
  python compare_models.py                              # everything (long on a CPU)
  python compare_models.py --classical-only             # only the fast classical models
  python compare_models.py --deep MobileNetV3 SmallCNN  # only some deep models
  python compare_models.py --inputs fusion              # only the fusion input
  python compare_models.py --quick                      # 2 epochs, quick check that it runs
A GPU is used automatically if one is present (e.g. Google Colab with a T4 runtime).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_rf import rgb_feats, tir_feats  # same features as the paper's Random Forest

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)

INPUTS = ["rgb", "thermal", "fusion"]
CLASSICAL = ["LogReg", "kNN", "SVM-RBF", "RandomForest", "XGBoost", "LightGBM"]
DEEP = ["SmallCNN", "MobileNetV3", "EfficientNetB0", "ResNet18"]


# ----------------------------------------------------------------------------- metrics
def metrics(y, score, pred):
    return dict(acc=accuracy_score(y, pred), bacc=balanced_accuracy_score(y, pred),
                prec=precision_score(y, pred, zero_division=0), rec=recall_score(y, pred),
                f1=f1_score(y, pred), auc=roc_auc_score(y, score))


def save(out, model, inp, folds, extra=None):
    json.dump(dict(model=model, input=inp, folds=folds, **(extra or {})),
              open(os.path.join(out, f"compare_{model}_{inp}.json"), "w"), indent=1)
    m = {k: np.mean([f[k] for f in folds]) for k in ["acc", "bacc", "f1", "auc"]}
    print(f"{model:15s} {inp:8s} acc {m['acc']:.3f}  bal.acc {m['bacc']:.3f}  F1 {m['f1']:.3f}  AUC {m['auc']:.3f}", flush=True)


# ----------------------------------------------------------------------------- classical
def classical_model(name, pos_ratio, seed):
    if name == "LogReg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    if name == "kNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, n_jobs=-1))
    if name == "SVM-RBF":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"))
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=pos_ratio, n_jobs=-1, random_state=seed, eval_metric="logloss")
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, class_weight="balanced", random_state=seed, verbose=-1)
    raise ValueError(name)


def run_classical(d, y, fold_of, names, inputs, out, seed):
    print("computing hand-made features ...", flush=True)
    FR = np.array([rgb_feats(p) for p in d["rgb"]]); FT = np.array([tir_feats(p) for p in d["tir"]])
    feats = {"rgb": FR, "thermal": FT, "fusion": np.hstack([FR, FT])}
    for name in names:
        for inp in inputs:
            X = feats[inp]; folds = []; t0 = time.time()
            for k in range(3):
                tr, te = fold_of != k, fold_of == k
                pos_ratio = (1 - y[tr].mean()) / y[tr].mean()
                m = classical_model(name, pos_ratio, seed).fit(X[tr], y[tr])
                score = m.decision_function(X[te]) if name == "SVM-RBF" else m.predict_proba(X[te])[:, 1]
                pred = m.predict(X[te])
                if name == "kNN":  # kNN has no class weights: use the training positive rate as threshold
                    pred = (score >= y[tr].mean()).astype(int)
                folds.append(dict(fold=k, **metrics(y[te], score, pred)))
            save(out, name, inp, folds, dict(seconds=time.time() - t0))


# ----------------------------------------------------------------------------- deep
def run_deep(d, y, fold_of, names, inputs, out, a):
    import torch, torch.nn as nn, torch.nn.functional as F, torchvision
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("deep learning device:", dev, flush=True)
    torch.set_num_threads(os.cpu_count())
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def to_t(x, size=96):
        x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != size: x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return ((x - MEAN) / STD).half()  # half precision in memory (saves RAM on Colab); cast back per batch

    def widen_first_conv(model, in_ch):
        """Replace the first conv layer so it accepts 6 channels; copy pretrained RGB filters to both halves."""
        if in_ch == 3: return model
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Conv2d):
                new = nn.Conv2d(in_ch, mod.out_channels, mod.kernel_size, mod.stride, mod.padding, bias=mod.bias is not None)
                new.weight.data = torch.cat([mod.weight.data] * (in_ch // 3), 1) / (in_ch // 3)
                parent = model
                for p in name.split(".")[:-1]: parent = getattr(parent, p)
                setattr(parent, name.split(".")[-1], new)
                return model

    def make(name, in_ch):
        tv = torchvision.models
        if name == "SmallCNN":
            def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
            return nn.Sequential(block(in_ch, 32), block(32, 64), block(64, 128), block(128, 256),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 1))
        if name == "MobileNetV3":
            m = tv.mobilenet_v3_small(weights=tv.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
        elif name == "EfficientNetB0":
            m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
        elif name == "ResNet18":
            m = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, 1)
        else:
            raise ValueError(name)
        return widen_first_conv(m, in_ch)

    def augment(x):
        if torch.rand(1) < 0.5: x = x.flip(-1)
        if torch.rand(1) < 0.5: x = x.flip(-2)
        return torch.rot90(x, int(torch.randint(0, 4, (1,))), (-2, -1))

    Xr, Xt = to_t(d["rgb"]), to_t(d["tir"])
    for name in names:
        for inp in inputs:
            if os.path.exists(os.path.join(out, f"compare_{name}_{inp}.json")) and not a.redo:
                print(f"skip {name} {inp}: result already exists (use --redo to run again)", flush=True); continue
            X = Xr if inp == "rgb" else Xt if inp == "thermal" else torch.cat([Xr, Xt], 1)
            torch.manual_seed(a.seed); np.random.seed(a.seed)
            folds = []; t0 = time.time()
            for k in range(3):
                tr, te = np.where(fold_of != k)[0], np.where(fold_of == k)[0]
                model = make(name, X.shape[1]).to(dev)
                opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
                steps = a.epochs * int(np.ceil(len(tr) / a.bs))
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
                pos_w = torch.tensor((1 - y[tr].mean()) / y[tr].mean(), device=dev)
                yt = torch.from_numpy(y.astype(np.float32))
                for ep in range(a.epochs):
                    model.train(); perm = np.random.permutation(tr)
                    for i in range(0, len(perm), a.bs):
                        idx = perm[i:i + a.bs]
                        xb = augment(X[idx].float()).to(dev); yb = yt[idx].to(dev)
                        loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb, pos_weight=pos_w)
                        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                    print(f"  {name} {inp} fold {k} epoch {ep+1}/{a.epochs} ({time.time()-t0:.0f}s)", flush=True)
                model.eval()
                with torch.no_grad():
                    p = torch.cat([torch.sigmoid(model(X[te[i:i+512]].float().to(dev)).squeeze(1)).cpu()
                                   for i in range(0, len(te), 512)]).numpy()
                folds.append(dict(fold=k, **metrics(y[te], p, (p >= 0.5).astype(int))))
            n_params = sum(q.numel() for q in model.parameters())
            save(out, name, inp, folds, dict(seconds=time.time() - t0, params=n_params, epochs=a.epochs, device=dev))


# ----------------------------------------------------------------------------- summary
def summarise(out):
    rows = []
    for f in sorted(os.listdir(out)):
        if f.startswith("compare_") and f.endswith(".json"):
            r = json.load(open(os.path.join(out, f)))
            row = dict(model=r["model"], input=r["input"])
            for k in ["acc", "bacc", "prec", "rec", "f1", "auc"]:
                v = [x[k] for x in r["folds"]]; row[k] = (float(np.mean(v)), float(np.std(v)))
            row["seconds"] = r.get("seconds"); row["params"] = r.get("params")
            rows.append(row)
    rows.sort(key=lambda r: -r["auc"][0])
    cols = ["acc", "bacc", "prec", "rec", "f1", "auc"]
    with open(os.path.join(out, "model_comparison.csv"), "w") as fh:
        fh.write("rank,model,input," + ",".join(f"{c}_mean,{c}_std" for c in cols) + ",train_seconds,params\n")
        for i, r in enumerate(rows, 1):
            fh.write(f"{i},{r['model']},{r['input']}," + ",".join(f"{r[c][0]:.4f},{r[c][1]:.4f}" for c in cols)
                     + f",{r['seconds'] or ''},{r['params'] or ''}\n")
    with open(os.path.join(out, "model_comparison.md"), "w") as fh:
        fh.write("| Rank | Model | Input | Accuracy | Balanced acc. | Precision | Recall | F1 | AUC | Train time (s) |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for i, r in enumerate(rows, 1):
            t = f"{r['seconds']:.0f}" if r["seconds"] else "–"
            fh.write(f"| {i} | {r['model']} | {r['input']} | " + " | ".join(f"{r[c][0]:.3f} ± {r[c][1]:.3f}" for c in cols) + f" | {t} |\n")
    print(open(os.path.join(out, "model_comparison.md")).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/patches.npz"); ap.add_argument("--out", default="results/comparison")
    ap.add_argument("--thr", type=float, default=0.02)
    ap.add_argument("--inputs", nargs="+", default=INPUTS, choices=INPUTS)
    ap.add_argument("--classical", nargs="*", default=CLASSICAL, choices=CLASSICAL)
    ap.add_argument("--deep", nargs="*", default=DEEP, choices=DEEP)
    ap.add_argument("--classical-only", action="store_true"); ap.add_argument("--deep-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="2 epochs on every 3rd patch only: a fast smoke test")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--redo", action="store_true", help="re-run deep models even if their result file exists")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary_only: return summarise(a.out)
    d = dict(np.load(a.data))
    if a.quick:
        keep = np.arange(len(d["frac"])) % 3 == 0
        d = {k: v[keep] for k, v in d.items()}; a.epochs = 2
    y = (d["frac"] >= a.thr).astype(int)
    fold_of = np.minimum(d["img"].astype(int) // 125, 2)
    print(f"{len(y)} patches, {100*y.mean():.1f}% stressed", flush=True)
    if not a.deep_only and a.classical: run_classical(d, y, fold_of, a.classical, a.inputs, a.out, a.seed)
    if not a.classical_only and a.deep: run_deep(d, y, fold_of, a.deep, a.inputs, a.out, a)
    summarise(a.out)


if __name__ == "__main__":
    main()
