"""
Step 3: train the same CNN (ResNet-18, ImageNet weights) on
  rgb    : RGB patches only
  thermal: thermal patches only
  fusion : RGB + thermal stacked as 6 channels (early fusion)
and evaluate with 3-fold cross-validation where the folds are blocks of
consecutive scenes (1-125, 126-250, 251-375), so overlapping neighbouring
photos do not end up in both train and test.

Late fusion (average of the RGB and thermal probabilities) is computed in
evaluate.py from the saved predictions.

Usage:  python train_cnn.py --modality rgb      (or thermal / fusion)
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, accuracy_score

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(x_uint8, size):
    x = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


def build_inputs(d, modality, size):
    if modality == "rgb":
        return to_tensor(d["rgb"], size)
    if modality == "thermal":
        return to_tensor(d["tir"], size)
    return torch.cat([to_tensor(d["rgb"], size), to_tensor(d["tir"], size)], 1)


def make_model(in_ch):
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    if in_ch == 6:  # copy pretrained RGB filters to both halves, halve them to keep the scale
        w = m.conv1.weight.data
        m.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        m.conv1.weight.data = torch.cat([w, w], 1) / 2
    m.fc = nn.Linear(512, 1)
    return m


def augment(x):
    # random flips and 90-degree rotations (nadir drone view has no fixed "up")
    if torch.rand(1) < 0.5: x = x.flip(-1)
    if torch.rand(1) < 0.5: x = x.flip(-2)
    k = int(torch.randint(0, 4, (1,)))
    return torch.rot90(x, k, (-2, -1))


def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(os.cpu_count())
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # uses the Colab GPU automatically
    print("device:", dev, flush=True)
    d = np.load(a.data)
    y = (d["frac"] >= a.thr).astype(np.float32)
    img = d["img"].astype(int)
    X = build_inputs(d, a.modality, a.size)
    fold_of = np.minimum(img // 125, 2)
    preds = np.zeros(len(y), np.float32)
    res = []
    for k in range(3):
        tr, te = np.where(fold_of != k)[0], np.where(fold_of == k)[0]
        model = make_model(X.shape[1]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        steps = a.epochs * int(np.ceil(len(tr) / a.bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
        pos_w = torch.tensor((1 - y[tr].mean()) / y[tr].mean(), device=dev)   # balance the classes
        t0 = time.time()
        for ep in range(a.epochs):
            model.train(); perm = np.random.permutation(tr); tot = 0
            for i in range(0, len(perm), a.bs):
                idx = perm[i:i + a.bs]
                xb = augment(X[idx]).to(dev); yb = torch.from_numpy(y[idx]).to(dev)
                loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), yb, pos_weight=pos_w)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx)
            print(f"[{a.modality}] fold {k} epoch {ep+1}/{a.epochs} loss {tot/len(tr):.4f} ({time.time()-t0:.0f}s)", flush=True)
        model.eval()
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(model(X[te[i:i+512]].to(dev)).squeeze(1)).cpu() for i in range(0, len(te), 512)]).numpy()
        preds[te] = p
        yt, yh = y[te], (p >= 0.5)
        r = dict(fold=k, acc=accuracy_score(yt, yh), bacc=balanced_accuracy_score(yt, yh),
                 f1=f1_score(yt, yh), auc=roc_auc_score(yt, p), n_test=len(te), pos_rate=float(yt.mean()))
        print(json.dumps(r), flush=True); res.append(r)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, f"pred_{a.modality}.npy"), preds)
    json.dump(dict(args=vars(a), folds=res), open(os.path.join(a.out, f"cnn_{a.modality}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["rgb", "thermal", "fusion"], required=True)
    ap.add_argument("--data", default="data/patches.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--thr", type=float, default=0.02, help="patch is 'stressed' if >= this fraction is marked")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
