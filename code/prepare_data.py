"""
Step 1: build paired RGB / thermal patches and stress labels.

Dataset: Fevgas et al., "Aerial RGB and Thermal Infrared (TIR) Images of Vineyards
and Pseudo-coloring RGB Images of the Plant's Stressed Areas", Zenodo, 2024,
DOI 10.5281/zenodo.13862443 (CC-BY 4.0).

Expected folder layout (after unzipping the three Zenodo zip files):
  data/RGB/DJI_0182_W.JPG ...            (375 files, 8000x6000)
  data/TIR/DJI_0183_T.JPG ...            (375 files, 640x512, colour palette)
  data/PC/1.jpg ... 375.jpg              (pseudo-coloured RGB, 5286x4228, stress = yellow)

How the three files of one scene are matched (checked by us, see guide):
  * the k-th RGB file (sorted by name), the k-th TIR file (sorted by name) and PC file k.jpg
    show the same scene (RGB number = TIR number - 1).
  * the PC image is an exact crop of the RGB image: rows 1046..1046+4228, cols 1357..1357+5286.
  * the PC image covers the same field of view as the TIR image (both 5:4).

Output: data/patches.npz with
  rgb  (N,96,96,3) uint8   RGB patch (from the raw RGB photo, so no yellow marks)
  tir  (N,64,64,3) uint8   thermal patch (native thermal resolution)
  frac (N,) float32        fraction of patch pixels marked as stressed
  img  (N,) int16          scene index 0..374
  pos  (N,2) int16         (row, col) of the patch in the 8x10 grid
"""
import argparse, glob, os
import numpy as np
import cv2
from tqdm import tqdm

CROP_X, CROP_Y, CROP_W, CROP_H = 1357, 1046, 5286, 4228
GRID_R, GRID_C = 8, 10          # 512/64 rows, 640/64 cols of the thermal image
TIR_P = 64                      # thermal patch size (native pixels)
RGB_OUT = 96                    # RGB patch is resized to 96x96


def stress_mask(pc, rgb_crop):
    """Pixels painted pure yellow in the pseudo-coloured image and changed w.r.t. the raw RGB."""
    b, g, r = pc[..., 0].astype(int), pc[..., 1].astype(int), pc[..., 2].astype(int)
    yellow = (r > 200) & (g > 200) & (b < 80)
    changed = np.abs(pc.astype(int) - rgb_crop.astype(int)).max(axis=2) > 30
    return yellow & changed


def main(root, limit=None):
    rgbs = sorted(glob.glob(os.path.join(root, "RGB", "*.JPG")))
    tirs = sorted(glob.glob(os.path.join(root, "TIR", "*.JPG")))
    pcs = sorted(glob.glob(os.path.join(root, "PC", "*.jpg")),
                 key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    if limit:  # only for quick tests
        rgbs, tirs, pcs = rgbs[:limit], tirs[:limit], pcs[:limit]
    else:
        assert len(rgbs) == len(tirs) == len(pcs) == 375, (len(rgbs), len(tirs), len(pcs))
    out = {k: [] for k in ["rgb", "tir", "frac", "img", "pos"]}
    for i, (fr, ft, fp) in enumerate(tqdm(list(zip(rgbs, tirs, pcs)))):
        nr = int(os.path.basename(fr)[4:8]); nt = int(os.path.basename(ft)[4:8])
        assert nt == nr + 1, (fr, ft)
        rgb = cv2.imread(fr)[CROP_Y:CROP_Y + CROP_H, CROP_X:CROP_X + CROP_W]
        pc = cv2.imread(fp)
        tir = cv2.imread(ft)
        assert pc.shape[:2] == (CROP_H, CROP_W) and tir.shape[:2] == (512, 640)
        mask = stress_mask(pc, rgb).astype(np.float32)
        # bring everything to the thermal grid (640x512) for labels
        mask_t = cv2.resize(mask, (640, 512), interpolation=cv2.INTER_AREA)
        # RGB at a resolution where one 64x64 thermal patch = 96x96 RGB pixels
        rgb_s = cv2.resize(rgb, (GRID_C * RGB_OUT, GRID_R * RGB_OUT), interpolation=cv2.INTER_AREA)
        for r in range(GRID_R):
            for c in range(GRID_C):
                out["rgb"].append(rgb_s[r*RGB_OUT:(r+1)*RGB_OUT, c*RGB_OUT:(c+1)*RGB_OUT, ::-1])
                out["tir"].append(tir[r*TIR_P:(r+1)*TIR_P, c*TIR_P:(c+1)*TIR_P, ::-1])
                out["frac"].append(mask_t[r*TIR_P:(r+1)*TIR_P, c*TIR_P:(c+1)*TIR_P].mean())
                out["img"].append(i); out["pos"].append((r, c))
    np.savez_compressed(os.path.join(root, "patches.npz"),
                        rgb=np.stack(out["rgb"]).astype(np.uint8),
                        tir=np.stack(out["tir"]).astype(np.uint8),
                        frac=np.array(out["frac"], np.float32),
                        img=np.array(out["img"], np.int16),
                        pos=np.array(out["pos"], np.int16))
    print("saved", len(out["frac"]), "patches")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N scenes (quick test)")
    a = ap.parse_args()
    main(a.root, a.limit)
