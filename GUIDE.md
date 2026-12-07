# Step-by-step guide: rerun the RGB vs thermal drone experiment yourself

Follow this guide in order. Every number in the dissertation comes from these scripts, so after you run them you will have your own copy of every result. 

## 0. What you need

* A computer with Python 3.10 or newer. A GPU is optional. On a normal 4-core CPU the full run takes about 3 hours. With any NVIDIA GPU it takes about 15 minutes. Google Colab (free) also works.
* About 20 GB of free disk space. The RGB zip alone is 7.6 GB.
* The folder `code/` from this project: `prepare_data.py`, `baseline_rf.py`, `train_cnn.py`, `evaluate.py`, `run_all.sh`.

## 1. Install the Python packages

```bash
python -m venv venv
source venv/bin/activate            # on Windows: venv\Scripts\activate
pip install torch torchvision scikit-learn opencv-python-headless pandas matplotlib tqdm numpy
```

## 2. Download the dataset

Dataset page: https://doi.org/10.5281/zenodo.13862443
(Fevgas, Lagkas, Argyriou, Sarigiannidis, 2024, license CC-BY 4.0, which means you can use it if you cite it.)

Download the three files: `RGB.zip` (7.6 GB), `TIR.zip` (373 MB), and `Pseudo-coloring RGB.zip` (1.5 GB). Then make this folder layout next to the `code/` folder:

```
data/RGB/DJI_0182_W.JPG ... (375 RGB photos, 8000 x 6000)
data/TIR/DJI_0183_T.JPG ... (375 thermal photos, 640 x 512)
data/PC/1.jpg ... 375.jpg   (375 RGB crops where stressed plant areas are painted yellow)
```

On Linux or macOS:

```bash
mkdir -p data/RGB data/TIR data/PC
unzip -j RGB.zip -d data/RGB
unzip -j TIR.zip -d data/TIR
unzip -j "Pseudo-coloring RGB.zip" -d data/PC
```

(`-j` drops the folders inside the zip, so the images land directly in the folders above.)

## 3. Understand how the three images of one scene fit together

This is the key step for reproducing the results.

1. **Pairing.** Sort the RGB files by name and sort the thermal files by name. The k-th RGB file, the k-th thermal file, and `k.jpg` in `PC` are the same scene. The RGB file number is always the thermal number minus one (DJI_0182_W goes with DJI_0183_T). The script checks this.
2. **The yellow image is a crop of the RGB photo.** The `PC` image is exactly the RGB photo cut at rows 1046 to 5274 and columns 1357 to 6643, with the stressed pixels painted pure yellow. We found the offset by template matching (correlation 0.97, median pixel difference 1 grey level).
3. **The crop matches the thermal camera's view.** The dataset authors cropped the RGB to the thermal field of view, so after resizing to 640 x 512 the crop and the thermal image cover the same ground. We checked this visually (roads, trees, and vine rows line up).
4. **Labels.** A pixel is "stressed" if it is pure yellow in the PC image *and* differs from the raw RGB photo. The second test stops naturally yellow things from being counted.

## 4. Run everything

```bash
bash code/run_all.sh
```

Or run the steps one at a time:

| Step | Command | What it does | Time (4-core CPU) |
|---|---|---|---|
| 1 | `python code/prepare_data.py --root data` | Cuts each scene into an 8 x 10 grid. That gives 80 patches per scene and 30,000 patches in total. Each patch covers 64 x 64 thermal pixels, and the same ground area in RGB is resized to 96 x 96. The script also stores the fraction of stressed pixels in each patch. Writes `data/patches.npz`. | about 13 min |
| 2 | `python code/baseline_rf.py` | Random Forest on simple features: colour and Excess Green for RGB, palette brightness for thermal. | about 3 min |
| 3 | `python code/train_cnn.py --modality rgb` (then `thermal`, then `fusion`) | ResNet-18 with ImageNet weights, trained for 6 epochs per fold with 3-fold cross-validation. | about 40 min each |
| 4 | `python code/evaluate.py` | Prints the results table (also on vegetated patches and vine-row patches only) and makes `results/roc.pdf` and `results/examples.pdf`. | about 3 min |
| 5 | `python code/bootstrap_test.py` | Scene-level bootstrap: is the AUC difference between two models real or luck? | about 1 min |

**Quick test first:** run `python code/prepare_data.py --root data --limit 20` and check that it finishes without errors before starting the full run.

**On a GPU:** `train_cnn.py` runs on the CPU as written. To use a GPU, move the model and the batches to `cuda`, or ask your guide. It is a 3-line change.

### The numbers you should get (from our run, in `results/evaluate_output.txt`)

| Model | AUC (all) | AUC (vine rows) | Recall, mild stress |
|---|---|---|---|
| GreenShare (no learning) | 0.853 | 0.773 | – |
| RF-RGB / RF-Thermal / RF-Fusion | 0.912 / 0.750 / 0.935 | 0.904 / 0.552 / 0.920 | 0.74 / 0.45 / 0.74 |
| CNN-RGB | 0.925 | 0.946 | 0.86 |
| CNN-Thermal | 0.872 | 0.787 | 0.70 |
| CNN-Early fusion | **0.959** | **0.969** | **0.90** |
| CNN-Late fusion | 0.934 | 0.928 | 0.82 |

Small differences (around ±0.01) are normal on other hardware or library versions. Big differences mean something went wrong. Check the pairing step first.

### Comparing many algorithms (separate file)
`python code/compare_models.py` trains and tests 10 algorithms on RGB, thermal and fusion, using the same folds. It writes `results/comparison/model_comparison.md`, a ranked table with accuracy, balanced accuracy, precision, recall, F1 and AUC. Use `--classical-only` for a fast run (a few minutes) or `--quick` for a smoke test. On a CPU the deep models take about 6 hours. On free Colab with a GPU they take about 1–2 hours (see `colab/COLAB_GUIDE.md`).

## 5. Important choices in the method (and why)

* **A patch is "stressed" if 2 % or more of its pixels are marked.** At this threshold about 12 % of patches are positive. `run_all.sh` also reruns the Random Forest at 1 % and 5 % to show the conclusion does not depend on this choice.
* **The cross-validation folds are blocks of consecutive scenes** (1–125, 126–250, 251–375), not random patches. Neighbouring drone photos overlap, so a random split would put almost the same ground in both training and testing and make the scores look too good (see Roberts et al., 2017, in the references).
* **The same network and the same training settings are used for every modality.** Only the input changes, so the comparison is fair.
* **Class imbalance:** the loss gives more weight to the rare "stressed" class, and we report balanced accuracy, F1, and AUC, not only accuracy. With 88 % negatives, a model that always says "healthy" would already score 88 % accuracy.
* **Thermal input:** the thermal JPEGs are colour-palette images (hot shows as bright yellow, cool as dark purple), not calibrated temperatures. The raw temperatures need DJI's thermal SDK. This is listed as a limitation.

## 6. Limitations

1. **The labels came partly from the thermal images.** The dataset authors marked stressed areas using temperature differences. That gives thermal a built-in advantage, so the fair reading of our results is "how much of the thermal-based stress map can RGB alone reproduce".
2. **One crop, one field, one flight date (20 July 2024), one stress type.** The dataset has no separate labels for disease or nutrient deficiency. Claims about those problems in the dissertation come from the literature, not from our experiment.
3. **Some marked areas are trees next to the vineyard**, not vines.

