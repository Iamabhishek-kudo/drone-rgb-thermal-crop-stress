# A Comparative Study on the Effect of RGB and Thermal Images in Crop Stress Detection Using Drones in Precision Farming

Code and results of the M.Tech dissertation by **Singh Abhishek Munna Singh**
(School of Artificial Intelligence, Galgotias University, Greater Noida, India),
supervised by **Dr. Karpaga Selvi S.**

## Overview

Drones can carry a cheap, high-resolution RGB (colour) camera and a more expensive, low-resolution
thermal camera. This project tests, on the same plants and with the same algorithms, whether the
thermal camera detects crop stress better than the RGB camera, and whether using both together helps.

* 375 paired RGB + thermal drone scenes of a vineyard are cut into **30,000 patches**.
* **10 algorithms** are trained on **RGB only**, **thermal only** and **RGB + thermal (fusion)**.
* Evaluation uses **3-fold scene-block cross-validation**, so overlapping drone photos never appear
  in both training and testing.

![Methodology](figures/Fig1_Methodology_Flowchart.png)

## Dataset

Fevgas, Lagkas, Argyriou and Sarigiannidis, *Aerial RGB and Thermal Infrared (TIR) Images of
Vineyards and Pseudo-coloring RGB Images of the Plant's Stressed Areas*, Zenodo, 2024.
DOI: [10.5281/zenodo.13862443](https://doi.org/10.5281/zenodo.13862443), licence **CC-BY 4.0**.

The dataset is **not** included in this repository. Download `RGB.zip` (7.6 GB), `TIR.zip` (373 MB)
and `Pseudo-coloring RGB.zip` (1.5 GB) from the link above and arrange them like this:

```
data/RGB/DJI_0182_W.JPG ...   (375 RGB photos, 8000 x 6000)
data/TIR/DJI_0183_T.JPG ...   (375 thermal photos, 640 x 512)
data/PC/1.jpg ... 375.jpg     (375 stress maps, stressed areas painted yellow)
```

```bash
mkdir -p data/RGB data/TIR data/PC
unzip -j RGB.zip -d data/RGB
unzip -j TIR.zip -d data/TIR
unzip -j "Pseudo-coloring RGB.zip" -d data/PC
```

## Setup

```bash
git clone https://github.com/Iamabhishek-kudo/drone-rgb-thermal-crop-stress.git
cd drone-rgb-thermal-crop-stress
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

No GPU? Use Google Colab (free GPU): see [`colab/COLAB_GUIDE.md`](colab/COLAB_GUIDE.md).

## How to run

| Step | Command | What it does |
|---|---|---|
| 1 | `python code/prepare_data.py --root data` | Pairs the images and makes `data/patches.npz` (30,000 patches) |
| 2 | `python code/baseline_rf.py` | Random Forest on hand-crafted features |
| 3 | `python code/train_cnn.py --modality rgb` (then `thermal`, `fusion`) | ResNet-18 for each input |
| 4 | `python code/evaluate.py` | Result tables, ROC curves, subset and severity analysis |
| 5 | `python code/bootstrap_test.py` | Scene-level bootstrap significance test |
| 6 | `python code/compare_models.py` | Comparison of all 10 algorithms x 3 inputs |

Or run steps 1–5 at once: `bash code/run_all.sh` (about 3 hours on a 4-core CPU, 15 minutes on a GPU).
Quick test first: `python code/prepare_data.py --root data --limit 20`.
See [`GUIDE.md`](GUIDE.md) for a detailed walkthrough.

## Results

AUC (mean of 3 folds) for the ten algorithms:

| Algorithm | RGB | Thermal | RGB + Thermal |
|---|---|---|---|
| Logistic regression | 0.909 | 0.661 | 0.937 |
| k-NN (k=15) | 0.894 | 0.709 | 0.912 |
| SVM (RBF) | 0.907 | 0.722 | 0.934 |
| Random Forest | 0.912 | 0.750 | 0.935 |
| XGBoost | 0.910 | 0.749 | 0.938 |
| LightGBM | 0.910 | 0.752 | 0.937 |
| Small CNN (scratch) | 0.905 | 0.855 | 0.950 |
| MobileNetV3-Small | 0.924 | 0.854 | 0.935 |
| EfficientNet-B0 | **0.927** | 0.870 | 0.951 |
| **ResNet-18** | 0.925 | **0.872** | **0.959** |

* Fusion > RGB > thermal for **all ten** algorithms.
* Best model: **ResNet-18, early fusion**: AUC 0.959, balanced accuracy 0.890, recall for mild stress 0.90
  (RGB 0.86, thermal 0.70).
* A learning-free plant-cover baseline (GreenShare) already reaches AUC 0.853.

![AUC comparison](figures/Fig4_AUC_Comparison_Ten_Algorithms.png)

All numbers can be checked in [`results/`](results/) (`evaluate_output.txt`, `bootstrap_output.txt`,
`comparison/model_comparison.csv`).

## Repository structure

```
code/        Python scripts (data preparation, models, evaluation)
colab/       Google Colab notebook and guide
results/     Result files (JSON / CSV / text) of the reported experiments
figures/     Figures used in the dissertation
GUIDE.md     Step-by-step guide to reproduce everything
```

## Citation

If you use this code, please cite the dissertation and the dataset:

```bibtex
@mastersthesis{munna2027rgbthermal,
  author = {Singh Abhishek Munna Singh},
  title  = {A Comparative Study on the Effect of RGB and Thermal Images in Crop Stress Detection Using Drones in Precision Farming},
  school = {Galgotias University},
  address= {Greater Noida, India},
  year   = {2027}
}

@misc{fevgas2024dataset,
  author = {Fevgas, Georgios and Lagkas, Thomas and Argyriou, Vasileios and Sarigiannidis, Panagiotis},
  title  = {Aerial {RGB} and Thermal Infrared ({TIR}) Images of Vineyards and Pseudo-coloring {RGB} Images of the Plant's Stressed Areas},
  howpublished = {Zenodo dataset, CC-BY 4.0},
  year   = {2024},
  doi    = {10.5281/zenodo.13862443}
}
```

## Licence

Code: MIT (see [LICENSE](LICENSE)). Dataset: CC-BY 4.0, owned by its authors.
