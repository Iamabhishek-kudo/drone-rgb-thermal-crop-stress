# Running everything on Google Colab (no GPU or strong laptop needed)

Google Colab runs Python on Google's computers, so your laptop only shows a web page. The free plan gives you a **T4 GPU**. That is much faster than any laptop CPU for the deep-learning part. Everything below uses the free plan.

## What you need
* A Google account (your Gmail is fine).
* About 2 GB of free space in Google Drive. You only store the code and the prepared `patches.npz` file there (about 1 GB). The large dataset is downloaded straight into Colab, not into your Drive.
* The project zip (`rgb-thermal-paper-v2.zip`).

## Step 1: Put the code in Google Drive
1. Unzip the project zip on your laptop.
2. Open https://drive.google.com and create a folder named `drone_paper` in **My Drive**.
3. Upload the `code` folder into it. You should now have `My Drive/drone_paper/code/prepare_data.py` and the other `.py` files.

## Step 2: Open the notebook
1. Go to https://colab.research.google.com, click **Upload**, and choose `colab/drone_rgb_thermal_colab.ipynb` from the zip.
2. Click **Runtime → Change runtime type**, choose **T4 GPU**, and click **Save**.
3. Run the cells from top to bottom. Click the ▶ next to each cell and wait until it finishes (a green tick appears) before running the next one.

## Step 3: What each cell does and how long it takes

| Cell | What happens | Time (free Colab, T4 GPU) |
|---|---|---|
| 1. Mount Drive | Colab asks for permission to read your Drive. Click Allow. | 1 min |
| 2. GPU check | Must print `GPU available: True`. If it prints `False`, see Problems below. | 1 min |
| 3 / 3b | **First time:** downloads the 9.5 GB dataset from Zenodo and builds the 30,000 patches, then saves `patches.npz` to your Drive. **Later times:** copies `patches.npz` from Drive. | First time 40–60 min, later 1 min |
| 4 | Main paper experiment: Random Forest and ResNet-18 on RGB, thermal and fusion, plus evaluation and bootstrap test. | about 15–25 min |
| 5 | `compare_models.py`: all 10 algorithms on all 3 inputs. | about 1–2 h |
| 6 | Shows the comparison table and the ROC figure. | 1 min |

The times are estimates. Colab's speed changes from day to day. Our own runs were on a 4-core CPU without a GPU and took about 3 hours for step 4 and about 6 hours for step 5.

## Step 4: Save your results
Steps 4 and 5 copy the results into `My Drive/drone_paper/results/`. Download that folder at the end. Colab deletes everything outside Drive when the session ends.

## Problems and fixes
* **"GPU available: False" or "cannot connect to GPU backend".** The free GPU quota is used up for today. You can (a) try again a few hours later, or (b) continue on CPU. On CPU, run `compare_models.py` with `--classical-only` (a few minutes) or `--deep MobileNetV3 --inputs fusion`. Avoid the full deep comparison on CPU.
* **The session disconnected.** Free Colab stops after about 90 minutes without activity, or about 12 hours in total. Keep the browser tab open. After a disconnect, run cells 1, 2 and 3 again (3 copies the patches back from Drive in a minute), then continue from where you stopped. Finished results are already in Drive.
* **"Out of memory" (RAM).** Click **Runtime → Restart session**, run cells 1–3 again, and then run only one model at a time.
* **The download from Zenodo is slow or fails.** Run cell 3b again. `wget` starts over. Zenodo is sometimes slow in the evening (Europe time).
* **A cell shows a red error.** Read the last line of the error. Most problems are a wrong folder name in Drive. Check that `My Drive/drone_paper/code/` exists, with this exact spelling.

## Quick test before the long run
To check that everything works in 5 minutes, run this in a new cell after step 3:

```
!python {PROJ}/code/compare_models.py --data data/patches.npz --out results/quicktest --quick --classical LogReg --deep MobileNetV3 --inputs fusion
```

## Your numbers vs. our numbers
The GPU uses slightly different arithmetic than the CPU, so deep-learning results can differ from ours by about ±0.01 AUC. That is normal. **Report the numbers from your own run** in the paper if they differ, and update the tables. You can show the run and the result files if the panel asks.
