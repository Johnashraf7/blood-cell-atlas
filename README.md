# Blood Cell Atlas

Blood Cell Atlas classifies a single peripheral blood-cell image into one of eight types. This educational deep-learning benchmark for the Epsilon AI Learning final project uses normal-cell microscopy from BloodMNIST.

The residual CNN was selected from five experiments across three architectures. It achieved **91.86% accuracy** and **90.64% macro-F1** on the 3,415-image holdout. The notebook includes per-class metrics and misclassified examples.

[Hosted demo](https://blood-cell-atlas-dl-benchmark.johniskros.chatgpt.site) · [Project repository](https://github.com/Johnashraf7/blood-cell-atlas). Both currently require access from the owner.

## Run the project

From this folder, use Python 3.11 and install the dependencies.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
```

Open [the local demo](http://127.0.0.1:8000). Try a benchmark example or upload a cropped PNG, JPEG, or WebP of one cell. The interface displays the predicted type and eight softmax scores and processes images in the browser.

Open `Blood_Cell_Atlas.ipynb` in Jupyter for five exploratory figures, all model definitions, training code, the validation comparison, and the held-out metrics and error analysis. The notebook displays the included run by default. To train again, set `RETRAIN = True` or run the CLI from the same directory.

```powershell
.venv\Scripts\python train.py
.venv\Scripts\python export_web.py
```

The training script downloads and checks the official BloodMNIST archive. To use an existing copy, set the `BLOODMNIST_NPZ` environment variable to its path. The recorded run uses CPU PyTorch 2.10.0 with seed 2026. Minor numerical differences may occur on other platforms.

## Submission contents

| Item | Location |
| --- | --- |
| Notebook with results and figures | `Blood_Cell_Atlas.ipynb` |
| Python web app and optional local inference endpoint | `app.py` |
| Training and figure source | `train.py`, `model.py`, `analysis_figures.py` |
| Trained PyTorch weights | `artifacts/best_model.pt` |
| Saved class order and preprocessing configuration | `artifacts/preprocessing.json` |
| Epoch history, validation metrics, and holdout metrics | `artifacts/results.json` |
| Browser model and demo source | `web/`, `export_web.py` |
| Narrated walkthrough | `Blood_Cell_Atlas_Walkthrough.mp4` |
| Dataset source | [Official BloodMNIST archive](https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1) |

## Data and references

- [MedMNIST v2 benchmark and dataset documentation](https://medmnist.com/v2)
- [Yang et al., MedMNIST v2, Scientific Data](https://doi.org/10.1038/s41597-022-01721-8)
- [Acevedo et al., peripheral blood cell images, Data in Brief](https://doi.org/10.1016/j.dib.2020.105474)
- [Epsilon AI Learning](https://epsilonaiglobal.com/eg/en/learning/), the course provider, and the [EPSILON AI GitHub organization](https://github.com/EPSILON-AI). The organization has no publicly visible repositories.

The bundled example images are BloodMNIST samples curated by Yang et al. from Acevedo et al., distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The images represent selected normal cells at low resolution. The evaluation does not establish diagnostic accuracy, performance on abnormal cells, or generalization to other laboratories. Patient identifiers are unavailable in the benchmark archive.
