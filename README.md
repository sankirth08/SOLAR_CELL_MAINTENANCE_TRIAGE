# SolarGuard AI

SolarGuard AI is a Windows-friendly research prototype for inspecting electroluminescence (EL) solar-cell images, estimating the ELPV defect-probability score, visualizing Grad-CAM explanations, and preparing a human-reviewed maintenance worklist.

> **Decision support only:** Outputs are not certified defect diagnoses, power-loss estimates, safety decisions, or a substitute for qualified solar O&M staff. The dashboard must not be used to approve or reject a cell automatically.

## 1. What the dataset actually contains

The supplied ELPV download was inspected at:

```text
C:\Users\ADMIN\Downloads\elpv-dataset-master
```

Its package data is located at:

```text
elpv-dataset-master\
  src\elpv_dataset\data\
    images\cell0001.png ... cell2624.png
    labels.csv
```

The checkout on this machine contains a nested duplicate of the repository. The loader selects one matching `images` / `labels.csv` pair, so the duplicate copy is not counted twice.

Verified contents of the selected copy:

- 2,624 grayscale PNG cell images, 300 × 300 pixels.
- 2,624 rows in `labels.csv`, in whitespace-separated `image_path probability module_type` format.
- All 2,624 annotation paths resolve to images.
- Module types: 1,074 `mono`, 1,550 `poly`.
- ELPV probability scores: `0.0` (1,508), approximately `0.3333` (295), approximately `0.6667` (106), and `1.0` (715).
- The dataset does **not** contain named defect categories, defect-severity ground truth, or module IDs. `mono` / `poly` are module types, not defect classes.

The model therefore learns a **continuous defect probability** using the ELPV soft labels. When the dashboard needs binary classification metrics, a configurable probability threshold is applied to those scores; it does not turn them into source-provided binary labels. Triage severity bands are heuristics based on the model prediction, never ground truth.

ELPV is licensed CC BY-NC-SA 4.0. Respect its attribution, non-commercial and share-alike terms; contact the dataset authors for commercial permission. The images are not included in this project.

## 2. First run: inspect your dataset

Open the project folder in VS Code. In the VS Code terminal, run the supplied inspection command using the actual Windows dataset path:

```powershell
python -m src.solarguard.cli inspect --data-root "C:\Users\ADMIN\Downloads\elpv-dataset-master"
```

It reports image / annotation counts, missing or corrupt images, module types and score distribution. It also writes `reports\dataset_summary.json`.

To use the default `data\raw` path instead, copy/extract the dataset repository under `data\raw`. You may also pass any other absolute path; quoted paths with spaces are supported.

## 3. Set up Python on Windows

Install Python 3.11 (64-bit) and ensure the Python Launcher (`py`) is available. Then double-click `setup_windows.bat`, or run:

```powershell
.\setup_windows.bat
```

This creates `venv` (unless it already exists) and installs `requirements.txt`. To activate the environment in the current PowerShell terminal:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the batch files instead, or run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

The app and CLI can also be run without activating the environment by using `venv\Scripts\python.exe`.

## 4. Train EfficientNet-B0

After inspecting the dataset, train with the same dataset path:

```powershell
python -m src.solarguard.cli train --data-root "C:\Users\ADMIN\Downloads\elpv-dataset-master" --epochs 8 --batch-size 16
```

Or, if the dataset is in `data\raw`:

```powershell
.\train_model.bat
```

The training pipeline:

1. Parses the original continuous scores and module type.
2. Skips unreadable images and rejects malformed / missing data.
3. Creates deterministic, stratified 70/15/15 train/validation/test image splits.
4. Trains an ImageNet-pretrained EfficientNet-B0 with a soft-target binary cross-entropy objective and AdamW.
5. Saves the best validation checkpoint and reports metrics on the held-out test images.

The default model initialization downloads torchvision's pretrained weights if they are not already cached; an internet connection may be needed on the first run. For an offline run, add `--no-pretrained` (training from random weights is not transfer learning).

Outputs:

- `models\solarguard_efficientnet_b0.pth`
- `reports\metrics.json`
- `reports\test_predictions.csv`
- `reports\confusion_matrix.png`
- `reports\roc_curve.png` (only when both binary classes occur in the test split)

**Split limitation:** The duplicate checkout is not double-counted and each manifest image is assigned to one split. However, the supplied annotations have no reliable module IDs, so a module-group-aware split and a guarantee against related-cell/module leakage are not possible. Test results are image-level estimates, not evidence of field performance.

## 5. Launch the dashboard

After training, run:

```powershell
.\run_windows.bat
```

Or use Streamlit directly:

```powershell
python -m streamlit run app\streamlit_app.py
```

The dashboard pages are:

1. **Home** — project status, available dataset summary and measured test metrics.
2. **Image Inspection** — upload one or more cell images for inference.
3. **Defect Analysis** — prediction probability, TTA uncertainty and severity heuristic.
4. **Grad-CAM Visualization** — original image alongside its model-activation heatmap.
5. **Maintenance Triage** — Critical, High Priority, Medium Priority, Healthy and Needs Manual Inspection.
6. **Model Performance** — measured accuracy, precision, recall, F1, confusion matrix, ROC-AUC when defined, and soft-label MAE.
7. **Inspection History** — local CSV history with filtering and download.

Inspection history is saved to `reports\inspection_history.csv`. Images themselves are not copied into history. Uploaded image names may repeat; the UTC inspection timestamp distinguishes individual records.

## 6. Prediction, uncertainty and triage meaning

- **Defect probability:** the model's estimated ELPV-style probability; it is not measured power loss.
- **Uncertainty:** standard deviation of predictions across original, horizontal-flip and vertical-flip test-time views. This is an instability signal, not a statistically calibrated confidence interval.
- **Prediction confidence:** the dashboard's displayed stability proxy is `1 - min(2 × uncertainty, 1)`. It is heuristic and not calibrated probability of correctness.
- **Estimated severity / priority:** transparent bands derived from the predicted probability (`<0.30` healthy/low; `0.30–<0.60` medium; `0.60–<0.80` high; `>=0.80` critical). These thresholds are configurable in code, not source dataset labels.
- **Needs Manual Inspection:** uncertainty at or above the chosen threshold. Uncertainty increases attention priority; it never lowers predicted defect risk.
- **Grad-CAM:** highlights image regions influencing the output. It is not a segmentation mask or proof of a physical defect.

Tune thresholds on validation data and require human review before operational use.

## 7. Other commands

Create a sample montage:

```powershell
python -m src.solarguard.cli visualize --data-root "C:\Users\ADMIN\Downloads\elpv-dataset-master" --output reports\figures\samples.png
```

Re-evaluate the saved checkpoint with the same deterministic split:

```powershell
python -m src.solarguard.cli evaluate --data-root "C:\Users\ADMIN\Downloads\elpv-dataset-master"
```

Run the test suite:

```powershell
python -m pytest
```

## 8. Project layout

```text
SolarGuard-AI\
  app\streamlit_app.py          Streamlit inspection and triage dashboard
  configs\default.yaml          Example training configuration
  data\raw\                     Optional local dataset location (not committed)
  data\processed\               Reserved for derived local data
  models\                       Trained checkpoints (not committed)
  reports\                      Metrics, plots, dataset summary and history
  src\solarguard\
    cli.py                      inspect / visualize / train / evaluate commands
    data.py                     ELPV parser, manifest, transforms and split
    model.py                    EfficientNet-B0 and TTA prediction
    train.py                    Training pipeline
    evaluation.py               Checkpoint evaluation and plots
    metrics.py                  Classification and soft-label metrics
    gradcam.py                  Grad-CAM implementation
    ranking.py                  Uncertainty-aware triage worklist
  tests\                        Focused data, metrics and triage tests
  requirements.txt
  setup_windows.bat
  run_windows.bat
```

## 9. Limitations and intended use

This project is suitable for education and research prototyping. ELPV is a small image dataset, and camera/module acquisition differences can affect generalization. It contains neither field outcomes nor measured power loss; it also lacks severity targets, defect-type labels and module-group metadata. Validate with independent, representative data before any real maintenance workflow. Do not use predictions alone for warranty, safety, financial or autonomous operational decisions.
