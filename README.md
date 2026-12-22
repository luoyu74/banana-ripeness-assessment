# Banana Ripeness Assessment System

A computer vision application that classifies banana ripeness and assesses visible surface quality. Built with Python, OpenCV, scikit-learn and Streamlit.

![Banana Ripeness Assessment System](assets/banana-hero.png)

## Features

- **Ripeness classification** — identifies unripe, ripe, overripe and rotten bananas.
- **Image assessment** — supports individual images, batch uploads and camera capture.
- **Interactive cropping** — lets users outline a banana before analysis.
- **Video analysis** — samples video frames and displays assessment results over time.
- **Surface inspection** — visualises blemish masks, colour ratios and calibrated measurements.
- **Filter lab** — explores denoising, contrast enhancement and morphological operations.
- **Reporting** — exports assessment results as CSV and PDF reports.
- **Model comparison** — compares four image processing and machine learning pipelines.

## Classification pipelines

| Pipeline | Approach |
| --- | --- |
| HSV + SVM | Colour segmentation and brown spot features with an RBF support vector machine |
| L\*a\*b\* + KNN | K-Means colour clustering with nearest-neighbour classification |
| HSV + Random Forest | HSV colour histograms with a random forest classifier |
| GLCM + Random Forest | Texture and morphological features with a random forest classifier |

All pipelines share image resizing, denoising and foreground segmentation for consistent comparison.

## Tech stack

Python · Streamlit · OpenCV · scikit-learn · scikit-image · NumPy · pandas · Matplotlib

## Getting started

Tested with Python 3.13.

```bash
git clone https://github.com/luoyu74/banana-ripeness-assessment.git
cd banana-ripeness-assessment
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and launch the dashboard:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Dataset and training

Download the [Banana Ripeness Classification Dataset](https://www.kaggle.com/datasets/shahriar26s/banana-ripeness-classification-dataset) and place it under `fruit_dataset/` with `train`, `valid` and `test` folders. Each split should contain `unripe`, `ripe`, `overripe` and `rotten` subfolders.

Train the models before running image assessments:

```bash
python scripts/train_compare.py --dataset fruit_dataset
```

The training workflow saves model bundles, evaluation metrics and comparison results under `artifacts/`.

## Project structure

```text
app.py                  Streamlit dashboard
src/                    Image processing, classification and reporting
scripts/train_compare.py  Model training and evaluation
assets/                 Application artwork
tests/                  Automated tests
reports/                Verification results
```

## Tests

```bash
python -m pytest -q
```

The project includes 69 automated tests covering processing, cropping, forecasting, video handling and the application workflow. See the [verification report](reports/VERIFICATION.md) for the tested environment and training check.

See the [user guide](USER_GUIDE.md) for more details. Developed as an academic group project; the [original repository](https://github.com/KenChen-0708/Banana_Ripeness) contains its development history.
