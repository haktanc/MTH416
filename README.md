# MAT 416 · Visual Data Analysis

## Surface defect detection in casting pump impeller images

This undergraduate project compares classical image descriptors and machine learning for classifying casting pump impeller images as **OK** or **Defective**. It uses CPU-based Support Vector Machines and Random Forests.

## Dataset and methodology

The project uses the 1,300 original 512×512 images in `casting_512x512`, with 519 OK and 781 Defective images. The separate augmented collection is excluded. The saved stratified split contains 1,040 training and 260 holdout images. The project uses grayscale decoding, per-image Min-Max normalization at native resolution, and three descriptor types: HOG, GLCM, and their concatenation. [Kaggle dataset](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product/data)

Ten baseline combinations were compared on the same five training folds. A training-only search selected six configurations, which were frozen before holdout evaluation. The predetermined primary model combines HOG 16×16 and GLCM with an RBF SVM and a fixed GLCM group weight.

## Final holdout results

Defective is the positive class. Recall and F1 below refer to that class. RF means Random Forest. FN and FP are counts of missed defects and false alarms.

| Configuration | Accuracy (%) | Recall (%) | F1 (%) | FN | FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| HOG 16×16 + SVM | 95.38 | 94.23 | 96.08 | 9 | 3 |
| HOG 16×16 + RF | 83.46 | 89.10 | 86.60 | 17 | 26 |
| GLCM + SVM | 89.62 | 87.82 | 91.03 | 19 | 8 |
| GLCM + RF | 93.46 | 96.15 | 94.64 | 6 | 11 |
| **HOG 16×16 + GLCM + SVM (primary)** | 97.31 | 97.44 | 97.75 | 4 | 3 |
| HOG 16×16 + GLCM + RF | 83.46 | 91.67 | 86.93 | 13 | 30 |

The primary model attained **97.75% Defective F1**. The saved predictions reproduce the result. The audit found no exact train–holdout matches or detectable code-level leakage. Perceptual similarities and class-associated brightness warrant caution. The holdout supports an image-level result. Physical-part and capture-session independence remain unverified, and transfer to new industrial settings was not evaluated. [Complete metrics and integrity audit](docs/EXPERIMENTAL_RESULTS_REVIEW.md)

## Repository structure

| Path | Contents |
| --- | --- |
| `src/` | Data, feature extraction, modeling and evaluation modules |
| `tests/` | Automated tests |
| `data/splits/` | Saved training and holdout manifests |
| `results/tables/` | Saved folds, protocol, evaluation tables and predictions |
| `results/figures/` | EDA, feature and evaluation figures |
| `docs/` | Technical review, results review and reproducibility guide |

## Setup and verification

Use Python **3.14.7**. On PowerShell, create the experimental environment and install its pinned dependencies in a fresh checkout.

```powershell
py -3.14 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-stage3.txt
& $py -m pytest -q -p no:cacheprovider
```

For the dataset inventory, place the extracted `ok_front` and `def_front` directories under `data/raw/casting_512x512/` and run `& $py -B main.py`. For the full experimental commands and replay safeguards, see the [reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md).

The original experimental environment passed **173 configured tests**. An initial separate run of the legacy file had two missing-pandas failures. A separate environment using `requirements.txt` with pandas 3.1.1 and seaborn 0.13.2 resolved both and passed **181 tests**, with zero failures, zero skips and one expected single-class warning. From that full environment the verified command is `python -m pytest -q -p no:cacheprovider tests`.

## Documentation

- [Project technical review](docs/PROJECT_TECHNICAL_REVIEW.md)
- [Experimental results and integrity audit](docs/EXPERIMENTAL_RESULTS_REVIEW.md)
- [Reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md)

### AI Assistance

OpenAI ChatGPT and Codex were used extensively for project planning, methodological guidance, code generation, debugging, experimental analysis, testing, and documentation. The development process was directed by the student, and the reported numerical results were obtained by executing the implemented Python pipeline.
