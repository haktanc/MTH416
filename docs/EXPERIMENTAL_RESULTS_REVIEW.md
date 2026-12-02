# Experimental results review

The reported task is image-level detection of defective casting impellers. `Defective` is the positive class throughout. The same 1,040 training images and the same five folds support all training comparisons. The 260-image holdout is evaluated only with the six configurations frozen in Stage 5. [Methods](PROJECT_TECHNICAL_REVIEW.md) · [Reproducibility](REPRODUCIBILITY_GUIDE.md)

## Dataset checks and feature measurements

The original collection contains 519 OK and 781 Defective images. Training contains 415 OK and 625 Defective images. Holdout contains 104 OK and 156 Defective images. All 1,300 were eligible and retained at 512×512. On training, Defective and OK mean intensities were 138.83 and 148.84 on the original scale and 0.5427 and 0.5798 after per-image Min-Max normalization. Cliff's delta (Defective minus OK ordering) was −0.5791 before and −0.5666 after normalization. These are descriptive comparisons. [Dataset audit](../results/tables/audit_summary.json) · [EDA contrasts](../results/tables/eda_class_comparisons.csv) · [Intensity figure](../results/figures/eda_training_class_comparisons.png)

| Descriptor | Columns | Descriptor time per image (ms) | End-to-end benchmark on 50 images (s) |
| --- | ---: | ---: | ---: |
| HOG 8×8 | 142,884 | 127.50 | 6.67 |
| HOG 16×16 | 34,596 | 62.23 | 3.38 |
| GLCM | 48 | 8.60 | 0.75 |

Stage 3 measured extraction on 50 training images. End-to-end benchmark time here covers JPEG decoding, normalization and descriptor extraction. The full cache export and verification took 261.73 s. [Benchmark data](../results/tables/feature_benchmark.csv) · [Cache report](../results/tables/feature_report.md)

## Stage 4A fixed baselines

All SVM baselines use RBF, `C=1`, `gamma="scale"`, no class weighting and standardization fitted within each fold. Fusion is unweighted. All RF baselines use 100 trees, Gini, bootstrap, no depth limit, `min_samples_split=2`, `min_samples_leaf=1`, `max_features="sqrt"`, no class weighting and no feature scaling. Defective F1 is reported as the mean ± sample SD across five validation folds. FN is the total missed defects across those folds.

| Features | Classifier | Accuracy (%) | Balanced accuracy (%) | Recall (%) | F1 (%) | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HOG 8×8 | SVM | 74.90 | 72.64 | 83.84 | 80.05 ± 3.03 | 101 |
| HOG 8×8 | RF | 71.63 | 68.75 | 83.04 | 77.86 ± 3.18 | 106 |
| HOG 16×16 | SVM | 85.67 | 84.64 | 89.76 | 88.29 ± 3.22 | 64 |
| HOG 16×16 | RF | 77.12 | 74.97 | 85.60 | 81.80 ± 3.24 | 90 |
| GLCM | SVM | 78.46 | 77.51 | 82.24 | 82.12 ± 1.69 | 111 |
| GLCM | RF | 89.81 | 89.50 | 91.04 | 91.48 ± 1.25 | 56 |
| HOG 8×8 + GLCM | SVM | 75.19 | 72.92 | 84.16 | 80.30 ± 3.07 | 99 |
| HOG 8×8 + GLCM | RF | 73.46 | 70.51 | 85.12 | 79.39 ± 3.05 | 93 |
| HOG 16×16 + GLCM | SVM | 86.06 | 85.16 | 89.60 | 88.55 ± 3.12 | 65 |
| HOG 16×16 + GLCM | RF | 80.10 | 78.02 | 88.32 | 84.23 ± 2.87 | 73 |

GLCM + RF led the baselines. HOG 16×16 beat HOG 8×8 on mean F1 for each matched classifier and fusion setting in this design. Stage 4B retained GLCM and the two HOG 16×16 designs. [All baseline metrics](../results/tables/baseline_cv_summary.csv) · [Fold records](../results/tables/baseline_cv_folds.csv)

## Stage 4B candidate search

The search covers 38 candidates on the same saved training folds. It records 190 fold evaluations, including 30 reused baseline records and 160 newly fitted evaluations. Each pair is ranked by highest mean Defective F1, then fewest total FN, then candidate ID. The RF selections share no depth limit, `min_samples_leaf=1` and `max_features="sqrt"`. Other estimator defaults follow Stage 4A. GLCM weight 1.0000 leaves features unchanged. The weight applies after scaling to the primary fused SVM only among the selected models.

| Features | Classifier | Selected ID | Selected settings | GLCM weight | Recall (%) | F1 (%) | FN |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| HOG 16×16 | SVM | `hog16_svm_02` | $C=3$, gamma `"scale"` | 1.0000 | 91.68 | 92.28 ± 1.66 | 52 |
| HOG 16×16 | RF | `hog16_random_forest_01` | 60 trees | 1.0000 | 85.76 | 82.41 ± 2.64 | 89 |
| GLCM | SVM | `glcm_svm_04` | $C=1$, gamma $4/48$ | 1.0000 | 86.40 | 88.38 ± 0.53 | 85 |
| GLCM | RF | `glcm_random_forest_01` | 60 trees | 1.0000 | 90.88 | 91.91 ± 1.13 | 57 |
| HOG 16×16 + GLCM | SVM | `hog16_glcm_svm_07` | $C=3$, gamma `"scale"` | 26.8468 | 93.28 | 94.34 ± 1.81 | 42 |
| HOG 16×16 + GLCM | RF | `hog16_glcm_random_forest_00` | 100 trees (baseline retained) | 1.0000 | 88.32 | 84.23 ± 2.87 | 73 |

At matched `C=3` and scale gamma, the fused SVM's mean F1 was 92.42% without weighting and 94.34% with it. This is a comparison within the selection CV. The holdout has no matched unweighted fused SVM, so it cannot isolate the effect of weighting. Reusing folds to choose candidates can make CV selection estimates optimistic. [All candidates](../results/tables/tuning_cv_candidates.csv) · [Selected configurations](../results/tables/tuning_cv_selected.csv)

## Stage 5 frozen holdout

Stage 4B recorded `hog16_glcm_svm_07` as primary before holdout evaluation. Stage 5 refit the six frozen pipelines on all training images and predicted once on the saved holdout, using estimator defaults for the decision rule. The table reports percentages except ROC-AUC and AP. RF means Random Forest. [Frozen protocol](../results/tables/holdout_protocol.json)

| Model | Accuracy (%) | Balanced accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Specificity (%) | ROC-AUC | AP | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| HOG 16×16 + SVM | 95.38 | 95.67 | 98.00 | 94.23 | 96.08 | 97.12 | 0.9945 | 0.9962 | 101 / 3 / 9 / 147 |
| HOG 16×16 + RF | 83.46 | 82.05 | 84.24 | 89.10 | 86.60 | 75.00 | 0.8998 | 0.9343 | 78 / 26 / 17 / 139 |
| GLCM + SVM | 89.62 | 90.06 | 94.48 | 87.82 | 91.03 | 92.31 | 0.9524 | 0.9738 | 96 / 8 / 19 / 137 |
| GLCM + RF | 93.46 | 92.79 | 93.17 | 96.15 | 94.64 | 89.42 | 0.9689 | 0.9743 | 93 / 11 / 6 / 150 |
| **HOG 16×16 + GLCM + SVM (primary)** | 97.31 | 97.28 | 98.06 | 97.44 | 97.75 | 97.12 | 0.9952 | 0.9966 | 101 / 3 / 4 / 152 |
| HOG 16×16 + GLCM + RF | 83.46 | 81.41 | 82.66 | 91.67 | 86.93 | 71.15 | 0.9259 | 0.9507 | 74 / 30 / 13 / 143 |

Accuracy is $(TP+TN)/N$, precision is $TP/(TP+FP)$, recall is $TP/(TP+FN)$, and specificity is $TN/(TN+FP)$. Balanced accuracy averages recall and specificity. Primary Defective F1 is $2TP/(2TP+FP+FN)=304/311=0.977492$. ROC-AUC measures positive–negative score ranking, with half credit for ties. Average precision is $\sum_k(R_k-R_{k-1})P_k$ across recall increments. Stage 6A reproduced the confusion matrices and metrics of all six models from 1,560 saved prediction rows. [Predictions](../results/tables/holdout_predictions.csv) · [Metrics](../results/tables/holdout_metrics.csv) · [Confusion matrices](../results/figures/holdout_confusion.png)

The primary model missed four of 156 defective images, five fewer than HOG-only SVM at the same false-alarm count of three. The 48-feature GLCM forest missed six and raised 11 false alarms. On cached inputs, the primary and GLCM forest took 12.370 s and 0.0155 s respectively to predict and score the holdout. JPEG decoding and feature extraction are measured separately. Primary recall's nominal 95% Wilson interval is 93.59–99.00%, using image counts. It does not account for possible part or session clustering or test paired differences between models. [Recorded timings and intervals](../results/tables/holdout_metrics.csv)

## Scientific integrity and interpretation

- **Verified image-level separation.** The audit checked 1,300 unique image IDs, disjoint train/holdout paths and IDs, and a CV file containing all 1,040 training IDs and zero holdout IDs. No exact cross-partition encoded-file or decoded-pixel matches were detected. The separate 7,348-image local 300×300 collection was excluded from the experiment. Its supplied split contained 64 exact cross-partition file pairs. [Audit summary](../results/tables/audit_summary.json) · [Split validation](../results/tables/split_validation_report.md)
- **No detectable code-level data leakage.** Pixel-only descriptors are cached separately from labels. Hashes and indexes tie feature rows, manifest IDs, folds and labels together. Fitted standardization uses only fit rows, and tuning and primary selection use training CV. The audit found no path from holdout labels into fitting, feature choice, hyperparameter selection, threshold adjustment or primary selection in the recorded workflow. [Cache checks](../src/feature_pipeline.py#L318) · [CV fit](../src/baseline_experiment.py#L169) · [Holdout worker](../src/holdout_experiment.py#L282)
- **Physical-part and capture-session independence remain unverified.** An eight-transform perceptual hash screen at Hamming distance ≤4 produced 3,485 candidates, including 1,019 train–holdout pairs covering 200 of 260 holdout images, plus 1,892 cross-CV pairs. For example, `cast_def_0_6112.jpeg` and `cast_def_0_8848.jpeg` match in pHash after 180° rotation and have aligned RMSE 0.0483 and correlation 0.9783. Similar framing or shared circular geometry can produce a close hash. There are no verified part IDs or EXIF identities, so the candidates do not establish shared parts or quantify an effect on F1. [Annotated pairs](../results/tables/near_duplicate_partition_review.csv) · [Group ledger](../results/tables/independence_groups.csv)
- **Brightness is a measured association and a possible shortcut.** Training means differ before and after normalization. The earlier corner check also reported a difference between classes of 30.69 raw and 0.1202 normalized using corners as a background proxy. That check has no standalone committed output. Full-frame descriptors can encode lighting, background and framing. The experiment did not isolate those cues or measure their contribution. [Training EDA](../results/tables/eda_class_comparisons.csv)
- **Scope.** The 97.75% F1 is numerically reproducible for this held-out image split. Generalization to newly acquired parts, cameras or production environments remains untested.
