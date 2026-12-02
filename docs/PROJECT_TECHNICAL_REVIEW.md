# Project technical review

MAT 416 evaluates binary classification of casting pump impeller images using handcrafted features and CPU-based classifiers. The pipeline compares gradient structure (HOG), grayscale texture (GLCM), and their combination with an RBF Support Vector Machine (SVM) and a Random Forest (RF).

## Data and preprocessing

The project uses 1,300 original 512×512 JPEGs from the `casting_512x512` collection. Labels are `0 = OK` and `1 = Defective`. The separate augmented collection is excluded. The saved 80/20 stratified split contains 1,040 training and 260 holdout images. Five stratified folds inside training use 832 fit and 208 validation images per fold. Splitting, sampling, and model settings use seed 42. Saved manifests and fold assignments record actual membership. [Train](../data/splits/train.csv) · [Holdout](../data/splits/test.csv) · [CV folds](../results/tables/cv_folds.csv)

OpenCV decodes each JPEG to one grayscale channel. The recorded workflow preserves the native dimensions. For pixel intensity $x$, with image minimum $m$ and maximum $M$, per-image Min-Max normalization gives

$$
x'=\begin{cases}(x-m)/(M-m), & M>m,\\0, & M=m.\end{cases}
$$

The result is `float32` on $[0,1]$. Extrema come from the current image. No statistic is shared across images or partitions at this step. EDA compares training class intensities, histograms and examples. Any holdout image summaries are separate and descriptive. [Decoder](../src/data_loader.py#L184) · [Preprocessing](../src/preprocessing.py#L38) · [EDA report](../results/tables/eda_report.md)

## Image descriptors

**Histogram of Oriented Gradients (HOG).** Centered intensity differences give horizontal and vertical derivatives $g_x,g_y$. Each cell accumulates magnitudes $\sqrt{g_x^2+g_y^2}$ in nine unsigned directional bins over $[0,180^\circ)$. Blocks contain $2\times2$ cells and move one cell at a time. L2-Hys divides each block vector $v$ by $\sqrt{\|v\|_2^2+\epsilon^2}$, caps each entry at 0.2 and normalizes again. The runs use no square-root intensity transform. For cell side $p$ the flattened descriptor contains $(\lfloor512/p\rfloor-1)^2\cdot36$ entries, giving 142,884 for 8×8 cells and 34,596 for 16×16 cells. [HOG implementation](../src/feature_extraction.py#L55) · [HOG visualization](../results/figures/feature_hog_comparison.png)

**Gray-Level Co-occurrence Matrix (GLCM).** Normalize first, then quantize intensity $z$ to $\min(\lfloor32z\rfloor,31)$. Count pairs at distances 1 and 2 pixels and angles 0°, 45°, 90°, 135°. For each offset, add the transposed count matrix and divide by the total to form the symmetric probability matrix $P$. With gray levels $i,j$, $P_{ij}$ is the joint probability, and $\mu_r,\mu_c,\sigma_r,\sigma_c$ are the two marginal means and standard deviations.

| Feature | Formula |
| --- | --- |
| Contrast | $\sum_{ij}(i-j)^2P_{ij}$ |
| Dissimilarity | $\sum_{ij}\lvert i-j\rvert P_{ij}$ |
| Homogeneity | $\sum_{ij}P_{ij}/[1+(i-j)^2]$ |
| Energy | $\sqrt{\mathrm{ASM}}$ |
| Correlation | $\sum_{ij}(i-\mu_r)(j-\mu_c)P_{ij}/(\sigma_r\sigma_c)$ |
| Angular second moment (ASM) | $\sum_{ij}P_{ij}^2$ |

The library returns correlation 1 when either marginal standard deviation is near zero. Six properties across eight offsets give 48 columns, flattened by property, then distance, then angle. HOG retains coarse spatial arrangement. GLCM pools texture over the frame. Fusion concatenates HOG before GLCM, yielding 142,932 or 34,644 columns. The feature cache records separate label arrays, split indexes, shapes and fingerprints. [GLCM implementation](../src/feature_extraction.py#L85) · [GLCM heatmaps](../results/figures/feature_glcm_matrices.png) · [Cache writer and checks](../src/feature_pipeline.py#L256)

## Classifiers and evaluation design

- **RBF SVM.** Standardization uses fit-row moments only, $z_j=(x_j-\mu_j)/s_j$. The Gaussian kernel $K(x,z)=\exp(-\gamma\lVert x-z\rVert^2)$ uses the transformed features. The soft-margin objective adds $C\sum_i\xi_i$ to the squared-norm penalty, with $\xi_i$ denoting margin violations. For weighted fusion, the pipeline scales first and multiplies only the GLCM columns before fitting or scoring. The multiplier $w=\sqrt{34{,}596/48}\approx26.8468$ approximately equalizes expected squared-distance contributions if all standardized columns have unit variance. It is a dimensional heuristic. With `gamma="scale"`, the kernel coefficient comes from $1/[D\,\operatorname{Var}(X)]$ on the weighted fit matrix of width $D$. [Scaling and weighting](../src/baseline_scaling.py#L6) · [Frozen pipeline](../src/holdout_experiment.py#L47)
- **Random Forest.** Trees fit bootstrap samples and use Gini impurity $1-p^2-(1-p)^2$ for a node with defective fraction $p$. Each split samples candidate features. The fitted forest averages class probabilities across trees. The recorded RF uses unscaled, unweighted features, square-root feature sampling for the selected models, and one worker. [Baseline estimators](../src/model_training.py#L13) · [Frozen settings](../results/tables/holdout_protocol.json)
- **Stage 4A.** Five representations (HOG 8×8, HOG 16×16, GLCM and both HOG–GLCM fusions) crossed with two fixed classifiers give ten baselines on identical training folds.
- **Stage 4B.** There are 38 candidates across the six shortlisted feature/classifier pairs. Selection uses mean Defective F1, then total false negatives, then candidate ID. These CV estimates include reuse of the folds for selection.
- **Stage 5.** The six chosen configurations were frozen before evaluation. The primary model was HOG 16×16 + GLCM + RBF SVM, with `C=3`, `gamma="scale"` and the GLCM multiplier above. Each frozen model fits all training rows and predicts the same holdout with its default decision rule. [Search and selection](../src/tuning_experiment.py#L179) · [Holdout procedure](../src/holdout_experiment.py#L360)

The [experimental results](EXPERIMENTAL_RESULTS_REVIEW.md) give all configurations and distinguish numerical correctness, detectable code-level leakage, physical-part independence and generalization. The [reproducibility guide](REPRODUCIBILITY_GUIDE.md) records the software environments and replay prerequisites.
