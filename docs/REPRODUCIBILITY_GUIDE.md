# Reproducibility guide

The published results can be checked using the saved manifests, fold assignments, [frozen protocol](../results/tables/holdout_protocol.json) and [predictions](../results/tables/holdout_predictions.csv). The predictions include IDs, ground truth, decisions and scores. These are sufficient to verify the metrics in the [results review](EXPERIMENTAL_RESULTS_REVIEW.md) without training models or generating predictions.

## Environment and test verification

The recorded workflow uses Windows, Python **3.14.7** and CPU execution. The numerical stack includes NumPy 2.5.4, SciPy 1.18.1, OpenCV 5.0.0.93, Pillow 13.0.0, scikit-image 0.26.0, scikit-learn 1.9.1 and Matplotlib 3.11.2. Model workers limit numerical libraries to one thread and the forest uses `n_jobs=1`. The layered [experimental requirements](../requirements-stage3.txt) pin 28 packages. The [full requirements](../requirements.txt) add pandas and seaborn with lower version bounds.

| Environment | Recorded Stage 6A verification |
| --- | --- |
| Original experimental `.venv` | 173 configured tests passed in 50.84 s. Running `tests/test_pipeline.py` separately yielded 6 passes and 2 missing-pandas failures in 15.84 s. The failures were in legacy CSV reporting and preview paths. |
| Separate full environment | Python 3.14.7, pandas 3.1.1 and seaborn 0.13.2. All 30 requirements were satisfied, all 28 experimental pins matched, and `pip check` passed. All 181 tests passed in 54.84 s, with zero failures, zero skips and one expected single-class metric warning. Both legacy tests passed. |

Stage 6A blocked access to real experiment inputs during test verification. Before/after SHA-256 comparisons matched for the original environment, splits, feature caches, predictions and other saved results. The original environment stays suitable for the recorded pipeline and the separate environment covers the additional reporting and preview dependencies.

From the repository root in PowerShell, use Python 3.14.7. Create a new environment if the intended path is free.

```powershell
py -3.14 --version
py -3.14 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-stage3.txt
& $py -m pip check
& $py -m pytest -q -p no:cacheprovider
```

For full verification, create a separate environment under `env/`. The explicit `tests` argument includes the legacy file outside the default collection in [pytest.ini](../pytest.ini). In that environment run:

```powershell
py -3.14 -m venv env\full-verification
.\env\full-verification\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q -p no:cacheprovider tests
```

## Data and replay commands

Use the original `casting_512x512` JPEGs from the dataset source. Place its two folders under `data/raw/casting_512x512/ok_front` (519 images) and `data/raw/casting_512x512/def_front` (781 images), with filenames intact. The augmented `casting_data` tree remains outside the pipeline. Use the saved [train manifest](../data/splits/train.csv), [holdout manifest](../data/splits/test.csv) and [CV folds](../results/tables/cv_folds.csv). [Kaggle dataset](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product/data)

Run the commands below only in a separate replay copy. A tracked starting point is experimental commit `8d93d55`. From the original repository a local copy can be prepared with `git clone --no-hardlinks . ..\MTH416-replay`, then `git switch --detach 8d93d55` **inside the replay copy**. Set up that copy's environment and ignored raw dataset as above. `$py` below points to its experimental Python interpreter.

| Stage | PowerShell command | Effect |
| --- | --- | --- |
| Inventory | `& $py -B main.py` | Check the two original class folders. |
| Audit | `& $py -B -m src.dataset_audit --near-threshold 4 --output-dir results/replay_audit` | Decode and audit the JPEGs. |
| 1 validate | `& $py -B -m src.prepare_splits --seed 42 --near-threshold 4 --validate-only` | Verify saved manifests and folds. This command still writes audit and validation reports. |
| 1 regenerate | `& $py -B -m src.prepare_splits --seed 42 --near-threshold 4` | Recreate manifests, folds and reports in the replay copy only. |
| 2 EDA | `& $py -B -m src.eda --size 512 512 --seed 42 --samples-per-class 3 --include-test-descriptive` | Produce native-resolution EDA, with holdout descriptions separate. Default output paths can replace reports. |
| 3 features | `& $py -B -m src.feature_pipeline` | Benchmark and write to canonical `results/cache/features`. If the original benchmark is available and validates, `--reuse-benchmark` can reuse it. |
| 4A baselines | `& $py -B -m src.baseline_experiment` | Fit ten fixed pairs using the training folds. |
| 4B selection | `& $py -B -m src.tuning_experiment` | Run the training-only search and select six models. |
| 5 freeze | `& $py -B -m src.holdout_experiment freeze` | Write an exclusive protocol from training results for a fresh replay. |
| 5 evaluate | `& $py -B -m src.holdout_experiment run` | Verify provenance, fit the six frozen models on training data and evaluate the holdout. |

### Stage 5 replay prerequisites

- **Published evaluation verification.** Read the saved predictions and logs. A repository clone contains the published results but omits raw images, feature matrices and fitted model binaries.
- **Byte-exact protocol replay.** Recover the original byte snapshot, including caches and recorded source and output bytes, and verify it against the frozen digests. The historical workspace had mixed LF and CRLF. Git checkout and regenerated timing records can change these hashes. Keep the recorded digests intact.
- **Fresh replay.** In the separate copy, archive the historical `holdout_*` artifacts under `results/tables`, `results/figures`, `results/cache` and `results/models` outside those directories. For a new freeze, archive the old `holdout_protocol.json` too. Use canonical cache paths, allow about 880 MiB plus overhead for the feature caches, and keep the saved partition and folds. If regenerating inputs, freeze a new protocol and compare all six settings and the primary model with the historical protocol before evaluation. A fresh run records its own hashes and elapsed times. [Overwrite guard](../src/holdout_experiment.py#L199) · [Historical run](../results/tables/holdout_run.json)
