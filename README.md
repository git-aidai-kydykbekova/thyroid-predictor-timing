# Predictor timing in thyroid cancer recurrence models — reproducibility package

Code and results for the manuscript:

> **The role of predictor timing in the near-perfect discrimination of machine learning models
> for thyroid cancer recurrence: a reanalysis of a widely reused public dataset.**
> [Author(s)]. Submitted to *Journal of Clinical Epidemiology*, [year]. [DOI when published]

The analysis reanalyses the UCI Differentiated Thyroid Cancer Recurrence dataset (383 patients,
108 recurrences) with predictors grouped by when they become clinically available, using nested
cross-validation, corrected paired comparisons, calibration and decision curve analysis.

## Quick start

```bash
# Tested with Python 3.12
pip install -r requirements.txt

# 1. Main analysis: one feature set per command (about 2 minutes each)
for s in S1_baseline S2_pre_treatment S3_post_surgical S3b_no_Risk_Stage S4_full R_response_only
do python code/run_v2.py $s; done

# 2. Statistics, calibration and decision curves (seconds)
python code/analyse_v2.py
python code/fig_main.py
python code/holm_and_folds.py
python code/benchmarks.py
python code/dca_thresholds.py

# 3. Sensitivity analyses
python code/run_v2.py S4_full --dedup     # duplicate rows removed
python code/robust.py A                   # three further random seeds
python code/robust.py B                   # logistic regression regularisation
python code/robust.py C                   # cervical adenopathy moved to post-surgical
python code/robust_M.py                   # distant metastasis moved to pre-treatment
```

Run every command from the repository root. All results are already included in `results/`,
so step 2 can be run immediately without repeating step 1.

## Where each result in the manuscript comes from

| Manuscript element | Script | Output |
|---|---|---|
| Section 3.1, single-variable rules, Cramér's V | `benchmarks.py` | console |
| Table 2, discrimination by feature set | `run_v2.py`, `analyse_v2.py` | `results/results_v2_summary.json` |
| Table 3, paired comparisons | `analyse_v2.py`, `holm_and_folds.py` | `results/results_v2_summary.json`, `results/holm.json` |
| Figure 1 | `fig_main.py` | `figures/Figure1_main.png` |
| Figure 2, calibration | `analyse_v2.py` | `figures/Figure2_calibration.png` |
| Figure 3, decision curves; Section 3.5 thresholds | `analyse_v2.py`, `dca_thresholds.py` | `figures/Figure3_decision_curves.png`, console |
| Section 3.6, duplicate sensitivity | `run_v2.py --dedup` | `results_dedup/` |
| Supplementary Table S2, seeds | `robust.py A` | `results/robust_A.json` |
| Supplementary Table S3, regularisation | `robust.py B` | `results/robust_B.json` |
| Supplementary Table S4, predictor classification | `robust.py C`, `robust_M.py` | `results/robust_C.json`, `results/robust_M.json` |
| Supplementary Figure S1 | `holm_and_folds.py` | `figures/FigureS1_fold_distributions.png` |

## Design fixed in code

| Setting | Value |
|---|---|
| Outer validation | Stratified 5-fold CV repeated 10 times (50 folds), identical splits for every model and feature set |
| Inner tuning | 3-fold grid search on the outer training part only, maximising AUC |
| Encoding | One-hot, one reference category dropped (40 columns in the full set) |
| Random seed | 20261209 (outer splits and models) |
| Uncertainty | Nadeau–Bengio corrected resampled t, 49 degrees of freedom |
| Equivalence margin | ±0.02 AUC |
| Calibration and decision curves | One prediction per patient, averaged over the 10 repeats |

`results/` contains, for every feature set and model, the metrics of each of the 50 outer folds
(`<set>.json`), the selected hyperparameters per fold, and the out-of-fold predictions
(`pred_<set>_<model>.npy`, shape repeats × patients). A rerun reproduces these values exactly.

## Data

`data/Thyroid_Diff.csv` is the UCI Differentiated Thyroid Cancer Recurrence dataset
(Borzooei S, Tarokhian A, 2023; https://doi.org/10.24432/C5632J), redistributed unchanged under
its CC BY 4.0 licence. SHA-256: `a2c65f7c8fa0e78a65aa4946961aafd45218c92760d10375fe2c778045c97b44`.
The data are publicly available and fully de-identified.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, © the dataset authors.

## How to cite

See `CITATION.cff`. Please cite the archived version via its Zenodo DOI: [ZENODO DOI].
