# Genomic Prediction Under Polyploidy and Epistasis: A Simulation-Based Study

An end-to-end simulation, modeling, interpretability, and diagnostic pipeline for **genomic prediction in autotetraploid potato** ($2n = 4x = 48$, 12 chromosomes). This project benchmarks classical quantitative genetics models (**GBLUP**, **RKHS**) against nonlinear machine learning (**Keras MLP**, **Random Forest**, **XGBoost**) and a **leak-free, non-negative regularized Ridge stacked ensemble** (`alpha=50.0, positive=True`), alongside an empirical accession track (`marker_data.csv`, `phenotype_data.csv`).

---

## Project Overview

Genomic selection in autotetraploid crops is complicated by multi-allelic dosage effects (`0–4`), overlapping population structure, and non-additive epistasis that strain classical linear relationship models. Using a coalescent `msprime` simulation framework alongside empirical accession benchmarks, this project evaluates additive and dominance-augmented dosage representations under strict regularization and leak-free out-of-fold stacking.

Beyond measuring within-cohort and leave-one-family-out accuracy, the pipeline diagnoses overfitting gaps, kernel shrinkage, and domain-shift failure modes to define practical guardrails for breeding deployment.

---

## Key Highlights & Results

* **Simulated Dataset (`msprime`):** 12 chromosomes, 9,996 markers, $n = 5{,}000$ autotetraploid individuals across 5 subpopulations (`migration_rate = 0.08`, `split_time = 30`), with realized heritability $h^2 = 0.659$ (additive: `0.366`, dominance: `0.005`, pairwise epistasis: `0.629`).
* **Empirical Track:** Scaled to $n = 187$ accessions and 3,522 markers (`marker_data.csv`, `phenotype_data.csv`).
* **Optimal Kernel Tuning:** RKHS (RBF kernel) optimal hyperparameters at $\gamma = 1 \times 10^{-4}$ and $\lambda = 0.1$; fold-safe 60% PCA reduction (\~42–43 PCs/fold) for regularized empirical pipelines.
* **Within-Cohort Ensemble Performance:** The finalized 4-column `Ridge(alpha=50.0, positive=True)` meta-learner trained strictly on fold-aligned out-of-fold (OOF) predictions achieved:
  * **Held-out Test $R^2$:** `0.6118` (`RMSE = 6.6772`)
  * **5-Fold Train-CV $R^2$:** `0.5908 ± 0.0120` (Train-OOF $R^2$: `0.5926`)
  * **OOB Bootstrap Stability ($n = 100$):** `0.5909 ± 0.0132` (95% CI: `[0.5675, 0.6187]`)
  * **Cross-Validation Benchmark:** \~`0.6063` (5-fold random CV) and `0.6009` (leave-one-family-out `GroupKFold`)

### Final Meta-Learner Weight Allocation (`Ridge(alpha=50.0, positive=True)`)

| Base Model | Raw Weight | Normalized Share | Role in Stack |
| :--- | :---: | :---: | :--- |
| **XGBoost (GBM)** | `0.6550` | `60.49%` | Primary epistatic predictor |
| **Random Forest (RF)** | `0.2889` | `26.68%` | Variance-stabilizing tree blend |
| **RKHS (OOF)** | `0.0903` | `8.34%` | Non-linear kernel prior |
| **GBLUP (OOF)** | `0.0486` | `4.49%` | Additive relationship prior |

*Note: Intercept = `-1.6833`, sum of weights = `1.0828`. The **Keras MLP** was pruned from the final stack after receiving `0.0` meta-weight and exhibiting the widest train–OOF generalization gap (`0.4324–0.4771`).*

### Addressing Epistatic Interactions

With pairwise epistasis accounting for `0.629` of the simulated genetic variance, axis-aligned tree splits in **XGBoost** and **Random Forest** captured \~`87.2%` of the final ensemble mass and substantially outperformed additive/RBF kernels (`GBLUP` and `RKHS`). Because epistatic tree models remain sensitive to overfitting and covariate shift, strong regularization and in-domain validation are essential before cross-cohort deployment.

### Domain-Shift & Transferability Caveat

Out-of-distribution (OOD) diagnostics demonstrate that the finalized ensemble should be treated as a **validated within-cohort / within-family predictor**, not a zero-shot cross-cohort model:

* **High-dosage synthetic draw ($n = 30$, mean dosage `1.1995` vs. `0.2007` train):** RKHS collapsed toward the training mean (`19.878 ± 0.067`), while trees shifted upward (`Ensemble` mean `29.287` vs. `y_train` mean `19.699`).
* **Independent `msprime` cohort ($n = 200$, fresh `VAL_SEED`):** All models dropped to negative $R^2$ (`Ensemble`: `-0.484`, `GBM`: `-0.351`, `RF`: `-0.877`, `GBLUP`: `-0.476`, `NN_diag`: `-18.071`), with `RKHS` only at `0.031` due to mean shrinkage.

---

## Project Workflow

 1. **Environment Setup & Imports** — Seeded reproducibility, dependencies, and plotting/evaluation utilities.
 2. **Genotype Simulation (`msprime`) & Population Structure** — 12 chromosomes, \~10,000 SNPs (9,996 markers), 5,000 individuals across 5 subpopulations, tetraploid dosage (`0–4`), and VanRaden GRM construction.
 3. **Trait Simulation** — 6 QTLs with additive, dominance (max heterozygosity at dosage = `2`), and pairwise epistatic effects ($h^2 \approx 0.659$, grand mean $\approx 20$), plus a pure-epistasis trait.
 4. **Linear & Kernel Models (GBLUP & RKHS)** — Additive vs. additive + dominance benchmarks and hyperparameter tuning ($\gamma$, $\lambda$).
 5. **SNP Effect Extraction & QTL Recovery Benchmarking** — Backsolving SNP effects from GBLUP and RKHS and plotting precision curves.
 6. **Nonlinear Genomic Prediction** — Feedforward Neural Network (Keras), Random Forest, and XGBoost on combined and pure-epistasis traits (with the NN subsequently pruned from the final stack).
 7. **Interpretability (SHAP & Permutation Importance)** — Feature attribution and QTL recovery verification.
 8. **Overfitting Diagnostics & Learning Curves** — Train vs. test/OOF $R^2$, 5-fold CV, leave-one-family-out `GroupKFold`, label permutation tests, and learning curves.
 9. **Stacked Ensemble Modeling** — Leak-free 4-column Ridge meta-learner (`RF`, `GBM`, `RKHS_OOF`, `GBLUP_OOF`) trained on fold-aligned OOF predictions.
10. **Bootstrap Stability Analysis** — Out-of-bag $R^2$ distributions and 95% confidence intervals across 100 bootstrap resamples.
11. **Prediction & Domain-Shift Validation** — Inference on 30 synthetic tetraploid genotypes plus a held-out `msprime` cohort (`n = 200`), complete with OOD similarity flags and calibration checks.

---

## Requirements & Setup

```bash
conda create -n tetragsp python=3.11 -y
conda activate tetragsp
pip install numpy pandas matplotlib seaborn scikit-learn xgboost tensorflow msprime shap
```

*(Note: If using Matplotlib `< 3.9`, use `labels=` instead of `tick_labels=` in `Axes.boxplot()`.)*

### Expected Empirical Data Files (Optional Track)

* `marker_data.csv` — Marker dosage matrix for empirical accessions (`n = 187`, 3,522 markers)
* `phenotype_data.csv` — Corresponding target trait phenotypes

---

## Recommended Deployment Guardrails

Before applying this pipeline to new breeding cohorts or empirical accessions:

1. **Align Marker Panels:** Restrict inference to accessions sharing the training marker set and log missing/imputed dosage rates.
2. **Audit OOD Similarity:** Monitor maximum kernel similarity (`K_new.max(axis=1)`) and input dosage mean/SD relative to `X_train` to flag shifted genotypes.
3. **Check Rank vs. Calibration:** Always evaluate both Pearson ($r$)/Spearman ($\rho$) correlation and $R^2$/RMSE on new cohorts to distinguish mean/scale drift from broken QTL–LD tagging.
