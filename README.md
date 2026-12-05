# Transportability, Negative Transfer, and Recalibration of Machine-Learning
# Models for Cardiovascular Disease and Diabetes Across Six International Ageing Cohorts

Analysis code for the manuscript of the same title. Six harmonised population cohorts
(HRS, SHARE, ELSA, CHARLS, MHAS, KLoSA; N = 186,437 adults aged 60+) from the Gateway to
Global Aging platform. Competing-risk gradient-boosted models (XGBoost cause-specific
hazards on a two-year person-period grid) predict three 5-year outcomes; models are
developed in HRS/SHARE/ELSA and transported unchanged to CHARLS/MHAS/KLoSA.

## Layout

    01_data_cleaning/   Cohort harmonisation, variable mapping audit, quality control
                        (supplementary tables on definitions, missingness, distributions)
    02_analysis/        Main pipeline (08_main.py: model fitting, frozen predictions,
                        competing-risk recursion), internal/external validation,
                        recalibration (cross-fitted), negative-transfer analyses
                        (LOCO, volume-matched ablation, domain classifier, seed x weight
                        gradient, paired bootstrap), landmark and g-computation,
                        sensitivity analyses (competing-death handling, predictor
                        definitions, HRS paired variants), automated audit assertions
    03_figures/         Figure and graphical-abstract rendering (600-dpi TIFF)

## Reproducibility

- Single random seed (2026); hyperparameters selected on a prespecified 16-configuration
  grid (75/25 participant-level split, disjoint early stopping) and frozen for all
  outcomes; final models refit with fixed boosting rounds.
- The pipeline was executed under a prespecified automated verification procedure
  (participant-disjointness of every split, cross-cohort identifier uniqueness,
  cumulative-incidence range and monotonicity, bit-level reproduction of shipped
  predictions, and recomputation of reported metrics). The verification utilities are
  not part of this analysis repository and are available from the authors on request.
- The fit manifest (seeds, configurations, boosting iterations, file checksums) is
  Supplementary Table 9 of the manuscript.

## Running

Scripts were executed with Python 3.12 (`py -3.12 -X utf8`). Paths are written for the
original project layout and are defined as constants at the top of each script; point
them at your local copies of the harmonised Gateway to Global Aging extracts and create
an empty `results/` directory. Recommended order: 01 -> 08/08b -> 11 -> 22/41 ->
25/31/42/43 -> 24 -> 09 -> 46/46b/46c -> 47/48 -> figures.

## Data availability

No individual-level data are redistributed. All six cohorts are available to qualified
researchers through their parent studies (Harmonised versions via the Gateway to Global
Aging Data Platform).

## License

MIT License (c) 2026 Rong Zhou Wu.

## Citation

[Placeholder - to be updated upon publication.]
