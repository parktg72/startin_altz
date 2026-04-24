# Statins and Alzheimer's Disease / Incident Dementia — Bias-Aware NMA

Analysis scripts for the Alzheimer's Research & Therapy (ART) revision manuscript:
a bias-aware Bayesian random-effects network meta-analysis of statins and
incident dementia, with a narrative cognitive-outcome track.

## Repository contents

```
analysis/
├── R/
│   └── 01_nma_dementia.R       # Primary Bayesian REM NMA (gemtc/R2jags/JAGS)
├── python/
│   ├── 01_meta_analysis.py     # Python reproduction (REML + Gibbs) + Egger test
│   └── 02_figures.py           # Figures 2–5 regeneration
└── data/
    ├── nma_input_dementia.csv  # Study-level HR + 95% CI, incident-dementia network
    └── nma_input_cognitive.csv # Study-level effects, cognitive narrative track
```

All input data are **summary-level statistics extracted from published studies**
(HR, 95% CI, n, design, risk of bias). No individual-level patient data are
included in this repository.

## Pre-specified analysis sets

| Set                              | Studies (k) | Role                                      |
|----------------------------------|-------------|-------------------------------------------|
| Full cohort network              | 9           | All eligible incident-dementia contrasts  |
| Primary post-year-1 + Caniglia   | 8           | Main analysis (surveillance-bias adjusted)|
| Bias-adjusted two-source         | 2           | Zimmerman post-year-1 + Caniglia target trial |
| RCT-only cognitive               | 2           | Narrative (HOPE-3, PROSPER)               |

Chang 2019 (per-DDD dose-response) is reported narratively and not pooled in
the binary any-vs-none network. Haag 2009 is superseded by Caniglia 2020 for
the Rotterdam cohort to avoid double-counting.

## Reproducing the primary result

### R (canonical Bayesian NMA)

Requires R >= 4.3 and a working JAGS installation
(<https://mcmc-jags.sourceforge.io/>).

```bash
cd analysis
Rscript R/01_nma_dementia.R
```

Outputs are written to `analysis/results/` (created on first run):

- `results_R.rds` / `results_R.json` — posterior summaries for each analysis set
- `Figure5_Funnel_Plot.png` — contour-enhanced funnel plot + Egger test

### Python (frequentist + Gibbs surrogate)

Requires Python >= 3.11 and the packages in the script header
(numpy, pandas, scipy, matplotlib).

```bash
cd analysis
python python/01_meta_analysis.py
python python/02_figures.py
```

Outputs:

- `analysis/results/results.json` — pooled HRs, CrIs, Egger statistics
- `analysis/results/Figure5_Funnel_Plot.png`
- `revised_docs/figures/Figure[2-5]_*.png` (when run within the manuscript tree)

The Python pipeline is a frequentist REML pool with a brute-force Gibbs
sampler under a half-normal(0,1) prior on tau; it closely reproduces the R
(gemtc/JAGS) posterior median HRs for a network dominated by a single
comparison (any-statin vs non-use).

## Random seeds

Both pipelines seed with `20260424`. Minor numerical jitter across
installations is expected; posterior-median HRs should match the published
manuscript to two decimal places.

## Citation

If you use these scripts or the derived summary data, please cite the ART
manuscript (in revision) and the original primary studies listed in
`analysis/data/*.csv` (`note` column).

## Contact

Park Tae Gyun — parktg72@naver.com
