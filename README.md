# A Gamma–Lindley *q*-Distribution for Deep Probabilistic Regression of Positive Data

Reproducibility repository for the paper

> **A Gamma–Lindley *q*-Distribution for Deep Probabilistic Regression of Positive Data**
> Imed Bouzida, Mouna Zitouni, Omar Naifar.

This repository contains all the code, data-generation routines, results and figures
needed to reproduce every table and figure in the manuscript.

🔗 Repository: <https://github.com/vegaws1/Gamma-Lindley>

---

## Overview

We introduce a mathematically consistent **Modified Gamma–Lindley *q*-distribution**, built
with Jackson *q*-calculus and the *q*-gamma function, and embed it into a **support-aware deep
conditional-density model** for positive-valued regression. The distribution has closed-form
normalization, moments, mode and reliability characteristics, and converges to the classical
Gamma–Lindley law as *q* → 1⁻. The neural model learns the conditional support endpoint
explicitly, which keeps the likelihood feasible during training under the finite *q*-support.

The experiments cover:

1. **Theory validation** — the *q*-gamma Jackson-integral representation, exact normalization and
   moment identities, Jackson-grid sampling, and the classical limit *q* → 1⁻.
2. **Synthetic conditional-density learning** — a baseline (NLL-only) model and an identifiable
   (supervised-warm-up) model.
3. **Baseline comparison** — the proposed model vs. deep **Gamma, Weibull, log-normal and
   generalized-gamma** distributional regressors, on synthetic data.
4. **Real-data application** — the same comparison on the public **scikit-learn diabetes** dataset
   (strictly positive response).

---

## Repository structure

```
Gamma-Lindley/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── code/
│   ├── galq_core_experiments.py     # theory validation + synthetic baseline & identifiable models
│   └── revision_experiments.py      # baseline comparison (synthetic) + real-data (diabetes) + density-vs-covariate plot
├── paper/
│   ├── main.tex                     # manuscript source (LaTeX)
│   ├── References.bib
│   └── figures/                     # all manuscript figures (PNG)
├── results/
│   ├── revision_metrics.json        # metrics for the baseline comparison + real-data study
│   ├── table_synth_comparison.csv   # Table 6  (synthetic comparison)
│   └── table_realdata_comparison.csv# Table 7  (real-data comparison)
└── manuscript_pdf/
    └── Gamma-Lindley-q-manuscript.pdf
```

> Note: `paper/main.tex` is the clean manuscript source; it defines four no-op `\rI…\rIV`
> markup macros that have no visual effect.

---

## Installation

Requires **Python 3.10+** (tested on 3.12, CPU only — no GPU needed).

```bash
git clone https://github.com/vegaws1/Gamma-Lindley.git
cd Gamma-Lindley
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

---

## Reproducing the results

All randomness is controlled by a single global seed (`SEED = 1234`), so results are
deterministic on CPU.

### 1. Theory validation + synthetic experiments

```bash
python code/galq_core_experiments.py
```

Writes to `experiments_outputs_final/`:

| Output | Manuscript item |
|---|---|
| `table_qgamma_validation.csv`, `fig_qgamma_validation_relerror.png` | q-gamma Jackson-integral validation |
| `table_normalization_moments.csv` | normalization & moment validation |
| `fig_density_shapes.png` | representative density shapes |
| `table_sampling_validation.csv`, `fig_sampling_validation.png` | Jackson-grid sampling validation |
| `table_classical_limit.csv`, `fig_classical_limit_overlay.png` | classical limit *q* → 1⁻ |
| `fig_training_curves.png`, `fig_true_vs_learned_*` , `fig_predictive_intervals.png` | baseline neural model |
| `fig_training_history_identifiable.png`, `fig_*_identifiable.png` | identifiable neural model |
| `summary_metrics*.json`, `test_predictions*.csv` | predictive & identifiability metrics (Table 5) |

### 2. Baseline comparison + real-data application

```bash
python code/revision_experiments.py
```

Writes to `outputs_revision/`:

| Output | Manuscript item |
|---|---|
| `table_synth_comparison.csv` | Table 6 — synthetic comparison (GaL_q vs Gamma/Weibull/log-normal/gen-gamma) |
| `table_realdata_comparison.csv`, `fig_realdata_intervals.png`, `fig_realdata_scores.png` | Table 7 — diabetes comparison + predictive intervals & score bars |
| `fig_conditional_density_vs_x.png` | conditional density across covariates (§4.10) |
| `revision_metrics.json` | consolidated metrics |

A snapshot of the comparison tables and metrics is committed under `results/`.

---

## Metrics reported

For every model we report test **NLL**, **RMSE** of the predictive mean, **CRPS** (energy-form
estimator from predictive samples), empirical **90 % interval coverage** and mean **interval
width**. On synthetic data drawn from the *q*-family the proposed model attains the best NLL; on
the real diabetes data it is competitive on point accuracy and yields high-coverage intervals.

---

## Building the manuscript (optional)

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Requires a LaTeX distribution (e.g. TeX Live / MiKTeX) with `natbib`, `hyperref`, `amsmath`,
`booktabs`, `authblk`, `pgfplots` and `algorithm2e`.

---

## Citation

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{BouzidaZitouniNaifar_GaLq,
  title   = {A Gamma--Lindley q-Distribution for Deep Probabilistic Regression of Positive Data},
  author  = {Bouzida, Imed and Zitouni, Mouna and Naifar, Omar},
  year    = {2026},
  note    = {Code: https://github.com/vegaws1/Gamma-Lindley}
}
```

## License

Released under the [MIT License](LICENSE).

## Contact

Omar Naifar — `omar.naifar@enis.tn`
