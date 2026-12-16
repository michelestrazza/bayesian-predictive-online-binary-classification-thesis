# Bayesian Predictive Modeling for Online Binary Classification

**Michele Strazza** · MSc in Economic and Social Sciences · Bocconi University · 2026

Can a single pass through a data stream estimate logistic regression coefficients as accurately as a batch fit? How often do the resulting Bayesian credible intervals contain the true coefficients?

This repository contains the Python simulations and Jupyter notebooks for my master's thesis. I study online gradient descent (OGD) as a Bayesian predictive rule and use Monte Carlo experiments to assess estimation error, uncertainty calibration, and sensitivity to initialization.

This is a research snapshot of the 2026 thesis. The saved results and notebooks let you inspect the analysis without rerunning the simulations.

## Main findings

At 10,000 observations, **Polyak–Ruppert averaging with a more slowly decaying learning rate reduced joint coefficient RMSE by 73.4%** relative to the original OGD estimator. Averaging the original OGD iterates alone increased the error.

![Joint coefficient RMSE by sample size on logarithmic axes. The Polyak–Ruppert curve approaches the batch maximum likelihood curve as the sample size grows.](figures/polyak_ruppert_joint_rmse.png)

The table reports the root mean squared Euclidean distance between the estimated and true coefficient vectors. Within each of the 2,000 replications, all four estimators used the same observations in the same order. Lower values indicate more accurate estimates.

| Estimator | 1,000 observations | 2,000 | 5,000 | 10,000 |
| :--- | ---: | ---: | ---: | ---: |
| Original OGD, last iterate | 0.2490 | 0.2069 | 0.1625 | 0.1354 |
| Average of the original OGD iterates | 0.3332 | 0.2784 | 0.2192 | 0.1828 |
| Polyak–Ruppert average | 0.1356 | 0.0887 | 0.0528 | 0.0361 |
| Batch maximum likelihood | 0.1050 | 0.0738 | 0.0471 | 0.0332 |

The batch benchmark uses successful fits. Across all eight checkpoints, [7 of 16,000 fits failed](results/polyak_ruppert/run_metadata.json). The first three columns above each include 1,999 batch fits. All 2,000 succeeded at 10,000 observations.

*Thesis Table 3 · [View the analysis](notebooks/polyak_ruppert.ipynb) · [Download the summary](results/polyak_ruppert/estimation_summary.csv)*

**Sensitivity to initialization.** I ran each online method from seven starting points on the same data stream and measured the largest distance between any two resulting estimates. At 10,000 observations, the [median distance across replications](results/polyak_ruppert/initialization_diameter_summary.csv) was 0.5957 for original OGD and 0.0073 for the Polyak–Ruppert average (Figure 12).

**Uncertainty calibration.** In a separate study of 5,000 simulated datasets, the original OGD rule's nominal 95% asymptotic credible intervals narrowed as the sample grew. At 10,000 observations, they covered the fixed intercept in **12.8%** of replications and the fixed slope in **7.8%** ([Table 2 data](results/theoretical_validation/inference_summary.csv)).

The Bayesian approximation describes the conditional distribution of the **random limit** of the OGD iterates under the predictive rule. The coverage experiment asks how often the intervals contain a **fixed coefficient** across repeated samples.

The Polyak–Ruppert average generally lacks the martingale property used to derive the original posterior approximation. The thesis does not establish an analogous approximation for the averaged estimator.

## Quick start

To explore the saved results on GitHub, start with the [estimator comparison](notebooks/polyak_ruppert.ipynb) or the [coverage analysis](notebooks/theoretical_validation.ipynb).

The simulations generate all data locally. From the repository root, create a Python 3.12 environment and install the dependencies. I tested these steps with Python 3.12.7 on macOS.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

Run a small comparison with five replications of 250 observations each to check the installation.

```bash
python experiments/run_polyak_ruppert.py --n-replications 5 --n-observations 250 --output-dir results/polyak_ruppert_smoke
```

Open `results/polyak_ruppert_smoke/estimation_summary.csv` to see estimates of bias and RMSE at 50, 100, and 250 observations. The script also records the seed and settings in `config.json` and the number of failed batch fits in `run_metadata.json`. To repeat this check, choose a fresh output directory or add `--overwrite` to replace the previous check's files.

## Reproduce the thesis results

The full outputs are included in [results/](results/). Run `jupyter lab` from the repository root and execute each notebook below from top to bottom to regenerate the figures and tables. The Polyak–Ruppert notebook also uses `results/theoretical_validation/monte_carlo_raw.npz` to recreate the sample paths in Figures 9 and 10.

To regenerate the simulations, use a separate working copy. The first two commands below replace saved outputs, and the third writes to a new directory to preserve the original results. The initialization study took about 11 minutes and the Polyak–Ruppert study about 23 minutes on the original machine. The validation study takes additional time.

```bash
python -m experiments.run_theoretical_validation
python -m experiments.run_initialization_sensitivity
python -m experiments.run_polyak_ruppert --output-dir results/polyak_ruppert_rerun
```

Compare the new `estimation_summary.csv` with the [saved summary](results/polyak_ruppert/estimation_summary.csv). To have the notebook read the new results, set `RESULTS_DIR` in its first code cell to `PROJECT_ROOT / "results" / "polyak_ruppert_rerun"`.

| Thesis section | Experiment | Analysis | Outputs |
| :--- | :--- | :--- | :--- |
| §4.1 · Accuracy, covariance and coverage | [Validation script](experiments/run_theoretical_validation.py) | [Validation notebook](notebooks/theoretical_validation.ipynb) | Figures 1–5, Tables 1–2 |
| §4.2 · Sensitivity to initialization | [Initialization script](experiments/run_initialization_sensitivity.py) | [Initialization notebook](notebooks/initialization_sensitivity.ipynb) | Figures 6–8 |
| §4.3 · Polyak–Ruppert averaging | [Averaging script](experiments/run_polyak_ruppert.py) | [Averaging notebook](notebooks/polyak_ruppert.ipynb) | Figures 9–12, Table 3 |

### Simulation design

Each stream consists of independent observations with a standardized covariate and a binary response. The true intercept and slope are $\beta^\star=(0,1)^\top$.

$$
Z_i \sim \mathrm{Uniform}(-\sqrt{3},\sqrt{3}), \qquad
X_i = (1,Z_i)^\top, \qquad
Y_i \mid X_i \sim \mathrm{Bernoulli}\bigl(\sigma(X_i^\top\beta^\star)\bigr).
$$

With the logistic function $\sigma(t)=1/(1+e^{-t})$, the online update is

$$
\beta_n = \beta_{n-1} + \gamma_n \bigl[Y_n - \sigma(X_n^\top\beta_{n-1})\bigr]X_n.
$$

The original rule uses $\gamma_n=1/(n\log 2)$. The main Polyak–Ruppert specification uses $\gamma_n=2/(n^{0.75}\log 2)$ and reports the running average $\bar\beta_n=n^{-1}\sum_{i=1}^{n}\beta_i$. A [separate pilot](experiments/run_pr_coefficient_pilot.py) selected the learning-rate coefficient using a different random seed. The main script fixes this value, so the pilot is optional when reproducing Table 3.

### Additional experiments

- [Long-run convergence](notebooks/long_path_convergence.ipynb) follows three independent OGD trajectories for 10 million observations each. The [simulation script](experiments/run_long_path_convergence.py) generates data in chunks. Figure 8 in the thesis uses a separate, one-million-observation stream from the initialization study.
- [Mini-batch learning](notebooks/minibatch_utility.ipynb) examines how batch size affects estimation, predictive loss, and sensitivity to observation order and initialization. The [simulation script](experiments/run_minibatch_utility.py) supports a small pilot with `--profile pilot`.

The [figures folder](figures/) contains the 12 thesis PDFs, the RMSE plot above and selected plots from these additional experiments. The notebooks also generate alternative formats and diagnostic plots. The earlier prototypes in `archive/` are separate from the thesis workflow.

## Citation and references

Strazza, M. (2026). *Bayesian Predictive Modeling for Online Binary Classification*. Master's thesis, Bocconi University.

- Fortini, S., & Petrone, S. (2025). [Exchangeability, prediction and predictive modeling in Bayesian statistics](https://doi.org/10.1214/24-STS965). *Statistical Science*, 40(1), 40–67. Section 5.2 develops the predictive interpretation of online gradient descent.
- Polyak, B. T., & Juditsky, A. B. (1992). [Acceleration of stochastic approximation by averaging](https://doi.org/10.1137/0330046). *SIAM Journal on Control and Optimization*, 30(4), 838–855.

## License

The original code in `src/`, `experiments/` and `notebooks/` is available under the [MIT License](LICENSE). Third-party materials retain their own licenses.
