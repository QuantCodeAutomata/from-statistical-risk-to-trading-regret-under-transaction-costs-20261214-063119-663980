# From statistical risk to trading regret under transaction costs

Paper: *From statistical risk to trading regret under transaction costs*, Kiseop Lee, arXiv:2612.17402v1 [q-fin.PM].

This repository reproduces the numerical results of Section 7 of the paper: the analytic optimal bands, rates and
regret constants of the sign-drift and Ornstein-Uhlenbeck (OU) models (Table 1), the local-loss check of the
sign-drift constant, the paired Monte Carlo comparison of the informed fixed band with dyadic and polynomial
uninformed traders (Table 2, Figure 1), the fixed-refresh comparison (Table 3) and the finite-horizon OU regret
certificate (Table 4). All data are simulated; no market data or API keys are used.

## Layout
- `src/` library modules (`config.py` holds every parameter): bands and constants, local loss, potentials, numba
  trader simulation, Monte Carlo statistics, table builders, verdict helpers.
- `data/generate_synthetic.py` generates the Gaussian innovations of the simulated paths.
- `exp/` one script per experiment: `exp1` (Table 1), `exp2` (local loss), `exp3` (sign, Table 2 / Figure 1),
  `exp4` (OU, Table 2 / Figure 1), `exp5` (Table 3), `exp6` (Table 4), `sensitivity` (large-sample check).
- `tests/` pytest suite. `results/` aggregate tables, static figures and `RESULTS.md`.

## Usage
```
pip install -r requirements.txt
python -m pytest -q
python -m exp.exp1        # ... exp2 .. exp6, sensitivity
bash reproduce.sh         # tests and all experiments, paper configuration
```
The experiments run at the paper's full configuration (2,048 paths for Table 2, 1,024 paths for Tables 3-4,
`Delta = 1/512`, `U = 256`); the Monte Carlo experiments take a few minutes each on 4 CPUs.
Results are written to `results/`; see `results/RESULTS.md` for the comparison with the paper.
