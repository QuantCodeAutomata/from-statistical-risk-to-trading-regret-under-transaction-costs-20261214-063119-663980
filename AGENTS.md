# Guide for coding agents

Implements the numerics of Kiseop Lee, "From statistical risk to trading regret under transaction costs"
(arXiv:2612.17402v1): analytic bands/constants, local-loss check, paired Monte Carlo of band-trading policies,
fixed-refresh comparison and the OU regret certificate.

## Layout
`src/` flat library modules; `exp/` experiment scripts (`python -m exp.<name>` from the repository root);
`tests/` pytest; `data/generate_synthetic.py` simulated innovations; `results/` aggregate CSV tables, PNG figures
and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (all tests use synthetic inputs; `python -m pytest -m "not market_data"` is equivalent)
- Experiments: `python -m exp.exp1` ... `python -m exp.exp6`, `python -m exp.sensitivity`; the defaults are the
  paper's full configuration. `bash reproduce.sh` runs everything.

## Conventions
- Parameters live only in `src/config.py` as module-level variables, each with a unit/source comment.
- No market data is used; if it ever is, load it only through `data/data_loader.py` with keys in an uncommitted `.env`.
- Never commit time series or `.html` plots; `results/` holds only aggregate tables and static images.
- Rerunning an experiment overwrites its files in `results/`; numbers and verdicts in `results/RESULTS.md` must be
  checked against the new files and updated by hand.
