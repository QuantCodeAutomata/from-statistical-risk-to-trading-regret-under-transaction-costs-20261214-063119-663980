"""Paired Monte Carlo of informed and uninformed band traders (Section 7), shared by all simulation experiments."""

import time
from typing import Mapping, Sequence

import numpy as np

from data.generate_synthetic import generate_innovations
from src import bands, config, trader

RESET_CODES = {"minimal": trader.RESET_MINIMAL, "forced": trader.RESET_FORCED}
MODEL_CODES = {"sign": trader.MODEL_SIGN, "ou": trader.MODEL_OU}


def dyadic_epochs(count: int = config.DYADIC_EPOCH_COUNT) -> np.ndarray:
    """Dyadic epochs u_k = 2^k, k = 0, ..., count - 1 (Section 7.1)."""
    return 2.0 ** np.arange(count)


def polynomial_epochs(count: int, power: int) -> np.ndarray:
    """Polynomial epochs u_k = (k + 1)^power, k = 0, ..., count - 1 (Section 7.1)."""
    return (np.arange(count) + 1.0) ** power


def fixed_refresh_epochs(count: int = config.FR_EPOCH_COUNT) -> np.ndarray:
    """Fixed-interval refresh epochs u_k = 1, 2, ..., count (Section 7.3)."""
    return np.arange(1, count + 1, dtype=float)


def to_steps(u_values: Sequence[float], delta: float = config.DELTA) -> np.ndarray:
    """Convert variance-time values to integer grid steps; they must lie on the mesh."""
    steps = np.rint(np.asarray(u_values, dtype=float) / delta).astype(np.int64)
    if not np.allclose(steps * delta, u_values, atol=1e-12):
        raise ValueError("variance times must be multiples of the mesh delta")
    return steps


def simulate(model: str, seed_base: int, n_paths: int, policies: Mapping[str, tuple[np.ndarray, str]],
             horizons: Sequence[float] = config.REPORT_HORIZONS, theta: float = config.THETA_TRUE,
             cost: float = config.COST, delta: float = config.DELTA, u_max: float = config.HORIZON_MAX,
             batch: int = config.SIM_BATCH_PATHS, verbose: bool = False) -> dict:
    """Simulate `n_paths` paths of `model` and trade every policy on each common path.

    `policies` maps a name to (epochs in variance time, reset rule 'minimal' | 'forced'); the informed fixed band,
    named 'informed', is always policy 0. Path j is driven by PCG64(seed_base + j).
    Returns a dict with keys 'policies' (names, informed first), 'horizons', 'profit' (paths x policies x horizons,
    net profit with hypothetical liquidation), 'update_units' (paths x policies), 'theta_final' (paths,),
    'h_informed' (float).
    """
    if model not in MODEL_CODES:
        raise ValueError(f"unknown model {model!r}")
    if "informed" in policies:
        raise ValueError("'informed' is reserved for the informed fixed band")
    names = list(policies)
    n_steps = int(round(u_max / delta))
    grid, table = bands.band_table(model, cost)
    h_informed = bands.optimal_band(model, theta, cost)
    epoch_lists = [to_steps(policies[n][0], delta) for n in names]
    if any(e.max() >= n_steps for e in epoch_lists):
        raise ValueError("epochs must precede the terminal horizon")
    width = max(len(e) for e in epoch_lists)
    epochs = np.full((len(names), width), -1, dtype=np.int64)
    for i, e in enumerate(epoch_lists):
        epochs[i, :len(e)] = e
    n_epochs = np.array([len(e) for e in epoch_lists], dtype=np.int64)
    reset = np.array([RESET_CODES[policies[n][1]] for n in names], dtype=np.int64)
    horizon_steps = to_steps(sorted(horizons), delta)
    profit = np.zeros((n_paths, 1 + len(names), len(horizon_steps)))
    units = np.zeros((n_paths, 1 + len(names)))
    theta_final = np.zeros(n_paths)
    t0 = time.time()
    for start in range(0, n_paths, batch):
        count = min(batch, n_paths - start)
        xi = generate_innovations(seed_base, start, count, n_steps)
        p, u, t = trader.run_paths(xi, MODEL_CODES[model], theta, delta, cost, h_informed, float(grid[0]),
                                   float(grid[1] - grid[0]), table, config.THETA_MIN, config.THETA_MAX,
                                   epochs, n_epochs, reset, horizon_steps)
        profit[start:start + count], units[start:start + count], theta_final[start:start + count] = p, u, t
        if verbose:
            print(f"  {model}: {start + count}/{n_paths} paths, {time.time() - t0:.0f}s", flush=True)
    return {"policies": ["informed"] + names, "horizons": np.array(sorted(horizons), dtype=float),
            "profit": profit, "update_units": units, "theta_final": theta_final, "h_informed": h_informed}


def mean_se(x: np.ndarray) -> tuple[float, float]:
    """Sample mean and Monte Carlo standard error (sample SD / sqrt(n))."""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))


def policy_index(result: dict, name: str) -> int:
    """Row of `name` in the result's policy axis."""
    return result["policies"].index(name)


def net_rate(result: dict, name: str, horizon: float = config.HORIZON_MAX) -> tuple[float, float]:
    """Mean net profit at `horizon` divided by the horizon, with its Monte Carlo SE (Section 7.2)."""
    h = int(np.flatnonzero(np.isclose(result["horizons"], horizon))[0])
    m, se = mean_se(result["profit"][:, policy_index(result, name), h])
    return m / horizon, se / horizon


def fixed_band_gap(result: dict, name: str, horizon: float) -> tuple[float, float]:
    """Paired fixed-band gap (91): mean over paths of informed-band profit minus the policy's profit, with paired SE."""
    h = int(np.flatnonzero(np.isclose(result["horizons"], horizon))[0])
    diff = result["profit"][:, 0, h] - result["profit"][:, policy_index(result, name), h]
    return mean_se(diff)


def paired_improvement(result: dict, better: str, baseline: str, horizon: float = config.HORIZON_MAX) -> tuple[float, float]:
    """Mean pathwise profit difference `better` minus `baseline` at `horizon` with paired SE (Section 7.3)."""
    h = int(np.flatnonzero(np.isclose(result["horizons"], horizon))[0])
    diff = result["profit"][:, policy_index(result, better), h] - result["profit"][:, policy_index(result, baseline), h]
    return mean_se(diff)


def update_units(result: dict, name: str) -> float:
    """Mean update turnover units (entry plus reset position changes) of a policy."""
    return float(result["update_units"][:, policy_index(result, name)].mean())


def terminal_mse(result: dict, theta: float = config.THETA_TRUE) -> float:
    """Mean over paths of (theta_hat_i(U_max) - theta)^2."""
    return float(np.mean((result["theta_final"] - theta) ** 2))
