"""Event-driven band-trading kernel on the variance-time grid (Section 7, Appendix E).

One call simulates, on a single price path, the informed fixed band (policy 0) and any number of uninformed
traders that re-estimate theta at their own epochs and apply a reset rule. Positions are in {-1, 0, +1}; every
unit of inventory change costs c. Event order at grid step n (Appendix E): observe Y_n and the statistic built
from completed increments; at an epoch update estimate and band and apply the reset rule, otherwise apply the
boundary rule; pay the cost; only then draw the next innovation, let the position earn the next increment and
update the score (sign) or occupation integral (OU).
"""

import numpy as np
from numba import njit, prange

MODEL_SIGN = 0
MODEL_OU = 1
RESET_MINIMAL = 0
RESET_FORCED = 1


@njit(cache=True)
def _band_lookup(grid_lo: float, grid_step: float, table: np.ndarray, eta: float) -> float:
    """Linear interpolation of the band table on a uniform parameter grid."""
    pos = (eta - grid_lo) / grid_step
    i = int(pos)
    if i >= table.size - 1:
        return table[table.size - 1]
    if i < 0:
        return table[0]
    frac = pos - i
    return table[i] * (1.0 - frac) + table[i + 1] * frac


@njit(cache=True)
def _estimate(model: int, stat: float, u: float, th_lo: float, th_hi: float) -> float:
    """theta_hat from the running statistic: clip(Z/u) (sign, eq. (68)) or 1/(2 clip(A_u)) (OU, Section 5.3)."""
    if model == MODEL_SIGN:
        return min(max(stat / u, th_lo), th_hi)
    a = min(max(stat / u, 1.0 / (2.0 * th_hi)), 1.0 / (2.0 * th_lo))
    return 1.0 / (2.0 * a)


@njit(cache=True)
def _run_path(xi: np.ndarray, model: int, theta: float, delta: float, cost: float, h_informed: float,
              grid_lo: float, grid_step: float, table: np.ndarray, th_lo: float, th_hi: float,
              epochs: np.ndarray, n_epochs: np.ndarray, reset_rule: np.ndarray, horizons: np.ndarray,
              profits: np.ndarray, update_units: np.ndarray, theta_final: np.ndarray, path: int) -> None:
    """Simulate one path; writes into row `path` of the output arrays (profits: path x policy x horizon)."""
    n_steps = xi.size
    n_pol = 1 + epochs.shape[0]
    pos = np.zeros(n_pol)
    band = np.zeros(n_pol)
    band[0] = h_informed
    gross = np.zeros(n_pol)
    cost_units = np.zeros(n_pol)
    upd = np.zeros(n_pol)
    next_epoch = np.zeros(n_pol - 1, dtype=np.int64)
    sqrt_delta = np.sqrt(delta)
    ou_decay = np.exp(-theta * delta)
    ou_sd = np.sqrt((1.0 - np.exp(-2.0 * theta * delta)) / (2.0 * theta))
    y = 0.0
    stat = 0.0
    hz = 0
    for n in range(n_steps + 1):
        while hz < horizons.size and horizons[hz] == n:
            for p in range(n_pol):
                profits[path, p, hz] = gross[p] - cost * cost_units[p] - cost * abs(pos[p])
            hz += 1
        if n == n_steps:
            break
        if n == 0:
            pos[0] = -1.0 if y >= 0.0 else 1.0
            cost_units[0] += 1.0
        elif pos[0] > 0.0 and y >= band[0]:
            pos[0] = -1.0
            cost_units[0] += 2.0
        elif pos[0] < 0.0 and y <= -band[0]:
            pos[0] = 1.0
            cost_units[0] += 2.0
        for p in range(1, n_pol):
            i = p - 1
            if next_epoch[i] < n_epochs[i] and epochs[i, next_epoch[i]] == n:
                next_epoch[i] += 1
                band[p] = _band_lookup(grid_lo, grid_step, table, _estimate(model, stat, n * delta, th_lo, th_hi))
                if pos[p] == 0.0:
                    pos[p] = -1.0 if y >= 0.0 else 1.0
                    cost_units[p] += 1.0
                    upd[p] += 1.0
                else:
                    if reset_rule[i] == RESET_FORCED:
                        reverse = pos[p] * y > 0.0
                    else:
                        reverse = pos[p] * y >= band[p]
                    if reverse:
                        pos[p] = -pos[p]
                        cost_units[p] += 2.0
                        upd[p] += 2.0
            elif pos[p] > 0.0 and y >= band[p]:
                pos[p] = -1.0
                cost_units[p] += 2.0
            elif pos[p] < 0.0 and y <= -band[p]:
                pos[p] = 1.0
                cost_units[p] += 2.0
        if model == MODEL_SIGN:
            sgn = 1.0 if y >= 0.0 else -1.0
            y_next = y - theta * sgn * delta + sqrt_delta * xi[n]
            stat -= sgn * (y_next - y)
        else:
            y_next = ou_decay * y + ou_sd * xi[n]
            stat += delta * (y * y + y_next * y_next) / 2.0
        dy = y_next - y
        for p in range(n_pol):
            gross[p] += pos[p] * dy
        y = y_next
    theta_final[path] = _estimate(model, stat, n_steps * delta, th_lo, th_hi)
    for p in range(n_pol):
        update_units[path, p] = upd[p]


@njit(parallel=True, cache=True)
def run_paths(xi: np.ndarray, model: int, theta: float, delta: float, cost: float, h_informed: float,
              grid_lo: float, grid_step: float, table: np.ndarray, th_lo: float, th_hi: float,
              epochs: np.ndarray, n_epochs: np.ndarray, reset_rule: np.ndarray, horizons: np.ndarray):
    """Simulate every row of `xi` (paths x steps) in parallel; returns (profits, update_units, theta_final).

    profits[path, policy, horizon]: net profit at each reporting horizon step with a hypothetical liquidation
    deducted; policy 0 is the informed fixed band. update_units[path, policy]: entry plus reset position changes.
    theta_final[path]: the estimate from the whole path (at the last grid step).
    """
    n_paths = xi.shape[0]
    n_pol = 1 + epochs.shape[0]
    profits = np.zeros((n_paths, n_pol, horizons.size))
    update_units = np.zeros((n_paths, n_pol))
    theta_final = np.zeros(n_paths)
    for path in prange(n_paths):
        _run_path(xi[path], model, theta, delta, cost, h_informed, grid_lo, grid_step, table, th_lo, th_hi,
                  epochs, n_epochs, reset_rule, horizons, profits, update_units, theta_final, path)
    return profits, update_units, theta_final
