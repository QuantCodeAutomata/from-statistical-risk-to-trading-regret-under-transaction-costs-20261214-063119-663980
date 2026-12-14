"""Synthetic innovations for the sign-drift and OU Monte Carlo experiments (Appendix E)."""

import numpy as np


def generate_innovations(seed_base: int, first_path: int, n_paths: int, n_steps: int) -> np.ndarray:
    """Standard normal innovations xi_{n+1}, one row per path.

    Path j uses numpy.random.Generator(PCG64(seed_base + j)) and draws its `n_steps` innovations in order, so the
    rows are reproducible and independent of how paths are batched. Returns an array (n_paths, n_steps).
    """
    if n_paths < 0 or n_steps <= 0 or first_path < 0:
        raise ValueError("n_paths and first_path must be non-negative and n_steps positive")
    out = np.empty((n_paths, n_steps))
    for i in range(n_paths):
        out[i] = np.random.Generator(np.random.PCG64(seed_base + first_path + i)).standard_normal(n_steps)
    return out
