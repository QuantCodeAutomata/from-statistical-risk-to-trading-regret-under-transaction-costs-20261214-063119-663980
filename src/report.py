"""Comparison helpers: verdicts against the paper's reported values and table writing."""

from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def verdict(value: float, paper: float, rel_tol: float = 0.10, abs_tol: float = 0.0, se: float = 0.0) -> str:
    """'reproduced' if within rel_tol of the paper value (or abs_tol, or 2 se, of it);
    'not reproduced' if the sign is opposite or the relative difference exceeds 50%; otherwise 'partially reproduced'.

    `abs_tol` covers values near zero or rounding; `se` is the paper's reported standard error.
    """
    diff = abs(value - paper)
    if diff <= max(rel_tol * abs(paper), abs_tol, 2.0 * se):
        return "reproduced"
    if value * paper < 0 or diff > 0.5 * abs(paper):
        return "not reproduced"
    return "partially reproduced"


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table (rows are policies / models / parameter settings, never dates) to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False, float_format="%.6f")
    return path
