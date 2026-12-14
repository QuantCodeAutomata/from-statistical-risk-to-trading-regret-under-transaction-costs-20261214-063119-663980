"""Analytic optimal bands, rates, and regret constants for sign-drift and OU models (Table 1)."""

import numpy as np
import pandas as pd
from scipy import integrate, special

from src import bands, config, potentials, report


def table1() -> pd.DataFrame:
    """Table 1: h*, R*, kappa, kappa/log 2 for both models at theta = 1, c = 0.05, with the paper's values."""
    rows = []
    for model in bands.MODELS:
        paper = config.EXP1_PAPER_TABLE1[model]
        ours = {"h_star": bands.optimal_band(model), "R_star": bands.optimal_rate(model),
                "kappa": bands.regret_constant(model), "kappa_dyadic": bands.dyadic_regret_constant(model)}
        for key, value in ours.items():
            rows.append({"model": model, "quantity": key, "value": value, "paper": paper[key],
                         "abs_diff": value - paper[key],
                         "verdict": report.verdict(value, paper[key], abs_tol=1e-6)})
    return pd.DataFrame(rows)


def derivative_checks() -> pd.DataFrame:
    """Closed-form derivatives (72), (82) against independent finite differences; OU integral against quadrature."""
    rows = []
    for model in bands.MODELS:
        h = bands.optimal_band(model)
        d2_fd = bands.central_difference(lambda x: bands.fixed_band_rate(model, x), h, step=1e-4, order=2)
        dh_fd = bands.central_difference(lambda t: bands.optimal_band(model, t), 1.0)
        sigma = 1.0 if model == "sign" else 2.0
        rows.append({"model": model, "check": "d2R/dh2", "closed_form": bands.rate_second_derivative(model),
                     "independent": d2_fd})
        rows.append({"model": model, "check": "dh*/dtheta", "closed_form": bands.band_theta_derivative(model),
                     "independent": dh_fd})
        rows.append({"model": model, "check": "kappa", "closed_form": bands.regret_constant(model),
                     "independent": -0.5 * sigma * d2_fd * dh_fd ** 2})
    h = bands.optimal_band("ou")
    quad = integrate.quad(lambda z: np.exp(z * z), 0.0, h, epsabs=1e-14)[0]
    rows.append({"model": "ou", "check": "int_0^h e^{z^2} dz", "closed_form": 0.5 * np.sqrt(np.pi) * float(special.erfi(h)),
                 "independent": quad})
    df = pd.DataFrame(rows)
    df["abs_diff"] = (df["closed_form"] - df["independent"]).abs()
    return df


def archive_checks() -> pd.DataFrame:
    """Switch matching, reset compatibility, corrector stationarity and the HJB equation (59) at theta = 1."""
    rows = []
    xs = np.linspace(-1.5, 1.5, 31)
    for model in bands.MODELS:
        h = bands.optimal_band(model)
        rows.append({"model": model, "check": "switch matching f(-h)-f(h)-2c",
                     "max_abs": abs(potentials.switch_matching_gap(model))})
        rows.append({"model": model, "check": "reset compatibility (minimal reset)",
                     "max_abs": max(abs(potentials.reset_compatibility_gap(model, x, q)) for x in xs for q in (1, -1))})
        rows.append({"model": model, "check": "corrector h-derivative at h*",
                     "max_abs": max(abs(potentials.corrector_band_derivative(model, x, q)) for x in xs for q in (1, -1))})
        off_band = [x for x in (-0.9, -0.5, 0.1, 0.3, 0.7, 1.2) if abs(abs(x) - h) > 0.05]
        rows.append({"model": model, "check": "HJB residual off the band",
                     "max_abs": max(abs(potentials.hjb_residual(model, x, a)) for x in off_band for a in (-1.0, 0.0, 0.5, 1.0))})
    return pd.DataFrame(rows)


def main() -> None:
    """Compute and save Table 1 and its verification checks."""
    for name, df in (("exp1_table1", table1()), ("exp1_derivative_checks", derivative_checks()),
                     ("exp1_archive_checks", archive_checks())):
        report.save_table(df, name)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
