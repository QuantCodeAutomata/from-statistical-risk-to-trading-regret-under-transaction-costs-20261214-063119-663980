"""Numerical verification of the sign-drift local-loss constant via one-dimensional Gaussian integration."""

import pandas as pd

from src import bands, config, local_loss, report


def run() -> pd.DataFrame:
    """u * E_1[Lambda_1(theta_hat(u))] at the paper's u values by Gauss-Hermite and adaptive quadrature."""
    kappa = bands.regret_constant("sign")
    rows = []
    for u, paper in zip(config.EXP2_U_VALUES, config.EXP2_PAPER_VALUES):
        gh = local_loss.scaled_expected_loss(u)
        rows.append({"u": u, "gauss_hermite": gh, "adaptive_quad": local_loss.scaled_expected_loss_quad(u),
                     "paper": paper, "kappa_closed_form": kappa, "excess_over_kappa": gh - kappa,
                     "verdict": report.verdict(gh, paper, abs_tol=1e-6)})
    return pd.DataFrame(rows)


def main() -> None:
    """Compute and save the local-loss table."""
    df = run()
    report.save_table(df, "exp2_local_loss")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
