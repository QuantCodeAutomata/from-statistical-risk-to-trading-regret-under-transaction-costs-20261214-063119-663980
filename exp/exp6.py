"""Finite-horizon regret certificate for the fixed-refresh OU grid trader (Table 4)."""

import argparse

import pandas as pd

from src import config, montecarlo, potentials, report, tables


def certificate_table(result: dict) -> pd.DataFrame:
    """Table 4: certificate B_1(U), profit mean, plug-in and Monte Carlo outer regret intervals (eq. (92))."""
    width = config.CERT_WIDTH_COSTS * config.COST
    rows = []
    for u, paper in config.PAPER_TABLE4.items():
        h = int(abs(result["horizons"] - u).argmin())
        mean, se = montecarlo.mean_se(result["profit"][:, montecarlo.policy_index(result, "fixed_refresh"), h])
        b_direct = potentials.certificate_direct(u)
        b_endpoint = potentials.certificate_endpoint(u)
        lo, hi = max(0.0, b_direct - width - mean), b_direct - mean
        outer = (max(0.0, b_direct - width - mean - config.CI_Z * se), hi + config.CI_Z * se)
        rows.append({"U": u, "B_direct": b_direct, "B_endpoint": b_endpoint, "paper_B": paper["B"],
                     "B_verdict": report.verdict(b_direct, paper["B"], rel_tol=1e-3),
                     "mean": mean, "se": se, "paper_mean": paper["mean"], "paper_se": paper["se"],
                     "mean_verdict": report.verdict(mean, paper["mean"], se=paper["se"]),
                     "plugin_low": lo, "plugin_high": hi, "paper_plugin_low": paper["plugin"][0],
                     "paper_plugin_high": paper["plugin"][1],
                     "outer_low": outer[0], "outer_high": outer[1], "paper_outer_low": paper["outer"][0],
                     "paper_outer_high": paper["outer"][1]})
    return pd.DataFrame(rows)


def main() -> None:
    """Simulate the fixed-refresh OU trader and save the Table 4 certificate comparison."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=config.FR_N_PATHS)
    args = parser.parse_args()
    result = tables.run_fixed_refresh("ou", args.paths)
    out = certificate_table(result)
    report.save_table(out, "exp6_table4")
    print(out.T.to_string())


if __name__ == "__main__":
    main()
