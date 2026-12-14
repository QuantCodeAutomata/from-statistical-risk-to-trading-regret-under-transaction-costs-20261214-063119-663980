"""Large-sample check of the Table 2 policy comparison with fresh path seeds (Monte Carlo precision of Section 7.2)."""

import argparse

import pandas as pd

from src import config, montecarlo, report, tables


def main() -> None:
    """Re-estimate the fixed-band gaps and the polynomial-minus-dyadic profit difference with more paths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=config.SENS_N_PATHS)
    parser.add_argument("--seed", type=int, default=config.SENS_SEED_BASE)
    args = parser.parse_args()
    rows = []
    for model in ("sign", "ou"):
        result = montecarlo.simulate(model, args.seed, args.paths, tables.main_policies(model), verbose=False)
        row = {"model": model, "n_paths": args.paths}
        for name in ("dyadic_minimal", "poly_minimal"):
            row[f"gap_{name}"], row[f"gap_{name}_se"] = montecarlo.fixed_band_gap(result, name, config.HORIZON_MAX)
        row["poly_minus_dyadic_profit"], row["poly_minus_dyadic_profit_se"] = montecarlo.paired_improvement(
            result, "poly_minimal", "dyadic_minimal")
        rows.append(row)
    df = pd.DataFrame(rows)
    report.save_table(df, "sensitivity_large_sample")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
