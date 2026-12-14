"""Sign-drift paired Monte Carlo: informed fixed band vs. dyadic and polynomial uninformed traders (Table 2, Figure 1)."""

import argparse

from src import config, report, tables


def main() -> None:
    """Run the sign-drift Monte Carlo and save Table 2 rows, Figure 1 values and the estimator MSE."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=config.MC_N_PATHS)
    args = parser.parse_args()
    result = tables.run_main_model("sign", args.paths)
    t2, mse, fig = tables.table2("sign", result), tables.mse_row("sign", result), tables.figure1_table("sign", result)
    report.save_table(t2, "exp3_sign_table2")
    report.save_table(mse, "exp3_sign_mse")
    report.save_table(fig, "exp3_sign_figure1")
    tables.plot_figure1({"sign": fig}, "exp3_sign_figure1.png")
    for df in (t2, mse, fig):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
