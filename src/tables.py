"""Shared builders of the Monte Carlo policy sets, comparison tables and figures (Tables 2-4, Figure 1)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config, montecarlo, report
from src.report import RESULTS_DIR


def main_policies(model: str) -> dict:
    """Dyadic forced, dyadic minimal and polynomial minimal policies of Section 7.1 for `model`."""
    count, power = ((config.SIGN_POLY_EPOCH_COUNT, config.SIGN_POLY_POWER) if model == "sign"
                    else (config.OU_POLY_EPOCH_COUNT, config.OU_POLY_POWER))
    return {"dyadic_forced": (montecarlo.dyadic_epochs(), "forced"),
            "dyadic_minimal": (montecarlo.dyadic_epochs(), "minimal"),
            "poly_minimal": (montecarlo.polynomial_epochs(count, power), "minimal")}


def table2(model: str, result: dict) -> pd.DataFrame:
    """Table 2 rows of one model: net rate, fixed-band gap at U = 256, update units, with the paper's values."""
    paper = config.PAPER_TABLE2[model]
    rows = []
    for name in result["policies"]:
        rate, rate_se = montecarlo.net_rate(result, name)
        p = paper[name]
        row = {"model": model, "policy": name, "rate": rate, "rate_se": rate_se, "paper_rate": p["rate"],
               "rate_verdict": report.verdict(rate, p["rate"], abs_tol=2e-3)}
        if name != "informed":
            gap, gap_se = montecarlo.fixed_band_gap(result, name, config.HORIZON_MAX)
            units = montecarlo.update_units(result, name)
            row.update({"gap": gap, "gap_se": gap_se, "paper_gap": p["gap"], "paper_gap_se": p["gap_se"],
                        "gap_verdict": report.verdict(gap, p["gap"], se=p["gap_se"]),
                        "update_units": units, "paper_update_units": p["update_units"],
                        "units_verdict": report.verdict(units, p["update_units"])})
        rows.append(row)
    return pd.DataFrame(rows)


def mse_row(model: str, result: dict) -> pd.DataFrame:
    """Terminal estimator MSE at u = 256 against the paper's value and the asymptotic benchmark."""
    benchmark = (1.0 if model == "sign" else 2.0 * config.THETA_TRUE) / config.HORIZON_MAX
    mse = montecarlo.terminal_mse(result)
    paper = config.PAPER_TABLE2[model]["mse"]
    return pd.DataFrame([{"model": model, "mse": mse, "paper_mse": paper, "asymptotic_benchmark": benchmark,
                          "verdict": report.verdict(mse, paper, rel_tol=0.10)}])


def figure1_table(model: str, result: dict) -> pd.DataFrame:
    """Gap trajectories at the reporting horizons with pointwise 95% Monte Carlo intervals (Figure 1)."""
    rows = []
    for name in ("dyadic_minimal", "poly_minimal"):
        for k, u in enumerate(result["horizons"]):
            gap, se = montecarlo.fixed_band_gap(result, name, u)
            paper = config.PAPER_FIG1[model][name][k]
            rows.append({"model": model, "policy": name, "U": u, "gap": gap, "ci_low": gap - config.CI_Z * se,
                         "ci_high": gap + config.CI_Z * se, "paper_gap": paper,
                         "verdict": report.verdict(gap, paper, abs_tol=config.CI_Z * se)})
    return pd.DataFrame(rows)


def plot_figure1(tables: dict[str, pd.DataFrame], path_name: str = "figure1_gaps.png") -> None:
    """Static plot of the gap trajectories (mean and pointwise 95% interval) for each model."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5.5 * len(tables), 4), squeeze=False)
    for ax, (model, df) in zip(axes[0], tables.items()):
        for name, sub in df.groupby("policy"):
            ax.errorbar(sub["U"], sub["gap"], yerr=[sub["gap"] - sub["ci_low"], sub["ci_high"] - sub["gap"]],
                        marker="o", capsize=3, label=name)
            ax.plot(sub["U"], sub["paper_gap"], "x--", color="gray", alpha=0.7)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("horizon U (variance time)")
        ax.set_ylabel("fixed-band gap (91)")
        ax.set_title(f"{model} model (gray x: paper)")
        ax.legend()
    fig.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / path_name, dpi=130)
    plt.close(fig)


def run_main_model(model: str, n_paths: int, verbose: bool = True) -> dict:
    """Simulate the Table 2 policy set for `model` with the paper's seeds."""
    seed = config.SIGN_SEED_BASE if model == "sign" else config.OU_SEED_BASE
    return montecarlo.simulate(model, seed, n_paths, main_policies(model), verbose=verbose)


def run_fixed_refresh(model: str, n_paths: int, verbose: bool = True) -> dict:
    """Simulate the dyadic-minimal and fixed-refresh minimal traders with the Section 7.3 seeds."""
    seed = config.FR_SIGN_SEED_BASE if model == "sign" else config.FR_OU_SEED_BASE
    policies = {"dyadic_minimal": (montecarlo.dyadic_epochs(), "minimal"),
                "fixed_refresh": (montecarlo.fixed_refresh_epochs(), "minimal")}
    return montecarlo.simulate(model, seed, n_paths, policies, horizons=config.FR_REPORT_HORIZONS, verbose=verbose)


def table3(model: str, result: dict) -> pd.DataFrame:
    """Table 3 rows of one model: paired gaps, update units and the paired improvement of fixed refresh."""
    paper = config.PAPER_TABLE3[model]
    rows = []
    for name in ("dyadic_minimal", "fixed_refresh"):
        gap, gap_se = montecarlo.fixed_band_gap(result, name, config.HORIZON_MAX)
        units = montecarlo.update_units(result, name)
        p = paper[name]
        rows.append({"model": model, "policy": name, "gap": gap, "gap_se": gap_se, "paper_gap": p["gap"],
                     "paper_gap_se": p["gap_se"], "gap_verdict": report.verdict(gap, p["gap"], se=p["gap_se"]),
                     "update_units": units, "paper_update_units": p["update_units"],
                     "units_verdict": report.verdict(units, p["update_units"])})
    imp, imp_se = montecarlo.paired_improvement(result, "fixed_refresh", "dyadic_minimal")
    rows.append({"model": model, "policy": "improvement_fixed_refresh_minus_dyadic", "gap": imp, "gap_se": imp_se,
                 "paper_gap": paper["improvement"], "paper_gap_se": paper["improvement_se"],
                 "gap_verdict": report.verdict(imp, paper["improvement"], se=paper["improvement_se"]),
                 "unresolved": abs(imp) < config.CI_Z * imp_se})
    return pd.DataFrame(rows)
