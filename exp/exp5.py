"""Fixed-interval parameter refreshes vs. dyadic updates: paired comparison at U = 256 (Table 3)."""

import argparse

from src import config, report, tables


def main() -> None:
    """Simulate both models and save the Table 3 comparison."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=config.FR_N_PATHS)
    args = parser.parse_args()
    frames = [tables.table3(m, tables.run_fixed_refresh(m, args.paths)) for m in ("sign", "ou")]
    out = frames[0]._append(frames[1], ignore_index=True)
    report.save_table(out, "exp5_table3")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
