# Results: From statistical risk to trading regret under transaction costs

Paper: *From statistical risk to trading regret under transaction costs*, Kiseop Lee, arXiv:2612.17402v1 [q-fin.PM].

All experiments use simulated paths or closed-form computations (no market data). Monte Carlo experiments run at the
paper's full configuration: 2,048 paths per model for Table 2 / Figure 1, 1,024 paths per model for Tables 3 and 4,
`Delta = 1/512`, `U = 256`, `c = 0.05`, `Theta = [0.5, 2]`, 4,097-point band table with linear interpolation.
Verdict rule: "reproduced" if the value is within 10% of the paper's value or within two of the paper's reported
standard errors; "not reproduced" if the sign is opposite or the difference exceeds 50%; otherwise "partially
reproduced". Source files are named per section.

## Analytic optimal bands, rates, and regret constants for sign-drift and OU models (Table 1)
File: `exp1_table1.csv` (checks: `exp1_derivative_checks.csv`, `exp1_archive_checks.csv`).

| Model | h* | R* | kappa | kappa/log 2 | Verdict |
|---|---|---|---|---|---|
| Sign (paper) | 0.241592 | 0.616817 | 0.039742 | 0.057336 | |
| Sign (here) | 0.241592 | 0.616817 | 0.039742 | 0.057336 | reproduced (all four) |
| OU (paper) | 0.432179 | 0.468067 | 0.020870 | 0.030110 | |
| OU (here) | 0.432179 | 0.468067 | 0.020870 | 0.030110 | reproduced (all four) |

Closed-form derivatives agree with finite differences (largest difference 1e-6); switch matching, reset
compatibility, corrector stationarity at the band and the HJB residual off the band vanish to numerical precision
(`exp1_archive_checks.csv`).

## Numerical verification of the sign-drift local-loss constant via one-dimensional Gaussian integration
File: `exp2_local_loss.csv`. Gauss-Hermite and adaptive quadrature agree.

| u | u E[Lambda] here | paper | Verdict |
|---|---|---|---|
| 64 | 0.041558 | 0.041558 | reproduced |
| 256 | 0.040175 | 0.040175 | reproduced |
| 4096 | 0.039769 | 0.039769 | reproduced |

The values decrease toward the closed-form kappa = 0.039742 (excess 0.001816, 0.000433, 0.000027).

## Sign-drift paired Monte Carlo (Table 2, sign rows; Figure 1, sign panels)
Files: `exp3_sign_table2.csv`, `exp3_sign_mse.csv`, `exp3_sign_figure1.csv`, `exp3_sign_figure1.png`.

| Policy | Net rate (paper) | Net rate (here) | Gap at U=256 (paper) | Gap (here) | Update units (paper) | Units (here) |
|---|---|---|---|---|---|---|
| Informed fixed | 0.6141 | 0.6159 | | | | |
| Dyadic forced | 0.6115 | 0.6132 | 0.6676 (0.0644) | 0.6863 (0.0655) | 2.763 | 2.740 |
| Dyadic minimal | 0.6117 | 0.6134 | 0.6184 (0.0640) | 0.6418 (0.0652) | 1.058 | 1.060 |
| Polynomial minimal | 0.6118 | 0.6131 | 0.5922 (0.0593) | 0.7018 (0.0621) | 1.104 | 1.097 |

Verdicts: net rates, forced/minimal gaps and update units are reproduced. The polynomial-minimal gap differs from the
paper by 0.110, within two of the paper's standard errors (reproduced by the rule); its direction relative to the
dyadic-minimal gap is opposite to the paper's in this sample (here 0.7018 > 0.6418; paper 0.5922 < 0.6184). The
difference between the two traders is smaller than the paired Monte Carlo noise, so the ranking is not resolved at
2,048 paths. A 16,384-path run with fresh seeds (`sensitivity_large_sample.csv`) gives gaps 0.7566 (SE 0.0227,
dyadic minimal) and 0.7109 (SE 0.0216, polynomial minimal), and a paired profit difference polynomial minus dyadic of
+0.0457 (SE 0.0142), i.e. the polynomial trader has the smaller gap, as in the paper (ranking reproduced at the
larger sample).

Figure 1 gap trajectories (dyadic minimal here / paper at U = 4, 16, 64, 256): 0.477/0.45, 0.504/0.48, 0.557/0.57,
0.642/0.62 (all reproduced). Polynomial minimal: 0.497/0.45, 0.538/0.48 (partially reproduced), 0.581/0.57,
0.702/0.59 (reproduced). Pointwise intervals are in `exp3_sign_figure1.csv` and the figure.

Terminal estimator MSE at u = 256: 0.004205 here, 0.003646 in the paper, benchmark 0.003906 (partially reproduced).
The estimator is exactly Gaussian on the grid, so the Monte Carlo standard error of the MSE is about
0.003906 * sqrt(2/2048) = 0.00012; the value here is about 2.5 standard errors above the benchmark. An 8,192-path
run of the same simulation with fresh seeds gave 0.003894, consistent with the benchmark, so the excess in the
2,048-path run is attributed to sampling noise (this check is not saved in `results/`).

## OU paired Monte Carlo (Table 2, OU rows; Figure 1, OU panels)
Files: `exp4_ou_table2.csv`, `exp4_ou_mse.csv`, `exp4_ou_figure1.csv`, `exp4_ou_figure1.png`.

| Policy | Net rate (paper) | Net rate (here) | Gap at U=256 (paper) | Gap (here) | Update units (paper) | Units (here) |
|---|---|---|---|---|---|---|
| Informed fixed | 0.4660 | 0.4663 | | | | |
| Dyadic forced | 0.4644 | 0.4648 | 0.4116 (0.0724) | 0.3979 (0.0718) | 2.702 | 2.727 |
| Dyadic minimal | 0.4646 | 0.4650 | 0.3495 (0.0716) | 0.3359 (0.0700) | 1.024 | 1.032 |
| Polynomial minimal | 0.4645 | 0.4646 | 0.3850 (0.0729) | 0.4457 (0.0695) | 1.015 | 1.021 |

All rows are reproduced by the rule. The ranking found in the paper (polynomial gap larger than dyadic minimal)
holds here (0.4457 > 0.3359). At 16,384 fresh-seed paths (`sensitivity_large_sample.csv`) the two gaps are 0.3113
(SE 0.0254, dyadic minimal) and 0.3153 (SE 0.0257, polynomial minimal), with paired profit difference
polynomial minus dyadic -0.0040 (SE 0.0134): the ranking is not resolved there.
Figure 1 (dyadic minimal here/paper at U = 4, 16, 64, 256): 0.221/0.28 (partially reproduced), 0.241/0.28,
0.236/0.27, 0.336/0.35; polynomial minimal: 0.232/0.29, 0.231/0.30 (partially reproduced), 0.323/0.31, 0.446/0.39.
Terminal MSE: 0.007954 here vs 0.008369 in the paper (benchmark 0.0078125): reproduced.

## Fixed-interval parameter refreshes vs. dyadic updates: paired comparison at U = 256 (Table 3)
File: `exp5_table3.csv`.

| Model | Policy | Gap (paper) | Gap (here) | Units (paper) | Units (here) | Verdict (gap / units) |
|---|---|---|---|---|---|---|
| Sign | Dyadic minimal | 0.7279 (0.0876) | 0.5589 (0.0898) | 1.062 | 1.082 | reproduced / reproduced |
| Sign | Fixed refresh | 0.6925 (0.0809) | 0.4703 (0.0834) | 2.416 | 2.518 | partially reproduced / reproduced |
| OU | Dyadic minimal | 0.3372 (0.1015) | 0.4551 (0.1027) | 1.018 | 1.018 | reproduced / reproduced |
| OU | Fixed refresh | 0.2903 (0.0940) | 0.3420 (0.0959) | 1.549 | 1.576 | reproduced / reproduced |

Paired profit improvement of fixed refresh over dyadic minimal: sign +0.0886 (SE 0.0636) vs paper +0.0355 (0.0594);
OU +0.1131 (SE 0.0689) vs paper +0.0469 (0.0697). Neither is resolved at 1,024 paths (each is below two standard
errors), as in the paper. The sign-model gaps are below the paper's by 0.17-0.22, which exceeds two of the paper's
standard errors for the fixed-refresh row (partially reproduced); the cause was not identified (the paper's path
innovations cannot be regenerated exactly, and the paired improvement, the quantity the paper emphasizes, agrees
within noise).

## Finite-horizon regret certificate for the fixed-refresh OU grid trader (Table 4)
File: `exp6_table4.csv`.

| U | B (paper) | B (here, direct / endpoint) | Mean (SE) paper | Mean (SE) here | Plug-in paper | Plug-in here | Outer paper | Outer here |
|---|---|---|---|---|---|---|---|---|
| 16 | 7.2903 | 7.290256 / 7.290256 | 6.8089 (0.0739) | 6.9042 (0.0731) | [0.3314, 0.4814] | [0.2361, 0.3861] | [0.1866, 0.6262] | [0.0929, 0.5293] |
| 64 | 29.7575 | 29.757472 / 29.757472 | 29.4134 (0.1474) | 29.3821 (0.1515) | [0.1941, 0.3441] | [0.2254, 0.3754] | [0.0000, 0.6331] | [0.0000, 0.6723] |
| 256 | 119.6263 | 119.626338 / 119.626338 | 119.3259 (0.3022) | 118.9713 (0.3008) | [0.1504, 0.3004] | [0.5051, 0.6551] | [0.0000, 0.8927] | [0.0000, 1.2446] |

The certificate B is reproduced at all horizons, and the two quadrature evaluations (direct integral and
endpoint-potential representation) agree to the printed precision. Mean net profits are reproduced (within two of the
paper's standard errors). Plug-in and outer intervals are affine in the sample mean: they match the paper's at
U = 64 (within 0.03 at the endpoints), differ by about 0.1 at U = 16 (partially reproduced), and at U = 256 the sample mean is
0.35 lower (about 1.2 standard errors), which moves the plug-in interval to [0.5051, 0.6551] against the paper's
[0.1504, 0.3004] (not reproduced as an interval). The cause was not isolated; the discrepancy equals the difference
of sample means, which is within Monte Carlo noise. In all three rows the bracket (92) is valid (lower end below upper
end, width 3c = 0.15).

## Deviations from the paper
- Pseudo-random numbers: the paper gives only the path seeds (530913+j, 630913+j, 730914+j, 830914+j) and not the
  generator or the draw mapping; here path j uses `numpy.random.Generator(PCG64(seed_base + j))` with its innovations
  drawn in order, so the paths differ from the paper's and sampled statistics differ by Monte Carlo noise.
- Entry direction from flat is contrarian to the current price sign and the informed band enters at time 0; the
  paper does not state it.
- The forced-reset rule is implemented as reversing whenever the held position q at price x has q*x > 0 (contrarian
  to the price sign), as the paper does not state its trigger; resulting update units (2.740 sign, 2.727 OU) are close
  to the paper's (2.763, 2.702).
- Boundary triggers use >= / <=; reporting horizons are 4, 16, 64, 256 only.
- Root-finder tolerance (1e-14) and finite-difference step (1e-5) are not specified in the paper.
- The Table 3 and Table 4 runs use the dyadic and fixed-refresh policies on common 1,024 paths of each model; the
  Table 4 means come from the OU fixed-refresh run with seeds 830914+j.
- Software: Python with NumPy 1.26.4 and Numba 0.68.1 instead of the paper's NumPy 2.3.5 and Numba 0.65.1.
- `exp.sensitivity` (16,384 fresh-seed paths per model, seeds from 99991) is an additional check not in the paper.

## Not reproduced
- Exact path-level numbers of Tables 2-4 and Figure 1 cannot be matched, because the paper's random-number
  generator and draw mapping are not specified; see the verdicts above for the statistics that differ beyond Monte
  Carlo error (sign-model Table 3 gaps, Table 4 plug-in/outer intervals at U = 256 and U = 16, terminal sign MSE).
- The paper's source archive checks (`v07_` files) are not available; the archive checks reproduced here are
  recomputed from the paper's formulas.
