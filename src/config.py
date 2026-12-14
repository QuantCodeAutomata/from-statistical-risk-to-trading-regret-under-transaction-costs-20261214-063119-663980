"""All experiment parameters (module-level variables only)."""

# ----------------------------------------------------------------- common model
THETA_TRUE = 1.0  # true drift parameter theta; Section 7.1
COST = 0.05  # proportional transaction cost c per unit of inventory change; Section 7.1
THETA_MIN = 0.5  # lower end of the parameter set Theta = [0.5, 2]; Section 7.1
THETA_MAX = 2.0  # upper end of the parameter set Theta = [0.5, 2]; Section 7.1
U0 = 1.0  # first epoch u_0 in variance time; Section 7.1
DELTA = 1.0 / 512.0  # observation mesh in variance time; Section 7.1
HORIZON_MAX = 256.0  # terminal horizon U in variance time; Section 7.1
REPORT_HORIZONS = (4.0, 16.0, 64.0, 256.0)  # reporting horizons U for Figure 1 / Table 2; Section 7.2
BAND_TABLE_SIZE = 4097  # uniform theta grid on [THETA_MIN, THETA_MAX] for band interpolation; Appendix E
OU_A_MIN = 1.0 / (2.0 * THETA_MAX)  # lower projection bound a_- = (2 theta_bar)^-1 for the OU occupation average; Section 5.3
OU_A_MAX = 1.0 / (2.0 * THETA_MIN)  # upper projection bound a_+ = (2 theta_underline)^-1; Section 5.3
CI_Z = 1.96  # normal quantile for pointwise 95% Monte Carlo intervals; Figure 1

# ----------------------------------------------------------- root finding / quadrature
ROOT_XTOL = 1e-14  # absolute tolerance of brentq band solves; not specified in the paper
ROOT_BRACKET_HI = 5.0  # upper end of the root bracket (c, hi) for band equations; not specified in the paper
FD_STEP = 1e-5  # step of central finite differences for derivative cross-checks; not specified in the paper

# ------------------------------------------------------------------------ exp_1
EXP1_PAPER_TABLE1 = {
    "sign": {"h_star": 0.241592, "R_star": 0.616817, "kappa": 0.039742, "kappa_dyadic": 0.057336},
    "ou": {"h_star": 0.432179, "R_star": 0.468067, "kappa": 0.020870, "kappa_dyadic": 0.030110},
}  # Table 1, Section 7.1
EXP1_DYADIC_RATIO = 2.0  # geometric epoch ratio rho of dyadic epochs; Section 7.1 / eq. (29)

# ------------------------------------------------------------------------ exp_2
EXP2_U_VALUES = (64.0, 256.0, 4096.0)  # information horizons u of the local-loss check; Section 7.1
EXP2_PAPER_VALUES = (0.041558, 0.040175, 0.039769)  # u*E[Lambda_1(theta_hat(u))] reported in Section 7.1
EXP2_KAPPA_SIGN_PAPER = 0.03974224  # limiting constant kappa_1^sign; Section 7.1
EXP2_HERMITE_NODES = 100  # Gauss-Hermite nodes for the 1-D Gaussian integral; not specified in the paper

# ------------------------------------------------------------------ exp_3 / exp_4
MC_N_PATHS = 2048  # independent paths per model; Section 7.1
SIGN_SEED_BASE = 530913  # sign-model path seed = base + j; Appendix E
OU_SEED_BASE = 630913  # OU-model path seed = base + j; Appendix E
DYADIC_EPOCH_COUNT = 8  # dyadic epochs u_k = 2^k, k = 0..7; Section 7.1
SIGN_POLY_EPOCH_COUNT = 15  # sign polynomial epochs u_k = (k+1)^2, k = 0..14; Section 7.1
SIGN_POLY_POWER = 2  # exponent p of sign polynomial epochs (k+1)^p; Section 7.1
OU_POLY_EPOCH_COUNT = 6  # OU polynomial epochs u_k = (k+1)^3, k = 0..5; Section 7.1
OU_POLY_POWER = 3  # exponent p of OU polynomial epochs (k+1)^p; Section 7.1
PAPER_TABLE2 = {
    "sign": {
        "informed": {"rate": 0.6141, "rate_se": 0.0009},
        "dyadic_forced": {"rate": 0.6115, "gap": 0.6676, "gap_se": 0.0644, "update_units": 2.763},
        "dyadic_minimal": {"rate": 0.6117, "gap": 0.6184, "gap_se": 0.0640, "update_units": 1.058},
        "poly_minimal": {"rate": 0.6118, "gap": 0.5922, "gap_se": 0.0593, "update_units": 1.104},
        "mse": 0.003646,
    },
    "ou": {
        "informed": {"rate": 0.4660, "rate_se": 0.0008},
        "dyadic_forced": {"rate": 0.4644, "gap": 0.4116, "gap_se": 0.0724, "update_units": 2.702},
        "dyadic_minimal": {"rate": 0.4646, "gap": 0.3495, "gap_se": 0.0716, "update_units": 1.024},
        "poly_minimal": {"rate": 0.4645, "gap": 0.3850, "gap_se": 0.0729, "update_units": 1.015},
        "mse": 0.008369,
    },
}  # Table 2 and Section 7.2 (rates SE 0.0009 sign, 0.0008 OU)
PAPER_FIG1 = {
    "sign": {"dyadic_minimal": (0.445, 0.475, 0.565, 0.620), "poly_minimal": (0.445, 0.475, 0.565, 0.590)},
    "ou": {"dyadic_minimal": (0.275, 0.275, 0.265, 0.350), "poly_minimal": (0.285, 0.300, 0.305, 0.385)},
}  # Figure 1 values at U = 4, 16, 64, 256

# ------------------------------------------------------------------ exp_5 / exp_6
FR_N_PATHS = 1024  # independent paths per model; Section 7.3
FR_SIGN_SEED_BASE = 730914  # sign path seed = base + j; Appendix E
FR_OU_SEED_BASE = 830914  # OU path seed = base + j; Appendix E
FR_EPOCH_COUNT = 255  # refresh epochs u_k = 1, 2, ..., 255; Section 7.3
FR_REPORT_HORIZONS = (16.0, 64.0, 256.0)  # reporting horizons of the certificate table; Section 7.4
PAPER_TABLE3 = {
    "sign": {
        "dyadic_minimal": {"gap": 0.7279, "gap_se": 0.0876, "update_units": 1.062},
        "fixed_refresh": {"gap": 0.6925, "gap_se": 0.0809, "update_units": 2.416},
        "improvement": 0.0355, "improvement_se": 0.0594,
    },
    "ou": {
        "dyadic_minimal": {"gap": 0.3372, "gap_se": 0.1015, "update_units": 1.018},
        "fixed_refresh": {"gap": 0.2903, "gap_se": 0.0940, "update_units": 1.549},
        "improvement": 0.0469, "improvement_se": 0.0697,
    },
}  # Table 3, Section 7.3
PAPER_TABLE4 = {
    16.0: {"B": 7.2903, "mean": 6.8089, "se": 0.0739, "plugin": (0.3314, 0.4814), "outer": (0.1866, 0.6262)},
    64.0: {"B": 29.7575, "mean": 29.4134, "se": 0.1474, "plugin": (0.1941, 0.3441), "outer": (0.0, 0.6331)},
    256.0: {"B": 119.6263, "mean": 119.3259, "se": 0.3022, "plugin": (0.1504, 0.3004), "outer": (0.0, 0.8927)},
}  # Table 4, Section 7.4
CERT_WIDTH_COSTS = 3.0  # certificate width in units of c (eq. (92)); Theorem 4.6

# ---------------------------------------------------------------- run settings
SIM_BATCH_PATHS = 64  # paths whose innovations are held in memory at once; implementation setting

# Large-sample check of the Table 2 comparisons
SENS_N_PATHS = 16384  # paths per model (not specified in the paper)
SENS_SEED_BASE = 99991  # first path seed, distinct from the paper bases (not specified in the paper)
