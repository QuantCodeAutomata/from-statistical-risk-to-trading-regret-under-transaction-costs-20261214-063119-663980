"""Local policy loss of the sign-drift model and its Gaussian expectation (Section 7.1, eq. (28))."""

import numpy as np
from scipy import integrate

from src import bands, config


def policy_loss(eta: float, model: str = "sign", theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """Lambda_theta(eta) = R*_theta - R_theta(h*_eta; c): rate loss under the true theta of the band chosen for eta."""
    return bands.optimal_rate(model, theta, c) - bands.fixed_band_rate(model, bands.optimal_band(model, eta, c), theta, c)


def projected_estimator(z: np.ndarray, lo: float = config.THETA_MIN, hi: float = config.THETA_MAX) -> np.ndarray:
    """theta_hat = Proj_[lo, hi](z) of the score ratio z = Z_u / u (eq. (68))."""
    return np.clip(z, lo, hi)


def scaled_expected_loss(u: float, n_nodes: int = config.EXP2_HERMITE_NODES, theta: float = config.THETA_TRUE,
                         c: float = config.COST) -> float:
    """u * E_theta[Lambda_theta(theta_hat(u))] with Z_u/u ~ N(theta, 1/u) (eq. (67)), by Gauss-Hermite quadrature.

    Substitution z = theta + sqrt(2/u) x turns the normal expectation into sum_i w_i f(z_i) / sqrt(pi).
    """
    if u <= 0:
        raise ValueError("u must be positive")
    x, w = np.polynomial.hermite.hermgauss(n_nodes)
    eta = projected_estimator(theta + np.sqrt(2.0 / u) * x)
    loss = np.array([policy_loss(e, "sign", theta, c) for e in eta])
    return float(u * np.sum(w * loss) / np.sqrt(np.pi))


def scaled_expected_loss_quad(u: float, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """Independent check of `scaled_expected_loss` by adaptive quadrature against the N(theta, 1/u) density."""
    sd = 1.0 / np.sqrt(u)

    def integrand(z: float) -> float:
        density = np.exp(-0.5 * ((z - theta) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))
        return policy_loss(float(np.clip(z, config.THETA_MIN, config.THETA_MAX)), "sign", theta, c) * density

    pts = [config.THETA_MIN, theta, config.THETA_MAX]
    lo, hi = theta - 12.0 * sd, theta + 12.0 * sd
    value, _ = integrate.quad(integrand, lo, hi, points=[p for p in pts if lo < p < hi], limit=400, epsabs=1e-13)
    return float(u * value)
