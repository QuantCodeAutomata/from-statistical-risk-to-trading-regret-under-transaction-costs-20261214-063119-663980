"""Optimal bands, long-run rates and regret constants for the sign-drift and OU models."""

from typing import Callable

import numpy as np
from scipy import optimize, special

from src import config

MODELS = ("sign", "ou")


def _check_model(model: str) -> None:
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")


def sign_band_equation(h: float, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """Sign-drift band equation 1 - exp(-2 theta h) - 2 theta (h - c) (eq. (70))."""
    return 1.0 - np.exp(-2.0 * theta * h) - 2.0 * theta * (h - c)


def ou_band_equation(h: float, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """OU band equation int_0^h e^{theta z^2} dz - (h - c) e^{theta h^2}, divided by e^{theta h^2} (eq. (77)).

    The integral equals sqrt(pi)/(2 sqrt(theta)) erfi(sqrt(theta) h); the division uses Dawson's function
    (erfi(x) e^{-x^2} = 2 dawsn(x)/sqrt(pi)) so that no overflow occurs. The root is unchanged.
    """
    return special.dawsn(np.sqrt(theta) * h) / np.sqrt(theta) - (h - c)


def optimal_band(model: str, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """Informed optimal band h*_theta, the unique root of the model's band equation on (c, inf)."""
    _check_model(model)
    if theta <= 0 or c <= 0:
        raise ValueError("theta and c must be positive")
    equation = sign_band_equation if model == "sign" else ou_band_equation
    return float(optimize.brentq(lambda h: equation(h, theta, c), c, config.ROOT_BRACKET_HI,
                                 xtol=config.ROOT_XTOL, rtol=4 * np.finfo(float).eps))


def fixed_band_rate(model: str, h: float, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """Long-run net-profit rate R_theta(h; c) = (h - c) / (Z_theta J_theta(h)) of the fixed band h (eq. (42)).

    Sign: w = e^{-2 theta |x|}, Z = 1/theta, J = (e^{2 theta h} - 1)/(2 theta) (eq. (69)).
    OU: w = e^{-theta x^2}, Z = sqrt(pi/theta), J = sqrt(pi)/(2 sqrt(theta)) erfi(sqrt(theta) h) (eq. (76)).
    """
    _check_model(model)
    if model == "sign":
        return float(2.0 * theta ** 2 * (h - c) / np.expm1(2.0 * theta * h))
    integral = np.sqrt(np.pi) / (2.0 * np.sqrt(theta)) * special.erfi(np.sqrt(theta) * h)
    return float((h - c) / (np.sqrt(np.pi / theta) * integral))


def optimal_rate(model: str, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """Optimal rate R*_theta = R_theta(h*_theta; c): theta e^{-2 theta h*} (sign) or sqrt(theta/pi) e^{-theta h*^2} (OU)."""
    h = optimal_band(model, theta, c)
    if model == "sign":
        return float(theta * np.exp(-2.0 * theta * h))
    return float(np.sqrt(theta / np.pi) * np.exp(-theta * h * h))


def rate_second_derivative(model: str, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """d^2 R / dh^2 at (h*_theta; c): -4 theta^3/(e^{2 theta h*}-1) (sign, eq. (72)); -2 theta h* R*/(h*-c) (OU, eq. (82))."""
    h = optimal_band(model, theta, c)
    if model == "sign":
        return float(-4.0 * theta ** 3 / np.expm1(2.0 * theta * h))
    return float(-2.0 * theta * h * optimal_rate(model, theta, c) / (h - c))


def band_theta_derivative(model: str, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """d h*/d theta in closed form: c/(theta(1-e^{-2 theta h*})) - h*/theta (sign, eq. (72));
    c/(4 theta^2 h* (h*-c)) - h*/(2 theta) (OU, eq. (82))."""
    h = optimal_band(model, theta, c)
    if model == "sign":
        return float(c / (theta * (1.0 - np.exp(-2.0 * theta * h))) - h / theta)
    return float(c / (4.0 * theta ** 2 * h * (h - c)) - h / (2.0 * theta))


def regret_constant(model: str, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """Polynomial-epoch regret coefficient kappa_theta = -(1/2) R'' (dh*/dtheta)^2 * Sigma_theta,
    with Sigma_theta = 1 (sign, eq. (71)) and Sigma_theta = 2 theta (OU, eq. (81)), i.e. -theta R'' (dh*/dtheta)^2."""
    _check_model(model)
    curvature = rate_second_derivative(model, theta, c)
    slope = band_theta_derivative(model, theta, c)
    asymptotic_variance = 1.0 if model == "sign" else 2.0 * theta
    return float(-0.5 * asymptotic_variance * curvature * slope ** 2)


def dyadic_regret_constant(model: str, theta: float = config.THETA_TRUE, c: float = config.COST,
                           ratio: float = config.EXP1_DYADIC_RATIO) -> float:
    """Dyadic-epoch coefficient (rho - 1)/ln(rho) * kappa_theta (eq. (29)); equals kappa/ln 2 at rho = 2."""
    return float((ratio - 1.0) / np.log(ratio) * regret_constant(model, theta, c))


def central_difference(f: Callable[[float], float], x: float, step: float = config.FD_STEP, order: int = 1) -> float:
    """Central finite difference of first or second order, used as an independent derivative check."""
    if order == 1:
        return float((f(x + step) - f(x - step)) / (2.0 * step))
    if order == 2:
        return float((f(x + step) - 2.0 * f(x) + f(x - step)) / step ** 2)
    raise ValueError("order must be 1 or 2")


def band_table(model: str, c: float = config.COST, size: int = config.BAND_TABLE_SIZE,
               lo: float = config.THETA_MIN, hi: float = config.THETA_MAX) -> tuple[np.ndarray, np.ndarray]:
    """Grid of `size` uniform parameter values on [lo, hi] and the optimal bands h*(eta) solved on it (Appendix E)."""
    grid = np.linspace(lo, hi, size)
    return grid, np.array([optimal_band(model, eta, c) for eta in grid])
