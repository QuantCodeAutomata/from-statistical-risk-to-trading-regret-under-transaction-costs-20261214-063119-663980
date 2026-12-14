"""Correctors, endpoint potentials and the finite-horizon value certificate (Section 4, Theorem 4.6)."""

import numpy as np
from scipy import integrate, special

from src import bands, config


def drift(model: str, x: np.ndarray | float, theta: float = config.THETA_TRUE) -> np.ndarray | float:
    """Symmetric mean-reverting drift b_theta(x): -theta sgn(x) (sign, with sgn(0)=0) or -theta x (OU)."""
    if model == "sign":
        return -theta * np.sign(x)
    return -theta * np.asarray(x, dtype=float) if isinstance(x, np.ndarray) else -theta * x


def D_function(model: str, x: np.ndarray | float, theta: float = config.THETA_TRUE) -> np.ndarray | float:
    """D_theta(x) = (2 / w_theta(x)) int_{-inf}^x w_theta(z) dz (eq. (41)) in closed form.

    Sign (w = e^{-2 theta |x|}): 1/theta for x <= 0, (2 e^{2 theta x} - 1)/theta for x > 0.
    OU (w = e^{-theta x^2}): sqrt(pi/theta) * erfcx(-sqrt(theta) x), the scaled complementary error function.
    """
    x = np.asarray(x, dtype=float)
    if model == "sign":
        return np.where(x <= 0.0, 1.0 / theta, (2.0 * np.exp(2.0 * theta * np.maximum(x, 0.0)) - 1.0) / theta)
    return np.sqrt(np.pi / theta) * special.erfcx(-np.sqrt(theta) * x)


def I_function(model: str, x: float, theta: float = config.THETA_TRUE) -> float:
    """I_theta(x) = int_0^x D_theta(z) dz (eq. (41)); closed form for the sign model, quadrature for OU."""
    if model == "sign":
        if x <= 0.0:
            return x / theta
        return ((np.expm1(2.0 * theta * x)) / theta - x) / theta
    value, _ = integrate.quad(lambda z: float(D_function("ou", z, theta)), 0.0, x, epsabs=1e-13, epsrel=1e-13)
    return float(value)


def extension(model: str, x: float, q: int, h: float, rate: float, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """Reset-compatible extension V-bar_{theta,h}(x, q) of the frozen-band corrector (eq. (48)) with R = `rate`."""
    if q * x <= h:
        return rate * I_function(model, q * x, theta) - q * x
    return rate * I_function(model, -q * x, theta) + q * x - 2.0 * c


def potential_flat(model: str, x: float, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """V_theta(x, 0) = (V-bar_+(x) + V-bar_-(x)) / 2 at the informed band h*_theta and rate R*_theta (eq. (50))."""
    h = bands.optimal_band(model, theta, c)
    r = bands.optimal_rate(model, theta, c)
    return 0.5 * (extension(model, x, 1, h, r, theta, c) + extension(model, x, -1, h, r, theta, c))


def variance_clock(t: float, theta: float = config.THETA_TRUE) -> float:
    """OU marginal variance v_t = (1 - e^{-2 theta t}) / (2 theta) of the zero-start process."""
    return -np.expm1(-2.0 * theta * t) / (2.0 * theta)


def certificate_direct(horizon: float, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """B_theta(U) = int_0^U theta sqrt(2 v_t / pi) exp(-h*^2 / (2 v_t)) dt for the OU model (eq. (93))."""
    h = bands.optimal_band("ou", theta, c)

    def integrand(t: float) -> float:
        v = variance_clock(t, theta)
        return 0.0 if v <= 0.0 else theta * np.sqrt(2.0 * v / np.pi) * np.exp(-h * h / (2.0 * v))

    grid = sorted({0.0, *[g for g in (1.0, 4.0, 16.0, 64.0, 256.0) if g < horizon], horizon})
    return float(sum(integrate.quad(integrand, a, b, epsabs=1e-13, epsrel=1e-13, limit=200)[0]
                     for a, b in zip(grid[:-1], grid[1:])))


def certificate_endpoint(horizon: float, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """B_theta(U) = U R* + V(0,0) - E V(Y_U, 0) for the OU model (eq. (51)), with Y_U ~ N(0, v_U).

    The expectation integrates the potential against the Gaussian marginal law by adaptive quadrature with
    breakpoints at the switching levels +-h*, where the extension (48) has a kink.
    """
    h = bands.optimal_band("ou", theta, c)
    r = bands.optimal_rate("ou", theta, c)
    sd = np.sqrt(variance_clock(horizon, theta))

    def integrand(x: float) -> float:
        return potential_flat("ou", x, theta, c) * np.exp(-0.5 * (x / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))

    limit = 12.0 * sd
    expected_v = integrate.quad(integrand, -limit, limit, points=[-h, h], epsabs=1e-13, epsrel=1e-13, limit=400)[0]
    return float(horizon * r + potential_flat("ou", 0.0, theta, c) - expected_v)


def switch_matching_gap(model: str, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """f(-h*) - f(h*) - 2c with f(x) = R* I_theta(x) - x (eq. (100)); zero at the informed band."""
    h = bands.optimal_band(model, theta, c)
    r = bands.optimal_rate(model, theta, c)
    f = lambda x: r * I_function(model, x, theta) - x
    return float(f(-h) - f(h) - 2.0 * c)


def reset_compatibility_gap(model: str, x: float, q: int, theta: float = config.THETA_TRUE, c: float = config.COST) -> float:
    """V-bar(x, q) - [V(x, R(x, q)) - k(x, q, R(x, q))] under the minimal-reset rule (eq. (17)); zero when compatible.

    The reset map retains q if q x < h* and otherwise reverses to -q at cost 2c; V is the frozen-band corrector (43).
    """
    h = bands.optimal_band(model, theta, c)
    r = bands.optimal_rate(model, theta, c)
    v_cont = lambda y, p: r * I_function(model, p * y, theta) - p * y
    new_q, cost = (q, 0.0) if q * x < h else (-q, 2.0 * c)
    return float(extension(model, x, q, h, r, theta, c) - (v_cont(x, new_q) - cost))


def corrector_band_derivative(model: str, x: float, q: int, theta: float = config.THETA_TRUE, c: float = config.COST,
                              step: float = 1e-5) -> float:
    """h-derivative of the normalized extension V-bar_{theta,h}(x, q) with R = R_theta(h; c), at h = h*_theta.

    Central finite difference; vanishes at the informed band (stationarity, Proposition 4.4).
    """
    h = bands.optimal_band(model, theta, c)
    v = lambda hh: extension(model, x, q, hh, bands.fixed_band_rate(model, hh, theta, c), theta, c)
    return float((v(h + step) - v(h - step)) / (2.0 * step))


def hjb_residual(model: str, x: float, a: float, theta: float = config.THETA_TRUE, c: float = config.COST,
                 step: float = 1e-4) -> float:
    """Residual of (59): A V_theta(x, a) + a b(x) - (R* - ell_theta(x, a)), by central finite differences.

    A = (1/2) d^2/dx^2 + b d/dx and ell_theta(x, a) = |b(x)| (1 + a sgn x) 1{|x| > h*} (eq. (52)).
    """
    h = bands.optimal_band(model, theta, c)
    r = bands.optimal_rate(model, theta, c)
    v = lambda y: 0.5 * (1.0 + a) * extension(model, y, 1, h, r, theta, c) + 0.5 * (1.0 - a) * extension(model, y, -1, h, r, theta, c)
    d1 = (v(x + step) - v(x - step)) / (2.0 * step)
    d2 = (v(x + step) - 2.0 * v(x) + v(x - step)) / step ** 2
    b = float(drift(model, x, theta))
    loss = abs(b) * (1.0 + a * np.sign(x)) if abs(x) > h else 0.0
    return float(0.5 * d2 + b * d1 + a * b - (r - loss))
