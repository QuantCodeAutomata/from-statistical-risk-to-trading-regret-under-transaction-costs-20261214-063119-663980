"""Unit tests of the shared Monte Carlo pipeline on short synthetic paths."""

import numpy as np
import pytest

from data.generate_synthetic import generate_innovations
from src import config, montecarlo

SHORT = 8.0
POLICIES = {"dyadic_minimal": (montecarlo.dyadic_epochs(3), "minimal"),
            "dyadic_forced": (montecarlo.dyadic_epochs(3), "forced")}


def run(model, n_paths=16, policies=POLICIES, seed=1, horizons=(4.0, 8.0)):
    return montecarlo.simulate(model, seed, n_paths, policies, horizons=horizons, u_max=SHORT, verbose=False)


def test_innovations_independent_of_batching():
    a = generate_innovations(5, 0, 4, 50)
    b = generate_innovations(5, 2, 2, 50)
    assert np.array_equal(a[2:], b)
    with pytest.raises(ValueError):
        generate_innovations(5, 0, 1, 0)


@pytest.mark.parametrize("model", ["sign", "ou"])
def test_deterministic_and_shapes(model):
    r1, r2 = run(model), run(model)
    assert r1["profit"].shape == (16, 3, 2)
    assert np.array_equal(r1["profit"], r2["profit"])
    assert r1["policies"] == ["informed", "dyadic_minimal", "dyadic_forced"]


@pytest.mark.parametrize("model", ["sign", "ou"])
def test_forced_resets_turn_over_more_than_minimal(model):
    r = run(model, n_paths=64, seed=3)
    assert montecarlo.update_units(r, "dyadic_forced") > montecarlo.update_units(r, "dyadic_minimal")


def test_entry_cost_charged_to_informed_and_update_units_include_entry():
    r = run("ou", n_paths=8)
    assert np.all(r["update_units"][:, 1:] >= 1.0)
    assert np.all(r["update_units"][:, 0] == 0.0)


def test_no_lookahead_prefix_profit_independent_of_horizon():
    long = montecarlo.simulate("sign", 7, 4, POLICIES, horizons=(4.0, 8.0), u_max=8.0, verbose=False)
    longer = montecarlo.simulate("sign", 7, 4, POLICIES, horizons=(4.0, 8.0), u_max=12.0, verbose=False)
    assert np.allclose(long["profit"][:, :, 0], longer["profit"][:, :, 0])


def test_estimators_stay_in_parameter_set():
    for model in ("sign", "ou"):
        r = run(model, n_paths=32)
        assert np.all(r["theta_final"] >= config.THETA_MIN - 1e-12) and np.all(r["theta_final"] <= config.THETA_MAX + 1e-12)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        montecarlo.simulate("bogus", 1, 2, POLICIES, u_max=SHORT)
    with pytest.raises(ValueError):
        montecarlo.simulate("ou", 1, 2, {"informed": (np.array([1.0]), "minimal")}, u_max=SHORT)
    with pytest.raises(ValueError):
        montecarlo.to_steps([1.0001])


def test_statistics_helpers():
    m, se = montecarlo.mean_se(np.array([1.0, 2.0, 3.0]))
    assert m == 2.0 and se == pytest.approx(1.0 / np.sqrt(3))
    assert list(montecarlo.fixed_refresh_epochs(3)) == [1.0, 2.0, 3.0]
    assert list(montecarlo.polynomial_epochs(3, 2)) == [1.0, 4.0, 9.0]


def test_ou_informed_rate_near_theory_on_moderate_sample():
    r = montecarlo.simulate("ou", 11, 64, {"d": (montecarlo.dyadic_epochs(3), "minimal")}, horizons=(32.0,),
                            u_max=32.0, verbose=False)
    rate, se = montecarlo.net_rate(r, "informed", 32.0)
    assert abs(rate - 0.468067) < 5 * se + 0.03
