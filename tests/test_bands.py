"""Unit tests for analytic bands, rates and regret constants (Table 1) and the local-loss check."""

import numpy as np
import pytest

from src import bands, config, local_loss, potentials


@pytest.mark.parametrize("model,h,r,kappa,dyadic", [
    ("sign", 0.241592, 0.616817, 0.039742, 0.057336),
    ("ou", 0.432179, 0.468067, 0.020870, 0.030110),
])
def test_table1_values(model, h, r, kappa, dyadic):
    assert bands.optimal_band(model) == pytest.approx(h, abs=1e-6)
    assert bands.optimal_rate(model) == pytest.approx(r, abs=1e-6)
    assert bands.regret_constant(model) == pytest.approx(kappa, abs=1e-6)
    assert bands.dyadic_regret_constant(model) == pytest.approx(dyadic, abs=1e-6)


@pytest.mark.parametrize("model", ["sign", "ou"])
def test_band_maximises_fixed_band_rate(model):
    h = bands.optimal_band(model)
    r = bands.fixed_band_rate(model, h)
    assert r == pytest.approx(bands.optimal_rate(model))
    assert r > bands.fixed_band_rate(model, h * 0.9) and r > bands.fixed_band_rate(model, h * 1.1)


@pytest.mark.parametrize("model", ["sign", "ou"])
def test_band_decreases_in_theta_and_table_interpolates(model):
    grid, table = bands.band_table(model)
    assert grid.size == config.BAND_TABLE_SIZE and np.all(np.diff(table) < 0)
    assert np.interp(1.0, grid, table) == pytest.approx(bands.optimal_band(model), abs=1e-6)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        bands.optimal_band("bogus")


def test_derivatives_match_finite_differences():
    for model in bands.MODELS:
        h = bands.optimal_band(model)
        d2 = bands.central_difference(lambda x: bands.fixed_band_rate(model, x), h, step=1e-4, order=2)
        assert d2 == pytest.approx(bands.rate_second_derivative(model), abs=1e-5)
        dh = bands.central_difference(lambda t: bands.optimal_band(model, t), 1.0)
        assert dh == pytest.approx(bands.band_theta_derivative(model), abs=1e-6)


def test_local_loss_decreases_to_kappa_from_above():
    values = [local_loss.scaled_expected_loss(u) for u in (64.0, 256.0, 4096.0)]
    assert values == pytest.approx([0.041558, 0.040175, 0.039769], abs=1e-6)
    assert values[0] > values[1] > values[2] > bands.regret_constant("sign")
    assert local_loss.scaled_expected_loss_quad(256.0) == pytest.approx(values[1], abs=1e-7)


def test_policy_loss_zero_at_truth_positive_elsewhere():
    assert local_loss.policy_loss(1.0) == pytest.approx(0.0, abs=1e-12)
    assert local_loss.policy_loss(0.7) > 0 and local_loss.policy_loss(1.5) > 0


def test_potential_identities_hold():
    for model in bands.MODELS:
        assert abs(potentials.switch_matching_gap(model)) < 1e-8
        assert abs(potentials.corrector_band_derivative(model, bands.optimal_band(model), 1)) < 1e-4


def test_certificate_two_evaluations_agree_and_match_table4():
    for u, paper in config.PAPER_TABLE4.items():
        direct = potentials.certificate_direct(u)
        assert direct == pytest.approx(potentials.certificate_endpoint(u), abs=1e-6)
        assert direct == pytest.approx(paper["B"], abs=5e-5)
