"""Unit checks of the model building blocks against independent calculations."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from model import (Parameters, apap_effect, apap_effect_site, average, background, calibration_ce_ratio,
                   inflammatory_suppression, oral, oral_sum, regimens, required_fraction, residual,
                   species_kernel, turnover)


def test_turnover_matches_ode_solution_for_piecewise_linear_input():
    dt, half = .25, 2.
    time = np.arange(97) * dt
    signal = .8 * (time / 3.) * np.exp(1. - time / 3.) * (1. + .2 * np.sin(time))
    k = np.log(2) / half
    reference = solve_ivp(lambda t, s: k * (np.interp(t, time, signal) - s), (0., time[-1]), [0.],
                          t_eval=time, max_step=dt / 8, rtol=1e-10, atol=1e-12).y[0]
    assert np.allclose(turnover(signal, dt, half), reference, atol=2e-6)


def test_turnover_tracks_a_ramp_exactly():
    dt, half = .5, 3.
    time = np.arange(41) * dt
    k = np.log(2) / half
    exact = time - (1. - np.exp(-k * time)) / k  # dS/dt = k (t - S), S(0) = 0
    assert np.allclose(turnover(time, dt, half), exact, atol=1e-12)


def test_effect_site_profile_matches_ode_solution():
    dt, horizon, half, ka, ke0 = .05, 24., 2.5, 2.4, 1.3
    ke = np.log(2) / half
    time = np.arange(round(horizon / dt) + 1) * dt
    rhs = lambda t, y: [-ka * y[0], ka * y[0] - ke * y[1], ke0 * (y[1] - y[2])]
    reference = solve_ivp(rhs, (0., horizon), [1., 0., 0.], t_eval=time, rtol=1e-11, atol=1e-13).y[2]
    profile = apap_effect_site(dt, horizon, half, ka, ke0)
    assert profile.max() == pytest.approx(1.)
    assert np.allclose(profile, reference / reference.max(), atol=1e-7)


def test_oral_sum_superposes_shifted_scaled_doses():
    dt = .5
    single = np.exp(-np.arange(20) * dt)
    total = oral_sum(single, ((0, 100), (3, 50)), dt, 100.)
    expected = single.copy()
    expected[6:] += .5 * single[:14]
    assert np.allclose(total, expected)
    assert not oral_sum(single, (), dt, 100.).any()
    assert np.allclose(oral_sum(single, ((100, 100),), dt, 100.), 0.)  # dose beyond the horizon


def test_species_kernel_reproduces_peak_time_and_terminal_half_life():
    row = SimpleNamespace(tmax_h=1.5, cmax_ug_ml=7.1, terminal_half_h=1.4)
    time = np.arange(0, 12.01, .1)
    profile = species_kernel(time, row)
    assert profile[0] == 0.
    assert time[profile.argmax()] == pytest.approx(1.5)
    assert profile.max() == pytest.approx(7.1)
    assert np.interp(1.5 + 1.4, time, profile) == pytest.approx(3.55, rel=1e-3)


def test_suppression_is_zero_without_drug_and_bounded_with_drug():
    par = Parameters()
    zero = np.zeros(50)
    assert not inflammatory_suppression(zero, zero, .1, par).any()
    high = np.linspace(0., 50., 500)
    state = inflammatory_suppression(high, high, .1, par)
    assert state.min() >= 0. and state.max() < 1.


def test_calibration_inverts_the_hill_response():
    for emax, hill, ce in [(.6, 1., .4), (.8, 2., .7), (.5, .7, .2)]:
        ratio = calibration_ce_ratio(.3, ce, emax, hill)
        assert apap_effect(ce * ratio, emax, hill) == pytest.approx(.3)
    assert np.isnan(calibration_ce_ratio(.6, .4, .6, 1.))
    assert np.isnan(calibration_ce_ratio(-.1, .4, .6, 1.))


def test_background_histories():
    obs_time = np.array([0., 6., 12., 24.])
    placebo = np.array([8.1, 6.9, 4.3, 3.9])
    time = np.array([0., 3., 6., 12., 24., 48., 72.])
    pulpitis = background(time, obs_time, placebo)
    assert np.allclose(pulpitis[[0, 2, 3, 4]], placebo)
    assert pulpitis[1] == pytest.approx(7.5)
    assert pulpitis[5] == pytest.approx(3.9 / 2) and pulpitis[6] == pytest.approx(3.9 / 4)
    assert np.allclose(background(time, obs_time, placebo, "constant"), 8.1)
    assert np.allclose(background(time, obs_time, placebo, "flat_first6")[:3], 6.9)
    assert background(time, obs_time, placebo, tail_half=np.inf)[-1] == pytest.approx(3.9)
    assert placebo[0] == 8.1  # the caller's array is left untouched


@pytest.mark.parametrize("structure", ["serial", "capped_additive"])
@pytest.mark.parametrize("fraction", [.2, .6, .95])
@pytest.mark.parametrize("gain", [0., .5])
def test_required_fraction_recovers_a_known_fraction(structure, fraction, gain):
    time = np.linspace(0., 24., 481)
    untreated = 8. * np.exp(-time / 30.)
    effect = .45 + .3 * np.sin(time / 2.)  # high enough for the additive cap to act at large fractions
    suppression = .9 * (1. - np.exp(-time))
    benchmark = residual(untreated, effect, suppression, fraction, structure) + gain
    solved = required_fraction(time, untreated, benchmark, effect, suppression, gain, structure)
    assert solved == pytest.approx(fraction, abs=1e-6)
    achieved = average(benchmark - residual(untreated, effect, suppression, solved, structure), time)
    assert achieved == pytest.approx(gain, abs=1e-6)


@pytest.mark.parametrize("structure", ["serial", "capped_additive"])
def test_required_fraction_limits(structure):
    time = np.linspace(0., 24., 241)
    untreated = np.full_like(time, 6.)
    effect = np.full_like(time, .3)
    suppression = np.full_like(time, .5)
    easy = np.full_like(time, 9.)
    assert required_fraction(time, untreated, easy, effect, suppression, 0., structure) == 0.
    impossible = np.zeros_like(time)
    assert np.isnan(required_fraction(time, untreated, impossible, effect, suppression, 0., structure))
    assert np.isnan(required_fraction(time, untreated, easy, effect, np.zeros_like(time), 8., structure))


def test_residual_structures():
    untreated, effect, suppression = np.array([8., 8.]), np.array([.5, .5]), np.array([.4, .9])
    assert np.allclose(residual(untreated, effect, suppression, 0.), 4.)
    assert np.allclose(residual(untreated, effect, suppression, 1.), [2.4, .4])
    assert np.allclose(residual(untreated, effect, suppression, 1., "capped_additive"), [.8, 0.])
    with pytest.raises(ValueError):
        residual(untreated, effect, suppression, .5, "unknown")


def test_regimen_definitions():
    by_key = {reg.key: reg for reg in regimens()}
    assert len(by_key) == len(regimens())
    day_total = lambda doses: sum(dose for hour, dose in doses if hour < 24)
    assert day_total(by_key["P650"].para) == 1950 and not by_key["P650"].ace
    assert day_total(by_key["C325"].para) == 650 and day_total(by_key["C325"].ace) == 200
    assert day_total(by_key["C350q8"].ace) == 300 and by_key["C350q8"].role == "above_label_simulation_only"
    assert by_key["one_switch"].para[:2] == ((0, 325), (8, 650)) and by_key["one_switch"].ace == ((0, 100),)
    assert by_key["day1_switch"].para == oral(325, 12, 24) + oral(650, 8, start=24)
    assert max(hour for reg in by_key.values() for hour, _ in reg.para + reg.ace) < 72
