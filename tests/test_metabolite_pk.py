"""Checks of the formation-and-elimination metabolite model against independent solutions and the published data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

import metabolite_pk as M

PK = pd.read_csv(Path(__file__).resolve().parents[1] / "inputs" / "aceclofenac_pk.csv")


@pytest.fixture(scope="module")
def theta():
    return M.fit(PK)


def test_chain_matches_ode_solution():
    rates = [2.3, .5, 4., .09]
    time = np.linspace(0., 24., 49)
    rhs = lambda t, y: [-rates[0] * y[0], rates[0] * y[0] - rates[1] * y[1], rates[1] * y[1] - rates[2] * y[2],
                        rates[2] * y[2] - rates[3] * y[3]]
    reference = solve_ivp(rhs, (0., 24.), [1., 0., 0., 0.], t_eval=time, rtol=1e-11, atol=1e-13).y[3]
    assert np.allclose(M.chain(time, rates), reference, atol=1e-10)
    assert M.chain(np.array([0.]), rates)[0] == pytest.approx(0., abs=1e-12)  # nothing has arrived at time zero


def test_chain_with_equal_rates_stays_finite_and_close_to_its_neighbors():
    time = np.linspace(0., 12., 25)
    equal = M.chain(time, [1.5, 1.5])
    assert np.isfinite(equal).all()
    assert np.allclose(equal, 1.5 * time * np.exp(-1.5 * time), atol=1e-4)  # the limit of two equal first-order steps


def test_profiles_start_after_the_lag_and_match_a_direct_ode_solution(theta):
    time = np.arange(0., 24.0001, .05)
    curves = M.profiles(time, PK, theta)
    k_p, k_m1, k_m2 = M.fixed_rates(PK)
    ka, lag, k_d = np.exp(theta[0]), theta[1], np.exp(theta[2])
    assert all(not curve[time < lag].any() for curve in curves.values())
    share = dict(zip(M.METABOLITES, theta[7:10]))
    # States: gut, aceclofenac, then a first-pass and a systemic pool for each metabolite.
    def rhs(t, y):
        g, p, m1a, m1b, da, db, m2a, m2b = y
        return [-ka * g, ka * g - k_p * p, ka * g - k_m1 * m1a, k_p * p - k_m1 * m1b, ka * g - k_d * da,
                k_p * p - k_d * db, ka * g - k_m2 * m2a, k_d * db - k_m2 * m2b]
    since = time[time >= lag] - lag
    y = solve_ivp(rhs, (0., since[-1]), [1.] + [0.] * 7, t_eval=since, rtol=1e-11, atol=1e-14).y
    expected = {"aceclofenac": np.exp(theta[3]) * y[1],
                "hydroxyaceclofenac": np.exp(theta[4]) * (share["hydroxyaceclofenac"] * y[2] + (1. - share["hydroxyaceclofenac"]) * y[3]),
                "diclofenac": np.exp(theta[5]) * (share["diclofenac"] * y[4] + (1. - share["diclofenac"]) * y[5]),
                "hydroxydiclofenac": np.exp(theta[6]) * (share["hydroxydiclofenac"] * y[6] + (1. - share["hydroxydiclofenac"]) * y[7])}
    for name in M.SPECIES:
        assert np.allclose(curves[name][time >= lag], expected[name], rtol=1e-7, atol=1e-10)


def test_fit_describes_the_published_summaries_and_needs_the_first_pass_route(theta):
    table = M.fit_table(PK, theta, M.fit(PK, first_pass=False))
    fitted = table[table.used_in_fit]
    assert len(table) == 16 and len(fitted) == 12
    assert fitted.relative_error.abs().max() < .16
    sequential = (fitted.sequential_only / fitted.published - 1.).abs()
    assert sequential.max() > .9  # systemic formation alone puts a hydroxy metabolite peak far too late
    late = table[(table.statistic == "tmax_h") & (table.species == "hydroxydiclofenac")].iloc[0]
    assert late.sequential_only > 1.8 * late.published and abs(late.model / late.published - 1.) < .1
    half = table[table.statistic == "terminal_half_h"].set_index("species")
    assert half.model["aceclofenac"] == pytest.approx(1.4, abs=.01) and half.model["hydroxydiclofenac"] == pytest.approx(7.6, abs=.05)
    # Diclofenac is formed from circulating aceclofenac, so it cannot decline faster than its precursor.
    assert half.model["diclofenac"] == pytest.approx(half.model["aceclofenac"], abs=.02) and half.published["diclofenac"] == 1.


def test_fitted_parameters_are_inside_their_bounds_and_reported(theta):
    values = M.parameters(PK, theta)
    assert .1 < values["absorption_rate_per_h"] < 30. and 0. <= values["lag_h"] <= 1.45
    assert all(0. <= values[f"{name}_first_pass_share"] <= 1. for name in M.METABOLITES)
    assert values["aceclofenac_elimination_rate_per_h"] == pytest.approx(np.log(2) / 1.4)
    assert len(values) == 13


def test_pipeline_uses_the_mechanistic_profiles_as_a_structural_check(analysis):
    _, x, tables, summary = analysis
    checks = tables["qsp_structure_checks"].set_index(["structure", "model"])
    reduced = checks.xs("reduced_model_limit", level="model")
    assert reduced.w_fit["reference"] == pytest.approx(summary["w_fit_raw"], rel=1e-9)
    assert reduced.w_fit["mechanistic_metabolite_kinetics"] != pytest.approx(reduced.w_fit["reference"], abs=.01)
    # With the summary curves the reduced model returns the values it had before the measured curves were adopted.
    assert reduced.w_fit["kang2008_summary_curves"] == pytest.approx(.63936735, rel=1e-6)
    assert reduced.w_for_parity_day1["kang2008_summary_curves"] == pytest.approx(.71152384, rel=1e-6)
    assert reduced.day1_advantage["kang2008_summary_curves"] == pytest.approx(-.079135295, rel=1e-6)
    fit = tables["metabolite_pk_fit"]
    assert set(fit.species) == set(x.pk.species) and summary["qsp_layer"]["metabolite_model"]["lag_h"] >= 0.


def test_measured_curve_model_conserves_the_delivered_amounts():
    # Each formation route delivers a unit amount, so the area of a metabolite is its scale times the area of its unit response.
    time = np.arange(0., 600.0001, .01)
    rate = lambda half: np.log(np.log(2) / half)
    theta = np.array([np.log(2.), .2, rate(1.), rate(6.), .1, rate(.4), rate(8.), np.log(3.), np.log(.5), np.log(.7), .3, .4, .2, rate(9.)])
    curves = M.measured_model(time, theta)
    area = lambda values: np.sum((values[1:] + values[:-1]) / 2.) * .01
    k = np.exp(theta[[2, 3, 5, 6, 13]])
    assert area(curves["aceclofenac"]) == pytest.approx(3. * (.9 / k[0] + .1 / k[1]), rel=1e-4)
    assert area(curves["diclofenac"]) == pytest.approx(.5 * (.8 / k[2] + .2 / k[4]), rel=1e-4)
    assert area(curves["hydroxydiclofenac"]) == pytest.approx(.7 / k[3], rel=1e-4)
    assert all(np.all(values[time < .2] == 0.) and values.min() >= -1e-12 for values in curves.values())  # nothing before the lag
    # Without the slow phase of diclofenac the 12-parameter model is the same model with that share at zero.
    limited = M.measured_model(time, theta[:12])
    assert np.allclose(limited["diclofenac"], M.measured_model(time, np.append(theta[:12], [0., rate(9.)]))["diclofenac"])


def test_fit_to_measured_curves(analysis):
    _, x, tables, summary = analysis
    curves = pd.read_csv(Path(__file__).resolve().parents[1] / "inputs" / "hinz2003_plasma.csv")
    fit = tables["metabolite_pk_measured_fit"].set_index(["species", "time_h"])
    assert len(fit) == 3 * len(curves) and np.allclose(fit.measured_um.xs("diclofenac"), curves.diclofenac_um)
    kinetics, limited = summary["qsp_layer"]["measured_kinetics"], summary["qsp_layer"]["formation_limited_kinetics"]
    assert max(kinetics[f"{name}_rmse_over_peak"] for name in M.MEASURED) < .08
    assert kinetics["aceclofenac_fast_half_h"] < 2. < kinetics["aceclofenac_slow_half_h"]  # two phases
    # Formation from circulating aceclofenac alone leaves the tail of diclofenac too low.
    assert fit.formation_limited_um[("diclofenac", 24.)] < .5 * fit.measured_um[("diclofenac", 24.)]
    assert abs(fit.model_um[("diclofenac", 12.)] - fit.measured_um[("diclofenac", 12.)]) < .005
    assert limited["diclofenac_rmse_over_peak"] > kinetics["diclofenac_rmse_over_peak"]
    reduced = tables["qsp_structure_checks"].set_index(["structure", "model"]).xs("reduced_model_limit", level="model")
    assert reduced.w_fit["kinetics_fitted_to_measured_curves"] == pytest.approx(reduced.w_fit["reference"], abs=.02)
