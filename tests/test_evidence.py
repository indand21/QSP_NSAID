"""Checks of the published-aggregate statistics against independent calculations."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from evidence_analysis import (arm_effect_profiles, design_sample_size, direct_contrasts, fit_binomial,
                               per_arm_sample_size, rescue_mbma, source_dispersion_checks,
                               source_reduction_checks, source_test_checks, welch_interval)
from model import Parameters, apap_effect_site

INPUTS = Path(__file__).resolve().parents[1] / "inputs"


def test_welch_interval_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(3., 1.2, 29), rng.normal(2., .5, 24)
    low, high = welch_interval(a.mean() - b.mean(), a.var(ddof=1) / len(a), b.var(ddof=1) / len(b), len(a), len(b))
    expected = stats.ttest_ind(a, b, equal_var=False).confidence_interval(.95)
    assert (low, high) == pytest.approx((expected.low, expected.high))


def test_binomial_fit_matches_two_by_two_table():
    events, totals = np.array([48., 110.]), np.array([60., 241.])
    design = np.array([[1., 0.], [1., 1.]])
    beta, cov, fitted, _ = fit_binomial(design, events, totals)
    odds = events / (totals - events)
    assert beta[1] == pytest.approx(np.log(odds[1] / odds[0]), abs=1e-5)
    assert np.sqrt(cov[1, 1]) == pytest.approx(np.sqrt(np.sum(1. / events + 1. / (totals - events))), rel=1e-4)
    assert fitted == pytest.approx(events / totals, abs=1e-5)


def test_direct_contrasts_on_published_means():
    pain = pd.read_csv(INPUTS / "endodontic_pain.csv")
    pointwise, integrated = direct_contrasts(pain)
    late = pointwise.set_index("time_h").loc[24]
    assert late.observed_difference == pytest.approx(2.9 - .97)
    assert late.pointwise_ci_low < late.observed_difference < late.pointwise_ci_high
    # One participant missing in each arm of 30, with unobserved pain anywhere on the 0-10 scale.
    assert late.full_randomized_lower_bound == pytest.approx((2.9 - .97) * 29 / 30 - 10 / 30)
    assert late.full_randomized_upper_bound == pytest.approx((2.9 - .97) * 29 / 30 + 10 / 30)
    difference = pointwise.observed_difference.to_numpy()
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    mean_difference = trapezoid(difference, pointwise.time_h) / 24.
    pain_rows = integrated[integrated.endpoint == "time_weighted_pain_difference"]
    relief_rows = integrated[integrated.endpoint == "time_weighted_baseline_referenced_relief"]
    assert np.allclose(pain_rows.point_estimate, mean_difference)
    assert np.allclose(relief_rows.point_estimate, mean_difference - difference[0])
    # Positive correlation widens a weighted sum and narrows a baseline-referenced change.
    assert pain_rows.ci_low.is_monotonic_decreasing and relief_rows.ci_low.is_monotonic_increasing


def test_rescue_model_on_published_counts():
    data = pd.read_csv(INPUTS / "rescue_dental_6h.csv")
    par = Parameters()
    times = np.arange(1441) * .05
    ce = apap_effect_site(.05, 72., par.apap_half, par.ka, par.ke0)
    models, arms = rescue_mbma(data, times, ce, 5., par)
    assert list(models.model) == ["effect_scaled_dose", "linear_dose_per_650"]
    assert (models.participants == data.n.sum()).all() and (models.df == len(data) - 4).all()
    assert (models.ci_high < 1.).all()  # paracetamol lowers the odds of rescue in both models
    placebo = arms[arms.dose_mg == 0]
    assert np.allclose(placebo.conditional_error, 0.)
    assert np.allclose(placebo.modeled_effect_relative_to_650, 0.)
    assert np.allclose(arms[arms.dose_mg == 650].modeled_effect_relative_to_650, 1.)
    assert arms.leave_study_out_conditional.between(0., 1.).all()
    # Study intercepts make each study's fitted events match its observed events.
    for model in models.model:
        fitted = (arms["fitted_" + model] * arms.n).groupby(arms.study).sum()
        assert np.allclose(fitted, arms.groupby("study").rescued.sum(), atol=1e-3)


def test_arm_effect_profiles_match_the_closed_form_and_are_reproducible():
    pain = pd.read_csv(INPUTS / "endodontic_pain.csv")
    table = arm_effect_profiles(pain, np.random.default_rng(3), draws=2000)
    assert len(table) == 3 * 3 * 3
    row = table[(table.arm == "combo325_100") & (table.time_h == 24)].iloc[0]
    assert row.placebo_normalized_reduction == pytest.approx(1. - (.97 / 8.1) / (3.9 / 8.1))
    assert row.vas_below_baseline_scaled_placebo == pytest.approx(3.9 - .97)
    assert ((table.ci_low < table.placebo_normalized_reduction) & (table.placebo_normalized_reduction < table.ci_high)).all()
    again = arm_effect_profiles(pain, np.random.default_rng(3), draws=2000)
    pd.testing.assert_frame_equal(table, again)
    # Correlated baseline and visit means give a tighter ratio.
    width = (table.ci_high - table.ci_low).groupby(table.assumed_baseline_visit_correlation).mean()
    assert width.is_monotonic_decreasing


def test_source_checks_flag_only_the_paracetamol_placebo_comparisons():
    pain = pd.read_csv(INPUTS / "endodontic_pain.csv")
    tests = source_test_checks(pain, pd.read_csv(INPUTS / "endodontic_reported_tests.csv"))
    odd = tests[~tests.consistent_with_report]
    assert list(zip(odd.arm_a, odd.arm_b, odd.time_h)) == [("placebo", "para650", 12), ("placebo", "para650", 24)]
    assert (odd.welch_p < .001).all() and (odd.student_p < .001).all()
    reference = stats.ttest_ind_from_stats(4.3, 1.2, 28, 3.3, .9, 29, equal_var=False)
    assert odd.welch_p.iloc[0] == pytest.approx(reference.pvalue)


def test_dispersion_bound_and_percentage_reductions():
    frame = pd.DataFrame(dict(arm=["a", "a"], time_h=[0, 6], n_analyzed=[25, 25], mean_vas=[5., 9.5],
                              reported_dispersion=[1., 1.]))
    checks = source_dispersion_checks(frame)
    assert checks.largest_possible_sd.iloc[0] == pytest.approx(np.sqrt(25. * 25 / 24))
    assert list(checks.se_reading_possible) == [True, False]  # SD 5 fits a mean of 5 but not a mean of 9.5
    pain = pd.read_csv(INPUTS / "endodontic_pain.csv")
    assert (~source_dispersion_checks(pain).se_reading_possible).sum() == 8
    reductions = source_reduction_checks(pain, pd.read_csv(INPUTS / "endodontic_reported_reduction.csv"))
    assert len(reductions) == 12
    large = reductions[reductions.reported_minus_recomputed.abs() > 1.]
    assert list(zip(large.arm, large.time_h)) == [("placebo", 6), ("placebo", 24)]


def test_sample_size_matches_textbook_values():
    assert per_arm_sample_size(1., 1., power=.8) == 17
    assert per_arm_sample_size(1., 1., power=.9) == 23
    assert per_arm_sample_size(.5, 1., power=.8) == 64
    table = design_sample_size(pd.read_csv(INPUTS / "endodontic_pain.csv"))
    assert (table.n_per_arm_with_attrition > table.n_per_arm).all()
    published = table[table.sd_source == "published_dispersions"].sd_time_weighted_vas.iloc[0]
    assert published == pytest.approx(.7587, abs=1e-4)
    by_sd = table[(table.difference_or_margin_vas == .5) & (table.power == .9)].sort_values("sd_time_weighted_vas")
    assert by_sd.n_per_arm.is_monotonic_increasing
