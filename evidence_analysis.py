"""Analysis of published arm-level observations. Positive pain contrasts favor combination."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, xlogy
from scipy.stats import chi2, nct, t, ttest_ind_from_stats
from model import average, apap_effect


VAS_MAX = 10.
ACTIVE_ARMS = ("piroxicam20", "combo325_100", "para650")
# Trapezoidal weights for the mean over 0-24 h from visits at 0, 6, 12 and 24 h.
VISIT_WEIGHTS = np.array([3., 6., 9., 6.]) / 24.


def arm_data(frame, arm):
    return frame.loc[frame.arm == arm].sort_values("time_h").reset_index(drop=True)


def welch_interval(estimate, var_a, var_b, n_a, n_b):
    se = np.sqrt(var_a + var_b)
    df = (var_a + var_b) ** 2 / (var_a**2 / (n_a - 1) + var_b**2 / (n_b - 1))
    half = t.ppf(.975, df) * se
    return estimate - half, estimate + half


def direct_contrasts(frame):
    p, c = (arm_data(frame, key) for key in ["para650", "combo325_100"])
    n_p, n_c = int(p.n_analyzed[0]), int(c.n_analyzed[0])
    delta = (p.mean_vas - c.mean_vas).to_numpy()
    low, high = welch_interval(delta, p.reported_dispersion**2 / n_p,
                              c.reported_dispersion**2 / n_c, n_p, n_c)
    # Unknown VAS among the patients excluded after rescue is allowed anywhere in [0,10].
    base = p.mean_vas * n_p / p.n_randomized - c.mean_vas * n_c / c.n_randomized
    result = pd.DataFrame(dict(time_h=p.time_h, para650=p.mean_vas, combo325_100=c.mean_vas,
        observed_difference=delta, pointwise_ci_low=low, pointwise_ci_high=high,
        full_randomized_lower_bound=base - 10. * (1. - n_c / c.n_randomized),
        full_randomized_upper_bound=base + 10. * (1. - n_p / p.n_randomized)))
    weights = VISIT_WEIGHTS
    rows = []
    for endpoint, w in [("time_weighted_pain_difference", weights),
                        ("time_weighted_baseline_referenced_relief", weights - np.array([1., 0., 0., 0.]))]:
        for rho in [0., .3, .6, .9]:
            correlation = np.full((4, 4), rho) + np.eye(4) * (1. - rho)
            var = [float((w * d.reported_dispersion) @ correlation @ (w * d.reported_dispersion) / n)
                   for d, n in [(p, n_p), (c, n_c)]]
            est = float(w @ delta)
            lo, hi = welch_interval(est, *var, n_p, n_c)
            rows.append((endpoint, rho, est, lo, hi))
    return result, pd.DataFrame(rows, columns=["endpoint", "assumed_within_person_correlation",
                                              "point_estimate", "ci_low", "ci_high"])


def fit_binomial(design, events, totals):
    def loss(b):
        eta = design @ b
        return float(np.sum(totals * np.logaddexp(0., eta) - events * eta))
    def score(b):
        return design.T @ (totals * expit(design @ b) - events)
    fit = minimize(loss, np.zeros(design.shape[1]), jac=score, method="BFGS", options={"gtol": 1.e-7})
    if np.max(abs(score(fit.x))) > .0001:
        raise RuntimeError(f"Rescue model did not converge: {fit.message}")
    p = expit(design @ fit.x)
    v = np.linalg.inv(design.T @ ((totals * p * (1. - p))[:, None] * design))
    return fit.x, v, p, loss(fit.x)


def rescue_mbma(data, times, ce, ratio, par):
    data = data.copy()
    early = times <= 6.
    ref = average(apap_effect(ce[early] * ratio, par.emax, par.hill), times[early])
    data["modeled_effect_relative_to_650"] = [
        average(apap_effect(ce[early] * ratio * dose / 650., par.emax, par.hill), times[early]) / ref
        for dose in data.dose_mg]
    events, totals = (data[k].to_numpy(float) for k in ["rescued", "n"])
    studies = pd.get_dummies(data.study, dtype=float)
    x = data.modeled_effect_relative_to_650.to_numpy()
    summaries = []
    for model, covariate in [("effect_scaled_dose", x), ("linear_dose_per_650", data.dose_mg.to_numpy() / 650.)]:
        design = np.column_stack([studies, covariate])
        b, cov, p, loss = fit_binomial(design, events, totals)
        saturated = -np.sum(xlogy(events, events / totals) + xlogy(totals-events, 1.-events/totals))
        dev = max(0., 2. * (loss - saturated))
        df = len(data) - len(b)
        sd = np.sqrt(cov[-1, -1])
        summaries.append(dict(model=model, participants=int(totals.sum()), arms=len(data), studies=len(studies.columns),
            beta=b[-1], beta_se=sd, odds_ratio_650_vs_placebo=np.exp(b[-1]),
            ci_low=np.exp(b[-1] - 1.96 * sd), ci_high=np.exp(b[-1] + 1.96 * sd),
            deviance=dev, df=df, lack_of_fit_p=chi2.sf(dev, df), aic_without_binomial_constants=2.*(len(b) + loss)))
        data["fitted_" + model] = p
    for study in data.study.unique():
        train = (data.study != study).to_numpy()
        active_studies = pd.get_dummies(data.loc[train, "study"], dtype=float)
        b, _, _, _ = fit_binomial(np.column_stack([active_studies, x[train]]), events[train], totals[train])
        placebo = data[(~train) & (data.dose_mg == 0)].iloc[0]
        intercept = logit(placebo.rescued / placebo.n)
        data.loc[~train, "leave_study_out_conditional"] = expit(intercept + b[-1] * x[~train])
    data["observed_fraction"] = events / totals
    data["conditional_error"] = data.leave_study_out_conditional - data.observed_fraction
    return pd.DataFrame(summaries), data


def arm_effect_profiles(frame, rng, draws=4000, correlations=(0., .5, .9)):
    """Pain removed relative to the placebo course, 1 - (arm/arm baseline)/(placebo/placebo baseline).

    The summary needs no drug model. Intervals resample the published arm means with an assumed
    correlation between an arm's baseline and visit means. Arms are independent.
    """
    placebo = arm_data(frame, "placebo")
    def draw(arm, visit, rho):
        se = (arm.reported_dispersion / np.sqrt(arm.n_analyzed)).to_numpy()[[0, visit]]
        cov = np.outer(se, se) * np.array([[1., rho], [rho, 1.]])
        sample = rng.multivariate_normal(arm.mean_vas.to_numpy()[[0, visit]], cov, size=draws)
        return sample[:, 1] / sample[:, 0]
    rows = []
    for rho in correlations:
        for visit in [1, 2, 3]:
            untreated = draw(placebo, visit, rho)
            reference = placebo.mean_vas[visit] / placebo.mean_vas[0]
            for key in ACTIVE_ARMS:
                arm = arm_data(frame, key)
                estimate = 1. - (arm.mean_vas[visit] / arm.mean_vas[0]) / reference
                low, high = np.quantile(1. - draw(arm, visit, rho) / untreated, [.025, .975])
                rows.append((key, arm.time_h[visit], rho, estimate, low, high,
                             reference * arm.mean_vas[0] - arm.mean_vas[visit]))
    return pd.DataFrame(rows, columns=["arm", "time_h", "assumed_baseline_visit_correlation",
        "placebo_normalized_reduction", "ci_low", "ci_high", "vas_below_baseline_scaled_placebo"])


def source_test_checks(frame, reported):
    """Recompute the trial's between-arm tests from its tabulated means, dispersions and counts."""
    rows = []
    for item in reported.itertuples():
        a, b = (frame[(frame.arm == key) & (frame.time_h == item.time_h)].iloc[0] for key in [item.arm_a, item.arm_b])
        stats = [a.mean_vas, a.reported_dispersion, a.n_analyzed, b.mean_vas, b.reported_dispersion, b.n_analyzed]
        welch = ttest_ind_from_stats(*stats, equal_var=False)
        student = ttest_ind_from_stats(*stats, equal_var=True)
        below, limit = item.reported[1] == "<", float(item.reported[2:])
        rows.append((item.arm_a, item.arm_b, item.time_h, item.reported, a.mean_vas - b.mean_vas, welch.statistic,
                     welch.pvalue, student.pvalue, bool((welch.pvalue < limit) == below and (student.pvalue < limit) == below)))
    return pd.DataFrame(rows, columns=["arm_a", "arm_b", "time_h", "reported", "mean_difference_a_minus_b",
                                       "welch_t", "welch_p", "student_p", "consistent_with_report"])


def source_dispersion_checks(frame):
    """Can a printed dispersion be a standard error? A 0-10 score with mean m has SD at most sqrt(m(10-m)n/(n-1))."""
    out = frame[["arm", "time_h", "n_analyzed", "mean_vas", "reported_dispersion"]].copy()
    n = out.n_analyzed
    out["sd_if_dispersion_is_se"] = out.reported_dispersion * np.sqrt(n)
    out["largest_possible_sd"] = np.sqrt(out.mean_vas * (VAS_MAX - out.mean_vas) * n / (n - 1))
    out["se_reading_possible"] = out.sd_if_dispersion_is_se <= out.largest_possible_sd
    return out


def source_reduction_checks(frame, reported):
    """Compare the trial's printed percentage reductions with those implied by its tabulated means."""
    baseline = frame[frame.time_h == 0].set_index("arm").mean_vas
    out = reported.merge(frame[["arm", "time_h", "mean_vas"]], on=["arm", "time_h"], validate="one_to_one")
    out["reduction_from_tabulated_means"] = 100. * (1. - out.mean_vas / out.arm.map(baseline))
    out["reported_minus_recomputed"] = out.reported_percent_reduction - out.reduction_from_tabulated_means
    return out.drop(columns="mean_vas")


def per_arm_sample_size(difference, sd, power=.9, alpha=.05):
    """Smallest equal arm size for a two-sided two-sample t test."""
    n = 2
    while True:
        df = 2 * n - 2
        shift = difference / (sd * np.sqrt(2. / n))
        critical = t.ppf(1. - alpha / 2., df)
        if nct.sf(critical, df, shift) + nct.cdf(-critical, df, shift) >= power:
            return n
        n += 1


def design_sample_size(frame, correlation=.6, scenarios=(1.5, 2., 2.5), attrition=.1):
    """Arm sizes for a 0-24 h time-weighted pain comparison under several between-patient SDs.

    The first SD is implied by the published dispersions and an assumed within-person correlation.
    The others are planning scenarios. A difference can be read as a superiority target or as a
    non-inferiority margin tested at one-sided alpha/2 when the true difference is zero.
    """
    matrix = np.full((4, 4), correlation) + np.eye(4) * (1. - correlation)
    variances = []
    for key in ["para650", "combo325_100"]:
        weighted = VISIT_WEIGHTS * arm_data(frame, key).reported_dispersion.to_numpy()
        variances.append(weighted @ matrix @ weighted)
    options = [("published_dispersions", float(np.sqrt(np.mean(variances))))] + [("planning_scenario", sd) for sd in scenarios]
    rows = []
    for source, sd in options:
        for difference in [.5, 1.]:
            for power in [.8, .9]:
                n = per_arm_sample_size(difference, sd, power)
                rows.append((source, sd, difference, power, n, int(np.ceil(n / (1. - attrition)))))
    return pd.DataFrame(rows, columns=["sd_source", "sd_time_weighted_vas", "difference_or_margin_vas", "power",
                                       "n_per_arm", "n_per_arm_with_attrition"])
