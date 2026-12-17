"""Checks of the mechanistic pathway layer against independent solutions and its own limits."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp, trapezoid

from scipy.stats import spearmanr

from qsp_layer import (ENSEMBLES, POPULATION_SIZE, RESOLUTION_RATES, SCAN, SINGLE_COMBO, SINGLE_PARA, Layer, cox2_enzyme,
                       evaluate, lag, latin_hypercube, load_parameters, load_piroxicam, paracetamol_um_per_mg, prcc,
                       reduced_limit, sample_parameters, saturation, simulate)

INPUTS = Path(__file__).resolve().parents[1] / "inputs"


@pytest.fixture(scope="module")
def q():
    return load_parameters(INPUTS / "qsp_parameters.csv")


@pytest.fixture(scope="module")
def piroxicam():
    return load_piroxicam(INPUTS)


def inputs_on_grid(dt=.05, horizon=24.):
    time = np.arange(round(horizon / dt) + 1) * dt
    stimulus = np.exp(-time / 30.)
    drive2 = 5. * time**2 * np.exp(-time)
    apap = 60. * (np.exp(-.28 * time) - np.exp(-2.4 * time))
    return time, stimulus, drive2, drive2 * .024 / .43, apap


def test_parameter_ledger_is_complete_and_sourced(q):
    ledger = pd.read_csv(INPUTS / "qsp_parameters.csv")
    assert set(ledger.status) <= {"measured", "derived", "assumed", "exploratory"}
    assert ledger[ledger.status == "derived"].source.notna().all()
    assert set(ledger.sampling) <= {"fixed", "uniform", "log_uniform"}
    assert (ledger[ledger.sampling != "fixed"].low < ledger[ledger.sampling != "fixed"].high).all()
    assert (ledger[ledger.sampling == "log_uniform"].low > 0.).all()
    assert ledger[ledger.status == "measured"].source.notna().all()
    assert ((ledger.low.isna() | (ledger.low <= ledger.value)) & (ledger.high.isna() | (ledger.value <= ledger.high))).all()
    known = set(pd.read_csv(INPUTS / "evidence_sources.csv").id)
    cited = {item.strip() for cell in ledger.source.dropna() for item in cell.split(";")}
    assert cited <= known
    assert q.diclofenac_ic50_cox2_um == .024 and q.apap_ic50_cox2_um == 25.8
    assert q.hydroxydiclofenac_ic50_cox2_um == .76 and q.apap_auc_um_h_per_1000mg == 416.1  # measured, no longer assumed
    assert dict(ledger.status.value_counts()) == {"assumed": 8, "measured": 7, "derived": 3, "exploratory": 1}
    assert q.feedback == 0. and q.resolution_rate_per_h == 0.  # the unsupported mechanisms are off by default
    ledger.loc[0, "parameter"] = "misnamed"
    with pytest.raises(ValueError):
        load_parameters_from(ledger)


def load_parameters_from(frame):
    import tempfile
    with tempfile.TemporaryDirectory(prefix="qsp_ledger_") as folder:
        path = Path(folder) / "ledger.csv"
        frame.to_csv(path, index=False)
        return load_parameters(path)


def test_lag_and_saturation_limits():
    signal = np.linspace(0., 1., 11)
    assert np.array_equal(lag(signal, .1, 0.), signal)
    assert lag(signal, .1, 2.)[-1] < signal[-1]
    assert saturation(1., .3) == pytest.approx(1.) and saturation(0., .3) == 0.
    assert saturation(.5, np.inf) == .5
    assert saturation(.5, .1) > saturation(.5, 1.) > .5  # a saturated response loses less for the same fall


def test_paracetamol_profile_matches_closed_form(q):
    from model import Parameters, apap_effect_site, apap_plasma_unit_area, turnover
    time = np.arange(0., 120.0001, .01)
    p = Parameters()
    ke = np.log(2) / p.apap_half
    profile = paracetamol_um_per_mg(time, q, p)
    shape = np.exp(-ke * time) - np.exp(-p.ka * time)
    assert profile[0] == 0.
    assert time[profile.argmax()] == pytest.approx(np.log(p.ka / ke) / (p.ka - ke), abs=.01)
    assert np.allclose(profile * shape.max(), profile.max() * shape, atol=1e-12)  # one-compartment shape
    assert trapezoid(1000 * profile, time) == pytest.approx(q.apap_auc_um_h_per_1000mg, rel=1e-4)  # the measured area after 1000 mg
    # A slow second phase keeps the area and reduces to the one-compartment curve when its share is zero.
    slow = replace(p, apap_half=1.9, apap_slow_half=4.47, apap_slow_share=.2)
    assert trapezoid(1000 * paracetamol_um_per_mg(time, q, slow), time) == pytest.approx(q.apap_auc_um_h_per_1000mg, rel=1e-4)
    assert np.allclose(apap_plasma_unit_area(time, p.ka, p.apap_half, 4.47, 0.), apap_plasma_unit_area(time, p.ka, p.apap_half))
    # The effect site is the plasma curve passed through first-order equilibration, with and without the slow phase.
    for params in (p, slow):
        plasma = apap_plasma_unit_area(time[:7201], params.ka, params.apap_half, params.apap_slow_half, params.apap_slow_share)
        expected = turnover(plasma, .01, np.log(2) / params.ke0)
        effect = apap_effect_site(.01, 72., params.apap_half, params.ka, params.ke0, params.apap_slow_half, params.apap_slow_share)
        assert np.allclose(effect, expected / expected.max(), atol=2e-5)


def test_enzyme_matches_ode_solution_with_feedback(q):
    time, stimulus, drive2, drive1, apap = inputs_on_grid()
    variant = replace(q, feedback=.6, cox2_half_h=4.)
    a2 = 1. / ((1. + drive2) * (1. + apap / q.apap_ic50_cox2_um))
    a1 = 1. / ((1. + drive1) * (1. + apap / q.apap_ic50_cox1_um))
    k, b, f = np.log(2) / 4., .6, q.cox1_share
    def rhs(t, e):
        i, x1, x2 = (np.interp(t, time, v) for v in (stimulus, a1, a2))
        return k * (i * (1. - b + b * (f * x1 + (1. - f) * e * x2)) - e)
    reference = solve_ivp(rhs, (0., time[-1]), [1.], t_eval=time, max_step=.01, rtol=1e-10, atol=1e-12).y[0]
    assert np.allclose(cox2_enzyme(.05, stimulus, a1, a2, variant), reference, atol=2e-5)


def test_enzyme_stays_at_baseline_when_nothing_changes(q):
    ones = np.ones(500)
    for feedback in [0., .5, .9]:
        assert np.allclose(cox2_enzyme(.05, ones, ones, ones, replace(q, feedback=feedback)), 1., atol=1e-12)
    assert np.allclose(cox2_enzyme(.05, ones, ones, ones, replace(q, cox2_half_h=0.)), 1.)
    with pytest.raises(ValueError):
        cox2_enzyme(.05, ones, ones, ones, replace(q, feedback=1.))


def test_quasi_steady_pge2_agrees_with_a_fast_explicit_state(q):
    time, stimulus, drive2, drive1, apap = inputs_on_grid()
    variant = replace(q, feedback=.5, sens_k=.5, sens_half_h=2.)
    path = simulate(.05, stimulus, drive2, drive1, apap, variant)
    # The approximation shifts prostaglandin E2 by its own time constant, so a 6 s half-life leaves a small error.
    kp, ke, kz = np.log(2) * 600., np.log(2) / variant.cox2_half_h, np.log(2) / variant.sens_half_h
    b, f = variant.feedback, variant.cox1_share
    def rhs(t, y):
        p, e, z = y
        i, x1, x2 = (np.interp(t, time, v) for v in (stimulus, path.cox1_activity, path.cox2_activity))
        return [kp * (f * x1 + (1. - f) * e * x2 - p), ke * (i * (1. - b + b * p) - e), kz * (saturation(p, .5) - z)]
    full = solve_ivp(rhs, (0., time[-1]), [1., 1., 1.], t_eval=time, method="LSODA", max_step=.01, rtol=1e-9, atol=1e-11).y
    assert np.max(np.abs(path.pge2 - full[0])) < .01
    assert np.max(np.abs(path.cox2_enzyme - full[1])) < .002
    assert np.max(np.abs(path.sensitization - full[2])) < .002


def test_untreated_pathway_and_zero_suppression(analysis, q):
    _, x, _, _ = analysis
    layer = Layer(x, q)
    assert np.allclose(layer.untreated.cox1_activity, 1.) and np.allclose(layer.untreated.cox2_activity, 1.)
    assert layer.untreated.pge2[0] == pytest.approx(1.) and layer.untreated.sensitization[0] == pytest.approx(1.)
    assert not layer.suppression().any()
    assert np.allclose(Layer(x, q, "constant").untreated.pge2, 1.)
    with pytest.raises(ValueError):
        Layer(x, q, "unknown")


def test_layer_collapses_to_the_reduced_model(analysis, q):
    _, x, tables, summary = analysis
    collapsed = Layer(x, reduced_limit(q, x.p), "constant")
    for reg in x.regs:
        assert np.allclose(collapsed.suppression(reg.para, reg.ace), x.drive(reg.ace, x.p), atol=1e-10)
    ratio, w = collapsed.calibrate()
    assert ratio == pytest.approx(summary["peak_over_ec50_fit"], rel=1e-9)
    assert w == pytest.approx(summary["w_fit_raw"], rel=1e-9)
    parity = tables["regimen_thresholds"].query(
        "regimen=='C325' and start_h==0 and end_h==24 and structure=='serial' and target_vas==0").fraction_required.iloc[0]
    # The layer recalibrates paracetamol for each w, which changes nothing while paracetamol acts centrally only.
    assert collapsed.parity_fraction() == pytest.approx(parity, abs=1e-8)
    limit = tables["qsp_scenarios"].set_index("scenario").loc["reduced_model_limit"]
    transient = tables["structural_alternatives"].set_index("structure").loc["transient_6h_fit"]
    assert limit.day1_advantage == pytest.approx(transient.repeated_day1_advantage, abs=1e-9)
    assert limit.combo_error_24 == pytest.approx(transient.error_24, abs=1e-9)


def test_blood_inhibition_is_the_assay_hyperbola(analysis, q):
    _, x, _, _ = analysis
    layer = Layer(x, replace(q, hydroxydiclofenac_ic50_cox2_um=np.inf, hydroxydiclofenac_ic50_cox1_um=np.inf))
    cox1, cox2 = layer.blood_inhibition(ace=((0, 100),))
    peak = x.species["diclofenac"].max() * 1000. / 296.15
    drive2 = (peak / q.diclofenac_ic50_cox2_um) ** q.diclofenac_hill_cox2
    drive1 = (peak / q.diclofenac_ic50_cox1_um) ** q.diclofenac_hill_cox1
    assert cox2.max() == pytest.approx(drive2 / (1. + drive2)) and cox1.max() == pytest.approx(drive1 / (1. + drive1))
    # The Hill slopes reproduce the inhibitions that the source calculated from its own in vitro curves.
    full = Layer(x, q)
    at_peak2, at_peak1 = full.nsaid_drives(np.array([.39]), np.zeros(1))
    assert at_peak2[0] / (1. + at_peak2[0]) == pytest.approx(.976, abs=.003) and at_peak1[0] / (1. + at_peak1[0]) == pytest.approx(.464, abs=.005)
    trough2, trough1 = full.nsaid_drives(np.array([.068]), np.zeros(1))  # steady-state trough read from the figure
    assert trough2[0] / (1. + trough2[0]) == pytest.approx(.798, abs=.02) and trough1[0] / (1. + trough1[0]) == pytest.approx(.071, abs=.01)
    metabolite, spared = full.nsaid_drives(np.zeros(1), np.array([.28]))
    assert metabolite[0] / (1. + metabolite[0]) == pytest.approx(.063, abs=.003) and spared[0] < .04
    apap_cox1, apap_cox2 = layer.blood_inhibition(para=((0, 1000),))
    c = layer.paracetamol_um(((0, 1000),)).max()
    assert apap_cox2.max() == pytest.approx(c / (c + q.apap_ic50_cox2_um))
    assert apap_cox2.max() > apap_cox1.max()  # paracetamol is the more selective for cyclooxygenase-2 in whole blood


def test_mechanisms_move_suppression_in_the_expected_direction(analysis, q):
    _, x, _, _ = analysis
    i6, i24 = round(6 / x.dt), round(24 / x.dt)
    base = Layer(x, q)
    assert (base.s_combo >= -1e-12).all() and (base.s_combo < 1.).all()
    assert not Layer(x, replace(q, apap_peripheral_scale=0.)).s_para.any()  # central-only paracetamol leaves the site alone
    assert Layer(x, replace(q, tissue_partition=1.)).s_combo[i6] > base.s_combo[i6]
    for later in [replace(q, tissue_half_h=12.), replace(q, feedback=.9), replace(q, sens_half_h=12.)]:
        assert Layer(x, later).s_combo[i24] > base.s_combo[i24]
    assert Layer(x, replace(q, cox1_share=.5)).s_combo[i6] < base.s_combo[i6]  # aceclofenac spares cyclooxygenase-1


def test_recovery_factor(analysis, q):
    _, x, _, _ = analysis
    constant = np.full_like(x.t, .4)
    assert np.array_equal(Layer(x, q).recovery(constant), np.ones_like(x.t))
    factor = Layer(x, replace(q, resolution_rate_per_h=.2)).recovery(constant)
    assert np.allclose(factor, np.exp(-.2 * .4 * x.t))


def test_calibration_reproduces_both_six_hour_means(analysis, q, piroxicam):
    _, x, _, _ = analysis
    layer = Layer(x, replace(q, tissue_partition=1.))
    ratio, w = layer.calibrate()
    assert 0. < w < 1.
    i = layer.index(6)
    assert layer.single_dose_curve("para650", ratio, w)[i] == pytest.approx(3.9, abs=1e-9)
    assert layer.single_dose_curve("combo325_100", ratio, w)[i] == pytest.approx(3.5, abs=1e-9)
    level = layer.calibrate_piroxicam(w, piroxicam.half_h)
    assert layer.single_dose_curve("piroxicam20", 0., w, layer.piroxicam_drive(level, piroxicam.half_h))[i] == pytest.approx(3.3, abs=1e-6)
    row = evaluate(layer, "check", piroxicam)
    assert row["admissible"] and row["heldout_points"] == 6
    assert all(np.isfinite(row[f"piroxicam_{assay}_error_{hour}"]) for assay in ("wba", "whma") for hour in (6, 12, 24))
    assert row["piroxicam_wba_error_6"] > row["piroxicam_whma_error_6"]  # the weaker potency leaves more pain
    assert row["para_error_6"] == pytest.approx(0., abs=1e-9) and row["combo_error_6"] == pytest.approx(0., abs=1e-9)
    assert layer.day1_advantage(layer.ratio_for(row["w_for_parity_day1"]), row["w_for_parity_day1"]) == pytest.approx(0., abs=1e-8)


def test_inadmissible_fits_are_flagged_and_left_blank(analysis, q, piroxicam):
    _, x, tables, _ = analysis
    assert evaluate(Layer(x, q), "reference", piroxicam)["admissible"]
    row = evaluate(Layer(x, replace(q, sens_half_h=12.)), "slow sensitization", piroxicam)
    assert row["w_fit"] > 1. and not row["admissible"]
    assert np.isnan(row["day1_advantage"]) and np.isnan(row["heldout_rmse"]) and np.isnan(row["piroxicam_wba_error_6"])
    slow = evaluate(Layer(x, replace(q, tissue_half_h=12.)), "retention", piroxicam)
    assert np.isnan(slow["w_fit"]) and not slow["admissible"]  # no fraction reproduces the 6-hour means
    for name in ["qsp_scenarios", "qsp_mechanism_scan", "qsp_resolution"]:
        table = tables[name]
        assert table[~table.admissible].day1_advantage.isna().all()
        assert table[table.admissible].w_fit.between(0., 1.).all()


def test_scan_and_resolution_tables_cover_their_grids(analysis):
    _, _, tables, _ = analysis
    scan = tables["qsp_mechanism_scan"]
    assert len(scan) == np.prod([len(v) for v in SCAN.values()]) == 216
    assert len(scan.drop_duplicates(list(SCAN))) == len(scan) and (scan.resolution_rate_per_h == 0.).all()
    resolution = tables["qsp_resolution"]
    assert len(resolution) == len(tables["qsp_scenarios"]) * len(RESOLUTION_RATES)
    assert set(resolution.resolution_rate_per_h) == set(RESOLUTION_RATES)
    markers = tables["qsp_biomarkers"]
    assert set(markers.time_h) == {0, 2, 4, 6, 8, 12, 18, 24}
    start = markers[markers.time_h == 0]
    assert not start.blood_cox2_inhibition.any() and np.allclose(start.site_pge2_vs_untreated, 1.)
    # Blood readings do not depend on what happens at the site, so they are the same in every scenario.
    spread = markers.groupby(["schedule", "time_h"]).blood_cox2_inhibition.agg(np.ptp)
    assert np.allclose(spread, 0.)


def test_latin_hypercube_fills_every_stratum_once():
    rng = np.random.default_rng(7)
    points = latin_hypercube(50, 4, rng)
    assert points.shape == (50, 4) and points.min() >= 0. and points.max() < 1.
    for column in points.T:
        assert sorted(np.floor(column * 50).astype(int)) == list(range(50))


def test_sampled_parameters_stay_in_their_ledger_ranges(q):
    ledger = pd.read_csv(INPUTS / "qsp_parameters.csv").set_index("parameter")
    first, names = sample_parameters(q, ledger.reset_index(), 200, np.random.default_rng(3), ENSEMBLES["pathway"][0])
    assert "resolution_rate_per_h" not in names and len(names) == 18
    assert all(v.resolution_rate_per_h == 0. for v in first)
    for name in names:
        values = np.array([getattr(v, name) for v in first])
        assert values.min() >= ledger.low[name] and values.max() <= ledger.high[name]
    partition = np.array([v.tissue_partition for v in first])  # log-uniform: half the draws fall below the geometric mean
    assert np.mean(partition < np.sqrt(.1 * 1.)) == pytest.approx(.5, abs=.01)
    area = np.array([v.apap_auc_um_h_per_1000mg for v in first])  # uniform: half fall below the midpoint
    assert np.mean(area < 416.1) == pytest.approx(.5, abs=.01)
    second, names2 = sample_parameters(q, ledger.reset_index(), 50, np.random.default_rng(3), ENSEMBLES["pathway_with_resolution"][0])
    assert names2 == names + ["resolution_rate_per_h"] and max(v.resolution_rate_per_h for v in second) <= .5


def test_partial_rank_correlation_against_independent_calculations():
    rng = np.random.default_rng(11)
    x = rng.random((400, 3))
    signs, p_values = prcc(x, np.exp(3. * x[:, 0]) - 5. * x[:, 1] ** 3)  # rises with the first input, falls with the second
    assert signs[0] > .9 and signs[1] < -.7 and abs(signs[2]) < .2
    assert p_values[0] < 1e-6 and p_values[1] < 1e-6 and p_values[2] > .01
    noisy = x[:, 0] + rng.normal(0., .5, 400)
    one, p_one = prcc(x[:, :1], noisy)
    reference = spearmanr(x[:, 0], noisy)
    assert one[0] == pytest.approx(reference.statistic, abs=1e-12)  # with one input it is the rank correlation
    assert p_one[0] == pytest.approx(reference.pvalue, rel=1e-6)
    # With several inputs it equals the correlation of rank residuals after regressing out the other inputs.
    from scipy.stats import rankdata
    y = 2. * x[:, 0] - x[:, 1] + rng.normal(0., .3, 400)
    ranks = np.column_stack([rankdata(c) for c in np.column_stack([x, y]).T])
    def residual(target, others):
        design = np.column_stack([np.ones(len(target)), others])
        return target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
    direct = np.corrcoef(residual(ranks[:, 0], ranks[:, 1:3]), residual(ranks[:, 3], ranks[:, 1:3]))[0, 1]
    assert prcc(x, y)[0][0] == pytest.approx(direct, abs=1e-10)


def test_population_table_and_its_summary_agree(analysis):
    _, _, tables, summary = analysis
    population, table = tables["qsp_virtual_population"], tables["qsp_population_summary"].set_index(["ensemble", "criterion"])
    assert len(population) == POPULATION_SIZE * len(ENSEMBLES)
    assert (population[population.ensemble == "pathway"].resolution_rate_per_h == 0.).all()
    assert (population[population.ensemble == "pathway_with_resolution"].resolution_rate_per_h > 0.).all()
    held = [f"{arm}_error_{hour}" for arm in ["para", "combo", "piroxicam"] for hour in [12, 24]]
    for ensemble, group in population.groupby("ensemble"):
        fit = group[group.admissible]
        rows = table.loc[ensemble]
        assert rows.sets["sampled"] == len(group) and rows.sets["admissible"] == len(fit)
        assert fit.w_fit.between(0., 1.).all() and group[~group.admissible].day1_advantage.isna().all()
        for tag, tolerance in [("0p5", .5), ("1", 1.)]:
            inside = fit[held].notna().all(axis=1) & (fit[held].abs() <= tolerance).all(axis=1)
            assert rows.sets[f"all_arms_within_{tag}"] == inside.sum()
            assert rows.sets[f"all_arms_within_{tag}"] <= rows.sets[f"combination_within_{tag}"] <= len(fit)
        assert rows.sets["all_arms_within_0p5"] <= rows.sets["all_arms_within_1"]
        assert rows.day1_advantage_median["admissible"] == pytest.approx(fit.day1_advantage.median())
        assert summary["qsp_layer"]["populations"][ensemble]["admissible"] == len(fit)


def test_hypothesis_table_partitions_the_scan(analysis):
    _, _, tables, _ = analysis
    hypotheses, scan = tables["qsp_hypotheses"], tables["qsp_mechanism_scan"]
    for name in ["site_retention", "cox2_feedback", "slow_sensitization", "peripheral_paracetamol"]:
        rows = hypotheses[hypotheses.hypothesis == name]
        assert list(rows.mechanism_present) == [False, True]
        assert rows.sets.sum() == len(scan) and rows.admissible.sum() == scan.admissible.sum()
    shared = hypotheses[hypotheses.hypothesis == "shared_resolution_rate"].set_index("mechanism_present")
    assert shared.sets[True] == 9 * len(RESOLUTION_RATES) and shared.sets[False] == 9
    assert shared.heldout_rmse_min[True] < shared.heldout_rmse_min[False]


def test_global_sensitivity_table_is_complete(analysis):
    _, _, tables, _ = analysis
    table = tables["qsp_global_sensitivity"]
    assert table.prcc.between(-1., 1.).all() and table.p_value.between(0., 1.).all()
    for (ensemble, output), group in table.groupby(["ensemble", "output"]):
        assert len(group) == (18 if ensemble == "pathway" else 19)
        assert sorted(group.rank_within_output) == list(range(1, len(group) + 1))
    used = table.drop_duplicates(["ensemble", "output"]).set_index(["ensemble", "output"])
    assert used.n[("pathway", "suppression_combo_6h")] == POPULATION_SIZE
    assert used.n[("pathway", "w_fit")] < POPULATION_SIZE and used.n[("pathway", "day1_advantage")] < used.n[("pathway", "w_fit")]
    w = table.query("ensemble == 'pathway' and output == 'w_fit'").set_index("parameter").prcc
    assert w["tissue_partition"] < 0. < w["cox1_share"]  # more drug at the site lowers w, more COX-1 raises it


def test_a_shortened_simulation_equals_the_full_one_up_to_its_horizon(analysis, q, piroxicam):
    _, x, _, _ = analysis
    variant = replace(q, tissue_partition=1., feedback=.5, resolution_rate_per_h=.1)
    full, short = Layer(x, variant), Layer(x, variant, horizon=24.)
    n = short.n
    assert n == round(24 / x.dt) + 1 and len(short.t) == n
    for name in ["s_para", "s_combo", "s_ref", "s_test"]:
        assert np.array_equal(getattr(full, name)[:n], getattr(short, name))
    a, b = evaluate(full, "full", piroxicam), evaluate(short, "short", piroxicam)
    for key in ["w_fit", "peak_over_ec50", "combo_error_24", "piroxicam_error_24", "day1_advantage", "w_for_parity_day1"]:
        assert a[key] == pytest.approx(b[key], abs=1e-12)


def test_resampled_arm_means_change_the_targets_and_nothing_else(analysis, q):
    from qsp_layer import arm_mean_sampler
    _, x, _, _ = analysis
    draw = arm_mean_sampler(x, np.random.default_rng(5))
    first, second = draw(), draw()
    assert set(first) == set(x.arms) and all(len(v) == 4 for v in first.values())
    assert not np.allclose(first["combo325_100"], second["combo325_100"])
    draws = np.array([draw()["para650"] for _ in range(4000)])
    arm = x.arms["para650"]
    se = (arm.reported_dispersion / np.sqrt(arm.n_analyzed)).to_numpy()
    assert np.allclose(draws.mean(axis=0), arm.mean_vas, atol=.02) and np.allclose(draws.std(axis=0), se, rtol=.05)
    assert np.corrcoef(draws[:, 1], draws[:, 3])[0, 1] == pytest.approx(.5, abs=.05)
    variant = replace(q, tissue_partition=1.)
    moved = Layer(x, variant, means=first)
    assert np.array_equal(moved.s_combo, Layer(x, variant).s_combo) is False  # the stimulus follows the drawn placebo course
    ratio, w = moved.calibrate()
    assert moved.single_dose_curve("combo325_100", ratio, w)[moved.index(6)] == pytest.approx(first["combo325_100"][1], abs=1e-9)
    same = Layer(x, variant, means={key: frame.mean_vas.to_numpy(float) for key, frame in x.arms.items()})
    assert same.calibrate() == pytest.approx(Layer(x, variant).calibrate(), abs=1e-12)


def test_robustness_table_structure(analysis):
    from qsp_layer import REPLICATES
    _, _, tables, summary = analysis
    table = tables["qsp_robustness"]
    assert len(table) == 2 * (REPLICATES + 8)  # reference, further samples, pooled, resampled means, five structures
    assert {"mechanistic_metabolite_kinetics", "kang2008_summary_curves", "kinetics_fitted_to_measured_curves",
            "second_reading_of_plasma_curves", "paracetamol_two_phase"} <= set(table.analysis)
    pooled = table[table.analysis == "pooled_samples"].set_index("ensemble")
    parts = table[table.analysis.isin(["reference_sample", "further_sample"])].groupby("ensemble")
    for column in ["sets", "admissible", "all_arms_within_1", "all_arms_within_0p5"]:
        assert (pooled[column] == parts[column].sum()).all()
    assert (table.all_arms_within_0p5 <= table.all_arms_within_1).all() and (table.all_arms_within_1 <= table.combination_within_1).all()
    assert summary["qsp_layer"]["robustness"]["pathway"]["pooled_sets"] == 10000


def test_piroxicam_potency_is_read_from_the_whole_blood_table(analysis, q, piroxicam):
    _, x, _, _ = analysis
    assert piroxicam.half_h == 45. and piroxicam.peak_um == pytest.approx(2. * 1000. / 331.35)
    ic50_cox2, hill_cox2, ic50_cox1, hill_cox1 = piroxicam.potency["wba"]
    assert (ic50_cox2, ic50_cox1) == (7.9, 2.4)
    assert (31. / 7.9) ** hill_cox2 == pytest.approx(4.) and (15. / 2.4) ** hill_cox1 == pytest.approx(4.)  # drive of 4 at the IC80
    assert piroxicam.potency["whma"][0] == .17 and piroxicam.potency["whma"][2:] == piroxicam.potency["wba"][2:]
    layer = Layer(x, replace(q, tissue_partition=1., tissue_half_h=0.))
    cox2, cox1 = layer.piroxicam_potency_drive(piroxicam, "wba")
    assert cox2[0] == pytest.approx((piroxicam.peak_um / 7.9) ** hill_cox2) and cox1[0] == pytest.approx((piroxicam.peak_um / 2.4) ** hill_cox1)
    day = round(24 / x.dt)
    assert cox2[day] / cox2[0] == pytest.approx(.5 ** (24. / 45. * hill_cox2))  # plasma declines with the published half-life
    stronger, _ = layer.piroxicam_potency_drive(piroxicam, "whma")
    assert (stronger > cox2).all()


def test_plasma_source_switch(analysis):
    from run_analysis import Experiment, PLASMA_SOURCE
    _, x, tables, summary = analysis
    assert x.plasma == PLASMA_SOURCE == "hinz2003" == summary["plasma_source"]
    twelve = round(12 / x.dt)
    measured = x.species["diclofenac"][twelve] * 1000. / 296.15
    drawn = x.summary_species["diclofenac"][twelve] * 1000. / 296.15
    assert measured == pytest.approx(.025) and drawn < .001  # the summary curve has no slow tail
    assert x.species["aceclofenac"] is x.summary_species["aceclofenac"]  # the inactive parent keeps its summary curve
    assert not x.species["diclofenac"][x.t > 48].any()
    check = tables["plasma_source_checks"].set_index("species")
    assert check.curve_auc_0_24_um_h["diclofenac"] == pytest.approx(check.reported_auc_t_um_h["diclofenac"], rel=.05)
    assert check.curve_auc_0_24_um_h["hydroxydiclofenac"] == pytest.approx(check.reported_auc_t_um_h["hydroxydiclofenac"], rel=.05)
    assert check.curve_um_at_24h["diclofenac"] == pytest.approx(.014)  # the concentration stated in the text
    with pytest.raises(ValueError):
        Experiment(INPUTS, plasma="unknown")


def test_tissue_and_ex_vivo_checks(analysis):
    _, _, tables, summary = analysis
    table = tables["qsp_qualification"].set_index("check")
    tissue = pd.read_csv(INPUTS / "lee2007_tissue_pge2.csv")
    late = tissue[tissue.time_after_surgery_min >= 100]
    observed = (late.paracetamol_1000mg_pg_ml / late.placebo_pg_ml).mean()
    row = table.loc["paracetamol_1000mg_site_pge2_vs_placebo_100_to_180min"]
    assert row.published_value == pytest.approx(observed) and abs(row.model_minus_published) < .05
    implied = table.published_value["paracetamol_site_potency_implied_by_tissue_pge2"]
    ledger = pd.read_csv(INPUTS / "qsp_parameters.csv").set_index("parameter")
    assert ledger.low["apap_peripheral_scale"] < implied < ledger.high["apap_peripheral_scale"]  # inside the sampled range
    assert table.model_value["cox1_share_bound_from_rofecoxib_site_pge2"] <= table.published_value["cox1_share_bound_from_rofecoxib_site_pge2"]
    assert summary["qsp_layer"]["tissue"]["observed_site_pge2_ratio"] == pytest.approx(observed)
    # Ex vivo: the published means are unweighted means over the sampling times, and the model is within 7 points of all four.
    for isoform in ("cox2", "cox1"):
        for span in ("5h", "24h"):
            assert abs(table.model_minus_published[f"paracetamol_1000mg_mean_{isoform}_inhibition_0p25_{span}"]) < .07
    # The model follows the mean curve, so its peak and maxima are below the means of individual peaks and maxima.
    assert table.model_minus_published["paracetamol_1000mg_peak_um"] < 0. and table.model_minus_published["paracetamol_1000mg_max_cox2_inhibition"] < 0.
    assert abs(table.model_minus_published["aceclofenac_100mg_max_cox1_inhibition_measured"]) < .05
    assert table.model_value["aceclofenac_100mg_diclofenac_um_at_24h"] == pytest.approx(.014)


def test_paracetamol_time_course_and_reported_means(analysis):
    from model import fit_paracetamol_tail
    _, x, tables, summary = analysis
    measured = pd.read_csv(INPUTS / "hinz2008_paracetamol.csv")
    after = measured[measured.time_h > 0]
    published = pd.read_csv(INPUTS / "qsp_exvivo.csv").set_index("check").published_value
    # The reported mean inhibitions are unweighted means over the sampling times of the curves read from the figures.
    for isoform in ("cox2", "cox1"):
        inhibition = 1. - after[f"{isoform}_activity_pct"] / 100.
        assert inhibition[after.time_h <= 5].mean() == pytest.approx(published[f"paracetamol_1000mg_mean_{isoform}_inhibition_0p25_5h"], abs=.01)
        assert inhibition.mean() == pytest.approx(published[f"paracetamol_1000mg_mean_{isoform}_inhibition_0p25_24h"], abs=.01)
    # A time-weighted mean over 24 hours would be much lower, which is how the earlier comparison went wrong.
    cox2 = 1. - after.cox2_activity_pct / 100.
    assert trapezoid(cox2, after.time_h) / 23.75 < published["paracetamol_1000mg_mean_cox2_inhibition_0p25_24h"] - .15
    course = tables["qsp_paracetamol_time_course"]
    assert list(course.time_h) == list(measured.time_h) and course.model_plasma_um[0] == 0.
    late = course[course.time_h > 0]
    external = summary["qsp_layer"]["external_curves"]
    assert np.sqrt(np.mean(late.plasma_um_model_minus_measured**2)) == pytest.approx(external["paracetamol_plasma_rmse_um"]) and external["paracetamol_plasma_rmse_um"] < 4.
    assert late.cox2_inhibition_model_minus_measured.abs().mean() < .05 and late.cox1_inhibition_model_minus_measured.abs().mean() < .08
    # The area of the curve read from the figure is close to the printed area that scales the model.
    assert trapezoid(measured.paracetamol_um, measured.time_h) == pytest.approx(416.1, rel=.1)
    # The one-compartment half-life of 2.5 h is what a free fit to the measured curve returns.
    fast, share = fit_paracetamol_tail(after.time_h, after.paracetamol_um, x.p.ka, 4.47)
    assert (fast, share) == pytest.approx((external["paracetamol_two_phase"]["fast_half_h"], external["paracetamol_two_phase"]["slow_share"]))
    assert 1.5 < fast < 2.5 and 0. < share < .3
    reduced = tables["qsp_structure_checks"].set_index(["structure", "model"]).xs("reduced_model_limit", level="model")
    assert reduced.w_fit["paracetamol_two_phase"] == pytest.approx(reduced.w_fit["reference"], abs=.01)


def test_second_reading_of_the_figures(analysis):
    _, _, tables, summary = analysis
    checks = tables["digitization_checks"].set_index("column")
    second = pd.read_csv(INPUTS / "second_reading.csv")
    assert len(checks) == second.column.nunique() == 15 and checks.points_read_twice.sum() == len(second)
    assert checks.max_difference_in_pixels.max() < 3.5
    assert checks.max_absolute_difference["diclofenac_um"] < .0045 and checks.max_absolute_difference["paracetamol_um"] < .65
    first = pd.read_csv(INPUTS / "hinz2003_plasma.csv")
    reread = second[second.column == "hydroxydiclofenac_um"]
    gap = np.abs(reread.value.to_numpy() - first.hydroxydiclofenac_um.to_numpy())
    assert (gap > .005).sum() == 4 and first.time_h[gap > .005].max() == 2.  # the crowded early samples
    external = summary["qsp_layer"]["external_curves"]
    assert external["tissue_ratio_second_reading"] == pytest.approx(external["tissue_ratio_first_reading"], abs=.01)
    reduced = tables["qsp_structure_checks"].set_index(["structure", "model"]).xs("reduced_model_limit", level="model")
    assert reduced.w_fit["second_reading_of_plasma_curves"] == pytest.approx(reduced.w_fit["reference"], abs=.01)


def test_tissue_check_with_celecoxib_and_ibuprofen(analysis, q):
    from qsp_layer import nsaid_tissue_check
    _, x, tables, summary = analysis
    table = tables["qsp_nsaid_tissue_check"].set_index(["drug", "marker", "cox2_assay"])
    assert len(table) == 6 and (table.samples == 8).all()
    tissue = pd.read_csv(INPUTS / "khan2002_tissue.csv")
    late = tissue[tissue.time_after_surgery_min >= 100]
    row = table.loc[("celecoxib", "pge2", "wba")]
    assert row.observed_ratio_to_placebo == pytest.approx((late.celecoxib_200mg_pge2_pg_ml / late.placebo_pge2_pg_ml).mean())
    # Plasma: two doses 7 h apart, each a one-compartment curve with the printed peak. The second peak exceeds the single-dose peak.
    assert 705. / 381.37 < row.plasma_um_at_first_sample < 2 * 705. / 381.37
    # Standard whole-blood potencies and the reference partition predict prostaglandin E2 for both drugs and thromboxane B2 for ibuprofen.
    for key in [("celecoxib", "pge2", "wba"), ("ibuprofen", "pge2", "wba"), ("ibuprofen", "txb2", "not_used")]:
        assert abs(table.model_minus_observed[key]) < .08 and table.implied_partition_in_sampled_range[key]
    assert table.implied_site_partition[("celecoxib", "pge2", "wba")] == pytest.approx(.316, abs=.005)
    assert table.implied_site_partition[("ibuprofen", "pge2", "wba")] == pytest.approx(.390, abs=.005)
    # The whole-blood potency of celecoxib for cyclooxygenase-1 predicts a fall in thromboxane B2 that was not observed.
    assert table.model_minus_observed[("celecoxib", "txb2", "not_used")] < -.3 and not table.implied_partition_in_sampled_range[("celecoxib", "txb2", "not_used")]
    # More drug at the site means more inhibition, and no drug at the site means no change.
    assert (table.model_ratio_at_high_partition < table.model_ratio_to_placebo).all() and (table.model_ratio_to_placebo < table.model_ratio_at_low_partition).all()
    ledger = pd.read_csv(INPUTS / "qsp_parameters.csv")
    none = nsaid_tissue_check(x, replace(q, tissue_partition=0.), ledger, pd.read_csv(INPUTS / "tissue_check_drugs.csv"), tissue)
    assert np.allclose(none.model_ratio_to_placebo, 1.)
    assert summary["qsp_layer"]["nsaid_tissue"]["celecoxib_pge2_wba"]["model"] == pytest.approx(row.model_ratio_to_placebo)
