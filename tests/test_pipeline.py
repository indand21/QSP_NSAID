"""End-to-end checks of the executed analysis, its headline numbers and its outputs."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

TABLES = {"single_dose_contrasts", "integrated_contrasts", "temporal_check", "regimen_thresholds",
          "regimen_outcomes", "time_courses", "pareto_frontier", "deescalation_sensitivity",
          "threshold_sensitivity", "identifiability", "structural_alternatives", "structural_profiles",
          "comparator_recovery_sensitivity", "interaction_ridge", "design_time_points", "sampling_uncertainty",
          "rescue_models", "rescue_arm_checks", "prior_threshold_replication", "pk_checks",
          "oa_flare_contrasts", "external_safety_context", "arm_effect_profiles", "source_test_checks",
          "source_dispersion_checks", "source_reduction_checks", "sustained_exposure_check", "design_sample_size",
          "source_risk_of_bias", "absorption_sensitivity", "qsp_scenarios", "qsp_mechanism_scan", "qsp_resolution",
          "qsp_qualification", "qsp_sensitivity", "qsp_time_courses", "qsp_biomarkers", "qsp_hypotheses",
          "qsp_virtual_population", "qsp_population_summary", "qsp_global_sensitivity", "qsp_robustness",
          "plasma_source_checks", "metabolite_pk_fit", "qsp_structure_checks", "qsp_paracetamol_time_course",
          "digitization_checks", "metabolite_pk_measured_fit", "qsp_nsaid_tissue_check"}


def test_every_table_is_written_and_every_check_passes(analysis):
    out, _, tables, summary = analysis
    assert set(tables) == TABLES
    assert {f.stem for f in out.glob("*.csv")} == TABLES
    assert all(summary["checks"].values())
    assert json.loads((out / "run_summary.json").read_text(encoding="utf8"))["checks"] == summary["checks"]
    assert set(summary["input_sha256"]) == {
        "aceclofenac_pk.csv", "endodontic_pain.csv", "endodontic_reported_reduction.csv", "endodontic_reported_tests.csv",
        "evidence_sources.csv", "hinz2003_pk_summary.csv", "hinz2003_plasma.csv", "hinz2008_paracetamol.csv", "khan2002_tissue.csv",
        "lee2007_tissue_pge2.csv", "oa_flare.csv",
        "piroxicam_pk.csv", "piroxicam_whole_blood.csv", "qsp_exvivo.csv", "qsp_parameters.csv", "rescue_dental_6h.csv",
        "risk_of_bias.csv", "safe2_safety.csv", "second_reading.csv", "tissue_check_drugs.csv"}


def test_headline_numbers(analysis):
    _, _, tables, summary = analysis
    assert summary["peak_over_ec50_fit"] == pytest.approx(5.4485365, rel=1e-6)
    assert summary["w_fit_raw"] == pytest.approx(.48193092, rel=1e-6)
    assert summary["model_diclofenac_peak_um"] == pytest.approx(.258, abs=1e-4)  # peak of the measured mean curve
    assert summary["summary_curve_diclofenac_peak_um"] == pytest.approx(.3039, abs=1e-4)
    parity = tables["regimen_thresholds"].query(
        "regimen=='C325' and start_h==0 and end_h==24 and structure=='serial' and target_vas==0")
    assert parity.fraction_required.iloc[0] == pytest.approx(.45253222, rel=1e-6)
    alternatives = tables["structural_alternatives"].set_index("structure")
    assert alternatives.repeated_day1_advantage["transient_6h_fit"] == pytest.approx(.050695, rel=1e-4)
    delayed = alternatives.repeated_day1_advantage.drop("transient_6h_fit")
    assert delayed.min() == pytest.approx(.802477, rel=1e-5) and delayed.max() == pytest.approx(.886372, rel=1e-5)


def test_pathway_layer_headline_numbers(analysis):
    _, _, tables, summary = analysis
    layer = summary["qsp_layer"]
    assert layer["reference_w_fit"] == pytest.approx(.9499046, rel=1e-6)  # admissible, at the edge
    assert layer["reduced_limit_w_fit"] == pytest.approx(summary["w_fit_raw"], rel=1e-9)
    assert layer["reduced_limit_max_suppression_difference"] < 1e-9
    assert (layer["measured_parameters"], layer["derived_parameters"], layer["total_parameters"]) == (7, 3, 19)
    found = layer["findings"]
    assert (found["scan_total"], found["scan_calibratable"], found["scan_admissible"]) == (216, 118, 41)
    assert found["admissible_min_tissue_partition"] == .3
    assert found["combo_error_24"] == pytest.approx([1.5624, 2.7633], abs=2e-4)  # no set predicts the late mean
    assert found["day1_advantage"] == pytest.approx([-.2738, .3258], abs=2e-4)
    assert found["heldout_rmse"][0] == pytest.approx(.7922, abs=2e-4)
    assert found["shared_rate_heldout_rmse"][0] == pytest.approx(.5943, abs=2e-4)
    assert found["shared_rate_para_error_24_when_combo_within_half_point"][1] < -.5  # paracetamol is then underpredicted
    assert found["shared_rate_piroxicam_error_24_when_combo_within_half_point"][1] < -.5
    scan = tables["qsp_mechanism_scan"]
    assert not scan[scan.tissue_partition == .1].admissible.any()
    alone, shared = layer["populations"]["pathway"], layer["populations"]["pathway_with_resolution"]
    assert (alone["sets"], alone["sampled_parameters"], shared["sampled_parameters"]) == (2000, 18, 19)
    assert (alone["admissible"], alone["combination_within_1"], alone["all_arms_within_1"], alone["all_arms_within_0p5"]) == (255, 5, 3, 0)
    assert (shared["admissible"], shared["combination_within_1"], shared["all_arms_within_1"], shared["all_arms_within_0p5"]) == (266, 210, 36, 0)
    assert shared["best_fit_positive"] == 35 and shared["best_fit_day1_advantage_median"] == pytest.approx(.1366, abs=5e-4)
    assert alone["day1_advantage_median"] == pytest.approx(-.0591, abs=5e-4)
    assert alone["most_influential_for_w"] == ["sens_half_h", "sens_k", "cox1_share"]
    steady, moved = layer["robustness"]["pathway"], layer["robustness"]["pathway_with_resolution"]
    assert steady["admissible_across_samples"] == [246, 257] and moved["admissible_across_samples"] == [251, 272]
    assert steady["within_1_across_samples"] == [2, 3] and moved["within_1_across_samples"] == [36, 52]
    assert steady["within_0p5_across_samples"] == [0, 0] and moved["within_0p5_across_samples"] == [0, 0]
    assert (steady["pooled_within_1"], moved["pooled_within_1"], moved["pooled_within_1_favoring_combination"]) == (12, 204, 200)
    assert steady["pooled_within_0p5"] == 0 and moved["pooled_within_0p5"] == 0  # none of 10,000 sets in either case
    # Resampling the arm means leaves the conclusion in place.
    assert (steady["resampled_within_1"], moved["resampled_within_1"], moved["resampled_within_1_favoring_combination"]) == (2, 31, 24)
    assert steady["resampled_within_0p5"] == 0 and moved["resampled_within_0p5"] == 0
    # Structural checks: plasma curves drawn from the summary statistics of a second cohort, and kinetics fitted to them.
    drawn, kinetics = moved["structures"]["kang2008_summary_curves"], moved["structures"]["mechanistic_metabolite_kinetics"]
    assert (drawn["admissible"], drawn["within_1"], drawn["within_0p5"], drawn["within_1_favoring_combination"]) == (200, 12, 0, 8)
    assert (kinetics["admissible"], kinetics["within_1"], kinetics["within_0p5"], kinetics["within_1_favoring_combination"]) == (231, 17, 0, 14)
    assert [part["within_0p5"] for case in (steady, moved) for part in case["structures"].values()] == [0] * 10
    # Three checks built on the measured data stay close to the reference analysis (3 and 36 sets within 1 point).
    for label, expected in [("kinetics_fitted_to_measured_curves", (3, 35)), ("second_reading_of_plasma_curves", (3, 36)),
                            ("paracetamol_two_phase", (3, 35))]:
        assert (steady["structures"][label]["within_1"], moved["structures"][label]["within_1"]) == expected
    structure = tables["qsp_structure_checks"].set_index(["structure", "model"]).w_fit
    assert structure[("reference", "pathway_reference_values")] == pytest.approx(.9499, abs=2e-4)
    assert structure[("kang2008_summary_curves", "pathway_reference_values")] == pytest.approx(1.1393, abs=5e-4)  # inadmissible
    assert structure[("mechanistic_metabolite_kinetics", "pathway_reference_values")] == pytest.approx(.9607, abs=5e-4)
    # Independent human measurements: tissue prostaglandin E2 after paracetamol, and piroxicam from whole-blood potency.
    tissue = layer["tissue"]
    assert tissue["observed_site_pge2_ratio"] == pytest.approx(.352, abs=.002) and tissue["model_site_pge2_ratio"] == pytest.approx(.394, abs=.002)
    assert tissue["implied_paracetamol_site_potency"] == pytest.approx(1.217, abs=.005)
    potency = layer["piroxicam"]["by_potency"]
    assert potency["wba"]["median_error_6h"] == pytest.approx(2.548, abs=.005) and potency["whma"]["median_error_6h"] == pytest.approx(.805, abs=.005)
    assert (potency["wba"]["within_1_at_all_visits"]["pathway"], potency["whma"]["within_1_at_all_visits"]["pathway"]) == (3, 128)
    checks = tables["qsp_qualification"].set_index("check").model_value
    assert checks["paracetamol_1000mg_max_cox2_inhibition"] == pytest.approx(.7713, abs=2e-4)
    assert checks["aceclofenac_100mg_max_cox1_inhibition_measured"] == pytest.approx(.3289, abs=2e-4)


def test_calibration_visits_are_reproduced_and_limits_are_flagged(analysis):
    _, _, tables, _ = analysis
    check = tables["temporal_check"]
    assert np.allclose(check[check.use != "temporal_holdout"].error_model_minus_observed, 0., atol=1e-9)
    alternatives = tables["structural_alternatives"]
    # A fit that stops at the rate limit misses its fitted visits and is flagged. With the measured curves none does.
    assert not alternatives.rate_at_upper_bound.any()
    assert np.allclose(alternatives.max_abs_error_at_fitted_visits, 0., atol=1e-6)


def test_comparator_recovery_keeps_the_sign_and_shrinks_the_advantage(analysis):
    _, _, tables, _ = analysis
    table = tables["comparator_recovery_sensitivity"]
    assert len(table) == 8
    assert (table.repeated_day1_advantage > 0.).all()
    assert (table.repeated_day1_advantage < table.combination_only_recovery_advantage).all()
    assert (table.paracetamol_recovery_rate_per_h > 0.).all()
    early = table[table.comparator_fit_visits == "6h_12h"]
    assert np.allclose(early.para650_predicted_6, 3.9, atol=1e-6)
    assert np.allclose(early.para650_predicted_12, 3.3, atol=1e-6)
    through24 = table[table.comparator_fit_visits == "6h_12h_24h"]
    assert (through24.para650_error_24.abs().to_numpy() < early.para650_error_24.abs().to_numpy()).all()
    assert table.repeated_day1_advantage.min() == pytest.approx(.604637, rel=1e-4)
    assert table.repeated_day1_advantage.max() == pytest.approx(.777632, rel=1e-4)


def test_sustained_exposure_does_not_explain_the_late_piroxicam_response(analysis):
    _, _, tables, _ = analysis
    table = tables["sustained_exposure_check"]
    saturated = table[table.response_assumption == "saturated_response"].iloc[0]
    assert saturated.predicted_24 == pytest.approx(3.9 * 7.9 / 8.1 * (1. - saturated.reduction_at_6h))
    assert saturated.error_24 == pytest.approx(.7652, abs=1e-4)
    assert (table.error_12.abs() < .2).all()
    assert (table.error_24 > .7).all()
    declining = table[table.response_assumption == "proportional_to_concentration"].sort_values("half_life_h")
    assert declining.error_24.is_monotonic_decreasing  # slower elimination retains more of the response
    assert (declining.error_24 > saturated.error_24).all()


def test_absorption_rates_barely_move_the_parity_threshold(analysis):
    _, _, tables, summary = analysis
    table = tables["absorption_sensitivity"]
    assert len(table) == 9
    reference = table[(table.ka_per_h == 2.4) & (table.ke0_per_h == 1.3)].iloc[0]
    assert reference.peak_over_ec50 == pytest.approx(summary["peak_over_ec50_fit"])
    assert reference.w_for_parity_day1 == pytest.approx(.45253222, rel=1e-6)
    assert np.allclose(table.w_implied, summary["w_fit_raw"])  # the hour-6 fit does not depend on the profile shape
    assert table.w_for_parity_day1.between(.42, .46).all()
    assert table.day1_advantage_at_fitted_w.between(0., .1).all() and (table.combo_error_24 > 2.4).all()


def test_design_time_points_use_nominal_hours(analysis):
    _, _, tables, _ = analysis
    design = tables["design_time_points"]
    assert list(design.time_h) == [0, 2, 4, 6, 8, 12, 18, 24]
    assert design.transient_6h_fit.iloc[0] == pytest.approx(8.1)
    assert design.separation_transient_minus_6h_delay.iloc[3] == pytest.approx(0., abs=1e-9)


def test_frontier_excludes_the_above_label_schedule(analysis):
    _, experiment, tables, _ = analysis
    frontier = tables["pareto_frontier"]
    assert "C350q8" not in set(frontier.regimen)
    assert frontier[frontier.regimen == "P650"].on_frontier.all()  # nothing uses less aceclofenac than none
    assert len(frontier) == (len(experiment.regs) - 1) * frontier.w.nunique()


def test_report_and_archive_are_produced(analysis):
    from report import build_report
    from run_analysis import ARCHIVE_NAME, archive
    out, experiment, tables, summary = analysis
    build_report(out, experiment, tables, summary)
    assert (out / "QSP_NSAID_Report.pdf").read_bytes().startswith(b"%PDF")
    figures = {"single_dose_pain.png", "response_structure.png", "phenotype_thresholds.png", "external_rescue.png",
               "arm_effect_profiles.png", "qsp_pathway.png", "qsp_population.png", "qsp_diagram.png", "qsp_qualification.png"}
    assert figures <= {f.name for f in out.glob("*.png")}
    target = archive(out)
    assert target.name == ARCHIVE_NAME
    with zipfile.ZipFile(target) as bundle:
        names = set(bundle.namelist())
        assert bundle.testzip() is None
    expected = {"README.md", "model.py", "qsp_layer.py", "metabolite_pk.py", "run_analysis.py", "inputs/endodontic_pain.csv",
                "inputs/qsp_exvivo.csv", "inputs/hinz2003_plasma.csv", "inputs/lee2007_tissue_pge2.csv", "tests/test_metabolite_pk.py",
                "inputs/qsp_parameters.csv", "tests/test_model.py", "tests/test_qsp_layer.py", "results/qsp_scenarios.csv",
                "results/run_summary.json", "results/QSP_NSAID_Report.pdf"}
    if (ROOT / "manuscript").is_dir():  # the manuscript sources are absent from the public code repository
        expected |= {"manuscript/manuscript.md", "manuscript/supplement.md", "manuscript/check_consistency.py",
                     "manuscript/refs/references.bib"}
    assert expected <= names
    assert not any(name.endswith(".zip") for name in names)
    archive(out)  # a rerun replaces the archive without nesting the earlier copy
    with zipfile.ZipFile(target) as bundle:
        assert set(bundle.namelist()) == names


def test_word_manuscript_is_built_from_the_markdown(analysis):
    docx = pytest.importorskip("docx")
    import sys
    import tempfile
    root = ROOT
    if not (root / "manuscript").is_dir():
        pytest.skip("the manuscript sources are absent from this copy")
    sys.path.insert(0, str(root / "manuscript"))
    from build_docx import build
    with tempfile.TemporaryDirectory(prefix="qsp_nsaid_docx_") as folder:
        target = build(target=Path(folder) / "manuscript.docx")
        document = docx.Document(str(target))
        headings = [p.text for p in document.paragraphs if p.style.name.startswith("Heading")]
        assert headings[0] == "Abstract" and headings[-2:] == ["References", "Figure legends"]
        assert len(document.tables) == 6 and len(document.inline_shapes) == 5
        text = " ".join(p.text for p in document.paragraphs)
        assert "File: results/" not in text and "**" not in text
        assert sum(p.text.startswith(f"{n}. ") for n in range(1, 41) for p in document.paragraphs) >= 40
        assert "lnNumType" in document.sections[0]._sectPr.xml
        extra = docx.Document(str(build(root / "manuscript" / "supplement.md", Path(folder) / "supplement.docx")))
        headings = [p.text for p in extra.paragraphs if p.style.name.startswith("Heading")]
        assert headings[0] == "Supplementary methods" and headings[-1] == "Figure legends" and "References" not in headings
        assert len(extra.tables) == 4 and len(extra.inline_shapes) == 4
        assert "File: results/" not in " ".join(p.text for p in extra.paragraphs)
