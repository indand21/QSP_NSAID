"""Mechanistic prostanoid-pathway layer. Time is in hours and concentrations are in micromol/L.

model.py maps plasma diclofenac to one lumped suppression state. This layer replaces that state
with the pathway it stands for: drug at the inflamed site, cyclooxygenase-1 and cyclooxygenase-2
activity, induced cyclooxygenase-2 enzyme, tissue prostaglandin E2 and nociceptor sensitization.
Paracetamol enters the same pathway through its measured whole-blood potencies and keeps its
calibrated central effect. Potencies come from human whole-blood assays. Every unmeasured quantity
is a named parameter in inputs/qsp_parameters.csv with its status and source.

Pathway equations, with I(t) the injury stimulus and all states equal to 1 before treatment:

    site drug        dC/dt = k_site (Kp C_plasma - C)                           diclofenac D and 4'-hydroxydiclofenac M
    NSAID drive      n_j   = (D / IC50_D,j)^h_D,j + (M / IC50_M,j)^h_M,j
    activity         a_j   = 1 / ((1 + n_j) (1 + g A / IC50_A,j))               j = COX-1, COX-2
    COX-2 enzyme     dE/dt = k_E (I (1 - b + b P) - E)
    PGE2             P     = f a_1 + (1 - f) E a_2                               quasi-steady
    sensitization    dZ/dt = k_Z ((1 + K) P / (K + P) - Z)
    suppression      s     = 1 - Z / Z_untreated
    pain             VAS   = H R (1 - E_central) (1 - w s),    R = exp(-r * integral of s dt)

With r = 0 the pain link has the form of the reduced model, so its thresholds and fits remain
comparable. A positive r lets suppression of the pathway speed the resolution of pain. It is the
pathway-driven counterpart of the post hoc recovery factor in structural_checks.py, with one rate
shared by every drug, and it has no direct biological support in pulpal tissue.
"""
import copy
from dataclasses import asdict, dataclass, fields, replace
import itertools
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from scipy.stats import rankdata, t as student_t
import metabolite_pk
from model import (DICLOFENAC_G_MOL, HYDROXYDICLOFENAC_G_MOL, apap_effect, apap_plasma_unit_area, average, background,
                   calibration_ce_ratio, fit_paracetamol_tail,
                   measured_profiles, oral_sum, residual, turnover)

PARACETAMOL_G_MOL = 151.16
VISITS = (6, 12, 24)
DESIGN_HOURS = (0, 2, 4, 6, 8, 12, 18, 24)
SINGLE_PARA = ((0, 650),)
SINGLE_COMBO = (((0, 325),), ((0, 100),))
# Mechanisms that can make the response outlast plasma exposure, crossed with two unknown site potencies.
SCAN = dict(tissue_half_h=(.5, 2., 6., 12.), feedback=(0., .5, .9), sens_half_h=(1., 6., 24.),
            apap_peripheral_scale=(0., 1.), tissue_partition=(.1, .3, 1.))
RESOLUTION_RATES = (.02, .05, .1, .2, .3, .5)
# Ensembles of plausible parameter sets: which ledger statuses are sampled, and the stream that draws them.
ENSEMBLES = {"pathway": (("measured", "derived", "assumed"), 1),
             "pathway_with_resolution": (("measured", "derived", "assumed", "exploratory"), 2)}
POPULATION_SIZE = 2000
TOLERANCES = (.5, 1.)  # VAS points allowed at each held-out visit
REPLICATES = 4  # further samples of the same size, drawn with other random streams
VISIT_CORRELATION = .5  # assumed correlation between visit means of one arm when the arm means are resampled


@dataclass(frozen=True)
class QSPParameters:
    diclofenac_ic50_cox2_um: float
    diclofenac_ic50_cox1_um: float
    diclofenac_hill_cox2: float
    diclofenac_hill_cox1: float
    hydroxydiclofenac_ic50_cox2_um: float
    hydroxydiclofenac_ic50_cox1_um: float
    hydroxydiclofenac_hill_cox2: float
    apap_ic50_cox2_um: float
    apap_ic50_cox1_um: float
    apap_auc_um_h_per_1000mg: float
    tissue_partition: float
    tissue_half_h: float
    apap_peripheral_scale: float
    cox1_share: float
    cox2_half_h: float
    feedback: float
    sens_half_h: float
    sens_k: float
    resolution_rate_per_h: float


@dataclass(frozen=True)
class Piroxicam:
    """Plasma exposure and whole-blood potency of piroxicam 20 mg, for a prediction that uses no pain data."""
    half_h: float
    peak_um: float
    potency: dict  # assay -> (IC50 for COX-2, its Hill slope, IC50 for COX-1, its Hill slope)


def load_piroxicam(inputs):
    half = float(pd.read_csv(inputs / "piroxicam_pk.csv").half_life_h.median())
    value = pd.read_csv(inputs / "piroxicam_whole_blood.csv").set_index("quantity").value
    slope = lambda ic50, ic80: float(np.log(4.) / np.log(ic80 / ic50))  # the IC80 is where the drive equals 4
    cox1 = (float(value["ic50_cox1_um"]), slope(value["ic50_cox1_um"], value["ic80_cox1_um"]))
    potency = {assay: (float(value[f"ic50_cox2_{assay}_um"]), slope(value[f"ic50_cox2_{assay}_um"], value[f"ic80_cox2_{assay}_um"]), *cox1)
               for assay in ("wba", "whma")}
    return Piroxicam(half, float(value["peak_ug_ml_after_20mg"] * 1000. / value["molar_mass_g_mol"]), potency)


@dataclass(frozen=True)
class Pathway:
    cox1_activity: np.ndarray
    cox2_activity: np.ndarray
    cox2_enzyme: np.ndarray
    pge2: np.ndarray
    sensitization: np.ndarray


def load_parameters(path):
    """Read the parameter ledger. Its rows must match the fields of QSPParameters exactly."""
    table = pd.read_csv(path)
    names = [f.name for f in fields(QSPParameters)]
    if list(table.parameter) != names:
        raise ValueError(f"{path} must list exactly {names}")
    return QSPParameters(**{row.parameter: float(row.value) for row in table.itertuples()})


def lag(signal, dt, half):
    """First-order equilibration from zero. A half-time of zero means no delay."""
    return np.array(signal, dtype=float) if half <= 0. else turnover(signal, dt, half)


def saturation(pge2, k):
    """Sensitization at steady state, scaled to 1 at the untreated baseline level of 1."""
    return pge2 if np.isinf(k) else (1. + k) * pge2 / (k + pge2)


def paracetamol_um_per_mg(time, q, p):
    """Plasma paracetamol after a 1 mg oral dose: the shape of the central paracetamol model scaled to the measured area."""
    return q.apap_auc_um_h_per_1000mg / 1000. * apap_plasma_unit_area(time, p.ka, p.apap_half, p.apap_slow_half, p.apap_slow_share)


def cox2_enzyme(dt, stimulus, a1, a2, q):
    """Induced enzyme relative to its pre-treatment level.

    dE/dt = k (gain - loss E) is linear in E because prostaglandin E2 is linear in E. Each step uses
    the exact solution for the midpoint coefficients, which keeps E at 1 when nothing changes.
    """
    if not 0. <= q.feedback < 1.:
        raise ValueError("feedback must be at least 0 and below 1")
    gain = stimulus * (1. - q.feedback + q.feedback * q.cox1_share * a1)
    loss = 1. - stimulus * q.feedback * (1. - q.cox1_share) * a2
    if q.cox2_half_h <= 0.:
        return gain / loss
    mid_loss = .5 * (loss[1:] + loss[:-1])
    exponent = np.log(2) / q.cox2_half_h * dt * mid_loss
    added = .5 * (gain[1:] + gain[:-1]) / mid_loss * -np.expm1(-exponent)
    kept = np.concatenate([[0.], np.cumsum(-exponent)])  # log of the fraction of E(0) that remains
    return np.exp(kept) * (1. + np.concatenate([[0.], np.cumsum(added * np.exp(-kept[1:]))]))


def simulate(dt, stimulus, drive_cox2, drive_cox1, apap_um, q):
    """drive_cox2 and drive_cox1 are the NSAID drives at the site, (concentration / IC50) ** Hill slope."""
    site_apap = q.apap_peripheral_scale * apap_um
    a2 = 1. / ((1. + drive_cox2) * (1. + site_apap / q.apap_ic50_cox2_um))
    a1 = 1. / ((1. + drive_cox1) * (1. + site_apap / q.apap_ic50_cox1_um))
    enzyme = cox2_enzyme(dt, stimulus, a1, a2, q)
    pge2 = q.cox1_share * a1 + (1. - q.cox1_share) * enzyme * a2
    sensitization = 1. - lag(1. - saturation(pge2, q.sens_k), dt, q.sens_half_h)
    return Pathway(a1, a2, enzyme, pge2, sensitization)


def reduced_limit(q, p):
    """Settings under which the pathway collapses to the suppression state of model.py."""
    hydroxy = p.diclofenac_ic50_um / p.hydroxy_potency if p.hydroxy_potency > 0. else np.inf
    return replace(q, tissue_partition=p.tissue_scale, tissue_half_h=0., diclofenac_ic50_cox2_um=p.diclofenac_ic50_um,
                   diclofenac_hill_cox2=1., diclofenac_hill_cox1=1., hydroxydiclofenac_ic50_cox2_um=hydroxy,
                   hydroxydiclofenac_hill_cox2=1., apap_peripheral_scale=0., cox1_share=0.,
                   feedback=0., sens_k=np.inf, sens_half_h=p.turnover_half, resolution_rate_per_h=0.)


class Layer:
    """The pathway attached to one executed Experiment from run_analysis.py."""

    def __init__(self, x, q, stimulus="placebo_course", means=None, horizon=None):
        """means replaces the published arm means, for example by one draw from their sampling distribution.

        horizon shortens the simulation, in hours. Every process is causal, so results up to the
        horizon equal those of the full simulation.
        """
        if stimulus not in ("placebo_course", "constant"):
            raise ValueError(stimulus)
        self.x, self.q = x, q
        self.n = len(x.t) if horizon is None else round(horizon / x.dt) + 1
        self.t = x.t[:self.n]
        self.means = {key: arm.mean_vas.to_numpy(float) for key, arm in x.arms.items()} if means is None else means
        self.pbo = self.means["placebo"]
        self.h = (x.h if means is None else background(x.t, x.obs_time, self.pbo))[:self.n]
        self.backgrounds = {key: self.h * mean[0] / self.pbo[0] for key, mean in self.means.items()}
        self.ce6 = x.ce(x.p)[round(6 / x.dt)]
        self.stimulus = self.h / self.h[0] if stimulus == "placebo_course" else np.ones_like(self.t)
        self.apap_single = paracetamol_um_per_mg(self.t, q, x.p)
        self.untreated = self.pathway()
        self.ref, self.test = x.regs[0], x.regs[1]
        self.s_para = self.suppression(SINGLE_PARA)
        self.s_combo = self.suppression(*SINGLE_COMBO)
        self.s_ref = self.suppression(self.ref.para, self.ref.ace)
        self.s_test = self.suppression(self.test.para, self.test.ace)
        self.r_para, self.r_combo = self.recovery(self.s_para), self.recovery(self.s_combo)

    def plasma_um(self, ace):
        """Plasma diclofenac and 4'-hydroxydiclofenac in micromol/L."""
        x = self.x
        return (x.compound("diclofenac", ace)[:self.n] * (1000. / DICLOFENAC_G_MOL),
                x.compound("hydroxydiclofenac", ace)[:self.n] * (1000. / HYDROXYDICLOFENAC_G_MOL))

    def site_um(self, ace):
        return tuple(self.q.tissue_partition * lag(c, self.x.dt, self.q.tissue_half_h) for c in self.plasma_um(ace))

    def nsaid_drives(self, diclofenac, hydroxydiclofenac):
        """Drive on cyclooxygenase-2 and on cyclooxygenase-1 from the two active species.

        Each species follows its own Hill curve when alone, and with slopes of 1 the sum is competition
        for one site. The Hill slope of the metabolite on cyclooxygenase-1 is not reported and is taken as 1.
        """
        q = self.q
        cox2 = ((diclofenac / q.diclofenac_ic50_cox2_um) ** q.diclofenac_hill_cox2
                + (hydroxydiclofenac / q.hydroxydiclofenac_ic50_cox2_um) ** q.hydroxydiclofenac_hill_cox2)
        cox1 = ((diclofenac / q.diclofenac_ic50_cox1_um) ** q.diclofenac_hill_cox1
                + hydroxydiclofenac / q.hydroxydiclofenac_ic50_cox1_um)
        return cox2, cox1

    def paracetamol_um(self, para):
        return oral_sum(self.apap_single, para, self.x.dt, 1.)

    def pathway(self, para=(), ace=(), drive=None):
        """drive adds an NSAID input for another drug: one array for both isoforms, or a pair (COX-2, COX-1)."""
        cox2, cox1 = self.nsaid_drives(*self.site_um(ace))
        if drive is not None:
            extra2, extra1 = drive if isinstance(drive, tuple) else (drive, drive)
            cox2, cox1 = cox2 + extra2, cox1 + extra1
        return simulate(self.x.dt, self.stimulus, cox2, cox1, self.paracetamol_um(para), self.q)

    def suppression(self, para=(), ace=(), drive=None):
        """Fraction of prostanoid-dependent sensitization removed relative to the untreated course."""
        return 1. - self.pathway(para, ace, drive).sensitization / self.untreated.sensitization

    def recovery(self, s):
        """Fraction of the pain-generating process that remains when suppression speeds its resolution."""
        rate = self.q.resolution_rate_per_h
        return np.ones_like(s) if rate == 0. else np.exp(-rate * cumulative_trapezoid(s, dx=self.x.dt, initial=0.))

    def blood_inhibition(self, para=(), ace=()):
        """What an ex vivo whole-blood assay would read: plasma concentrations at assay potency."""
        cox2, cox1 = self.nsaid_drives(*self.plasma_um(ace))
        apap, q = self.paracetamol_um(para), self.q
        return (1. - 1. / ((1. + cox1) * (1. + apap / q.apap_ic50_cox1_um)),
                1. - 1. / ((1. + cox2) * (1. + apap / q.apap_ic50_cox2_um)))

    def index(self, hour):
        return round(hour / self.x.dt)

    def arm_background(self, key):
        return self.backgrounds[key]

    def ratio_for(self, w):
        """Central paracetamol potency that reproduces the 6-hour paracetamol mean for a given w."""
        x, i = self.x, self.index(6)
        remaining = self.r_para[i] * (1. - w * self.s_para[i])
        if remaining <= 0.:
            return np.nan
        target = 1. - self.means["para650"][1] / (self.backgrounds["para650"][i] * remaining)
        return calibration_ce_ratio(target, self.ce6, x.p.emax, x.p.hill)

    def combo_gap(self, w):
        x, i = self.x, self.index(6)
        ratio = self.ratio_for(w)
        if not np.isfinite(ratio):
            return np.nan
        central = apap_effect(SINGLE_COMBO[0][0][1] / 650. * self.ce6 * ratio, x.p.emax, x.p.hill)  # one dose, at 6 h
        return (self.backgrounds["combo325_100"][i] * self.r_combo[i] * (1. - central) * (1. - w * self.s_combo[i])
                - self.means["combo325_100"][1])

    def feasible_fraction(self, cap):
        """Largest w up to cap for which the paracetamol arm can still be calibrated.

        Peripheral suppression by paracetamol alone must leave part of its 6-hour effect to the central term.
        """
        i = self.index(6)
        explained = 1. - self.means["para650"][1] / (self.backgrounds["para650"][i] * self.r_para[i])
        if explained <= 0.:
            return np.nan
        return cap if self.s_para[i] <= 0. else min(cap, explained / self.s_para[i] * (1. - 1e-9))

    def calibrate(self):
        """Solve the two 6-hour means for the central potency and the prostanoid-dependent fraction."""
        upper = self.feasible_fraction(5.)
        if not np.isfinite(upper) or not self.combo_gap(0.) > 0. or not self.combo_gap(upper) < 0.:
            return np.nan, np.nan
        w = brentq(self.combo_gap, 0., upper, xtol=1e-13, rtol=1e-13)
        return self.ratio_for(w), w

    def single_dose_curve(self, key, ratio, w, drive=None):
        x = self.x
        if key == "para650":
            central, s = x.effect(SINGLE_PARA, x.p, ratio)[:self.n], self.s_para
        elif key == "combo325_100":
            central, s = x.effect(SINGLE_COMBO[0], x.p, ratio)[:self.n], self.s_combo
        else:
            central, s = 0., self.suppression(drive=drive)
        return residual(self.arm_background(key), central, s, w) * self.recovery(s)

    def piroxicam_drive(self, level, half):
        return level * np.exp(-np.log(2) * self.t / half)

    def calibrate_piroxicam(self, w, half):
        """Site inhibitory drive at time zero that reproduces the 6-hour piroxicam mean. No potency is assumed."""
        i, observed = self.index(6), self.means["piroxicam20"][1]
        gap = lambda level: self.single_dose_curve("piroxicam20", 0., w, self.piroxicam_drive(level, half))[i] - observed
        if not gap(1e-4) > 0. or not gap(1e5) < 0.:
            return np.nan
        return brentq(gap, 1e-4, 1e5, xtol=1e-10, rtol=1e-10)

    def piroxicam_potency_drive(self, piroxicam, assay):
        """Drive from piroxicam predicted from its plasma exposure and whole-blood potency.

        Plasma starts at the published peak and declines with the published half-life. Absorption is
        ignored because the first observation is at 6 h and piroxicam is absorbed rapidly.
        """
        ic50_cox2, hill_cox2, ic50_cox1, hill_cox1 = piroxicam.potency[assay]
        plasma = piroxicam.peak_um * np.exp(-np.log(2) * self.t / piroxicam.half_h)
        site = self.q.tissue_partition * lag(plasma, self.x.dt, self.q.tissue_half_h)
        return (site / ic50_cox2) ** hill_cox2, (site / ic50_cox1) ** hill_cox1

    def regimen_curves(self, ratio, w):
        x = self.x
        bench = residual(self.h, x.effect(self.ref.para, x.p, ratio)[:self.n], self.s_ref, w) * self.recovery(self.s_ref)
        return bench, residual(self.h, x.effect(self.test.para, x.p, ratio)[:self.n], self.s_test, w) * self.recovery(self.s_test)

    def day1_advantage(self, ratio, w):
        day = self.t <= 24
        bench, test = self.regimen_curves(ratio, w)
        return average((bench - test)[day], self.t[day])

    def parity_fraction(self):
        """w at which the test regimen matches the comparator over day 1, recalibrating paracetamol for each w."""
        gap = lambda w: self.day1_advantage(self.ratio_for(w), w)
        upper = self.feasible_fraction(1.)
        if not np.isfinite(upper):
            return np.nan
        if gap(0.) >= 0.:
            return 0.
        if not gap(upper) > 0.:
            return np.nan
        return brentq(gap, 0., upper, xtol=1e-12)


def evaluate(layer, label, piroxicam, parity=True):
    """Calibrate one parameter set at 6 h and score it on the visits it did not see.

    Piroxicam enters twice. For the held-out score its drive is calibrated to its own 6-hour mean, so
    no potency is needed. Separately its three visits are predicted from whole-blood potency alone,
    once for each published assay of cyclooxygenase-2.
    """
    q, x = layer.q, layer.x
    ratio, w = layer.calibrate()
    admissible = bool(np.isfinite(w) and 0. <= w <= 1.)
    row = dict(scenario=label, tissue_partition=q.tissue_partition, tissue_half_h=q.tissue_half_h,
               apap_peripheral_scale=q.apap_peripheral_scale, cox1_share=q.cox1_share, cox2_half_h=q.cox2_half_h,
               feedback=q.feedback, sens_half_h=q.sens_half_h, sens_k=q.sens_k,
               resolution_rate_per_h=q.resolution_rate_per_h, peak_over_ec50=ratio, w_fit=w, admissible=admissible)
    blank = dict.fromkeys([f"{arm}_error_{h}" for arm in ["para", "combo", "piroxicam"] for h in VISITS]
                          + ["piroxicam_site_drive", "heldout_rmse", "heldout_points", "day1_advantage",
                             "w_for_parity_day1"]
                          + [f"piroxicam_{assay}_error_{h}" for assay in piroxicam.potency for h in VISITS], np.nan)
    if not admissible:
        return {**row, **blank}
    level = layer.calibrate_piroxicam(w, piroxicam.half_h)
    curves = {"para": ("para650", layer.single_dose_curve("para650", ratio, w)),
              "combo": ("combo325_100", layer.single_dose_curve("combo325_100", ratio, w))}
    if np.isfinite(level):
        curves["piroxicam"] = ("piroxicam20", layer.single_dose_curve(
            "piroxicam20", 0., w, layer.piroxicam_drive(level, piroxicam.half_h)))
    errors = dict(blank)
    for assay in piroxicam.potency:
        predicted = layer.single_dose_curve("piroxicam20", 0., w, layer.piroxicam_potency_drive(piroxicam, assay))
        for hour, value in zip(VISITS, layer.means["piroxicam20"][1:]):
            errors[f"piroxicam_{assay}_error_{hour}"] = predicted[layer.index(hour)] - value
    for name, (key, curve) in curves.items():
        observed = layer.means[key][1:]
        for hour, value in zip(VISITS, observed):
            errors[f"{name}_error_{hour}"] = curve[layer.index(hour)] - value
    held = np.array([errors[f"{name}_error_{h}"] for name in curves for h in VISITS[1:]])
    errors.update(piroxicam_site_drive=level, heldout_rmse=float(np.sqrt(np.mean(held**2))), heldout_points=len(held),
                  day1_advantage=layer.day1_advantage(ratio, w),
                  w_for_parity_day1=layer.parity_fraction() if parity else np.nan)
    return {**row, **errors}


def named_scenarios(q, p):
    return [("reference", q, "placebo_course"),
            ("central_paracetamol_only", replace(q, apap_peripheral_scale=0.), "placebo_course"),
            ("tissue_retention_6h", replace(q, tissue_half_h=6.), "placebo_course"),
            ("tissue_retention_12h", replace(q, tissue_half_h=12.), "placebo_course"),
            ("cox2_feedback_0p5", replace(q, feedback=.5), "placebo_course"),
            ("cox2_feedback_0p9", replace(q, feedback=.9), "placebo_course"),
            ("slow_desensitization_12h", replace(q, sens_half_h=12.), "placebo_course"),
            ("saturated_sensitization", replace(q, sens_k=.1), "placebo_course"),
            ("constant_stimulus", q, "constant"),
            ("reduced_model_limit", reduced_limit(q, p), "constant")]


def scenario_table(x, q, piroxicam):
    return pd.DataFrame([evaluate(Layer(x, variant, stimulus), label, piroxicam)
                         for label, variant, stimulus in named_scenarios(q, x.p)])


def resolution_table(x, q, piroxicam):
    """Give every named pathway variant a shared resolution rate and score it on the held-out visits."""
    rows = []
    for label, variant, stimulus in named_scenarios(q, x.p):
        for rate in RESOLUTION_RATES:
            rows.append(evaluate(Layer(x, replace(variant, resolution_rate_per_h=rate), stimulus), label, piroxicam))
    return pd.DataFrame(rows)


def mechanism_scan(x, q, piroxicam):
    rows = []
    for number, values in enumerate(itertools.product(*SCAN.values()), start=1):
        variant = replace(q, **dict(zip(SCAN, values)))
        rows.append(evaluate(Layer(x, variant), f"scan_{number:03d}", piroxicam))
    return pd.DataFrame(rows)


def hypothesis_table(scan, scenarios, resolution):
    """Admissible sets and their held-out performance with each candidate mechanism present or absent."""
    groups = [("site_retention", "site half-time of 6 h or longer", scan, scan.tissue_half_h >= 6.),
              ("cox2_feedback", "half or more of induction depends on prostaglandin E2", scan, scan.feedback >= .5),
              ("slow_sensitization", "sensitization half-time of 6 h or longer", scan, scan.sens_half_h >= 6.),
              ("peripheral_paracetamol", "paracetamol at whole-blood potency at the site", scan, scan.apap_peripheral_scale >= 1.)]
    named = pd.concat([scenarios, resolution]).query("scenario != 'reduced_model_limit'")
    groups.append(("shared_resolution_rate", "one resolution rate above zero for all three drugs", named,
                   named.resolution_rate_per_h > 0.))
    rows = []
    for name, definition, table, present in groups:
        for flag in (False, True):
            part = table[present == flag]
            fit = part[part.admissible]
            def edge(column, pick):
                return float(pick(fit[column])) if fit[column].notna().any() else np.nan
            rows.append(dict(hypothesis=name, definition=definition, mechanism_present=flag, sets=len(part),
                             admissible=len(fit), combo_error_24_min=edge("combo_error_24", np.nanmin),
                             combo_error_24_max=edge("combo_error_24", np.nanmax),
                             heldout_rmse_min=edge("heldout_rmse", np.nanmin),
                             day1_advantage_min=edge("day1_advantage", np.nanmin),
                             day1_advantage_max=edge("day1_advantage", np.nanmax)))
    return pd.DataFrame(rows)


def latin_hypercube(n, d, rng):
    """n points in the unit cube with exactly one point in each of n equal strata of every dimension."""
    return (np.argsort(rng.random((n, d)), axis=0) + rng.random((n, d))) / n


def sample_parameters(q, ledger, n, rng, statuses):
    """Draw parameter sets over the ledger ranges. Returns the sets and the names of the sampled parameters."""
    rows = ledger[ledger.sampling.isin(["uniform", "log_uniform"]) & ledger.status.isin(statuses)]
    unit = latin_hypercube(n, len(rows), rng)
    values = {}
    for column, row in zip(unit.T, rows.itertuples()):
        values[row.parameter] = (row.low + column * (row.high - row.low) if row.sampling == "uniform"
                                 else row.low * (row.high / row.low) ** column)
    return [replace(q, **{name: float(v[i]) for name, v in values.items()}) for i in range(n)], list(values)


def arm_mean_sampler(x, rng, rho=VISIT_CORRELATION):
    """Returns a function that draws every arm's visit means from their sampling distribution.

    Standard errors are the printed dispersions over the square root of the analyzed count, with one
    assumed correlation between the visit means of an arm. Arms are independent.
    """
    spec = {}
    for key, arm in x.arms.items():
        se = (arm.reported_dispersion / np.sqrt(arm.n_analyzed)).to_numpy(float)
        spec[key] = (arm.mean_vas.to_numpy(float), np.outer(se, se) * (rho + (1. - rho) * np.eye(len(se))))
    return lambda: {key: np.clip(rng.multivariate_normal(mean, cov), .01, 10.) for key, (mean, cov) in spec.items()}


def virtual_population(x, q, ledger, piroxicam, seed, n=POPULATION_SIZE, replicate=0, resample_arm_means=False):
    """Plausible parameter sets: every sampled set, its 6-hour calibration and its held-out performance.

    These are alternative parameterizations of the model for the published arm means. They are not
    patients, and their frequencies do not estimate how many patients would benefit. A replicate
    above zero draws other sets. With resample_arm_means each set is calibrated and scored against
    its own draw of the arm means, while the parameter sets stay those of the same replicate.
    """
    i6, i24 = round(6 / x.dt), round(24 / x.dt)
    rows, sampled = [], {}
    for ensemble, (statuses, stream) in ENSEMBLES.items():
        entropy = [seed, stream] if replicate == 0 else [seed, stream, replicate]
        variants, names = sample_parameters(q, ledger, n, np.random.default_rng(entropy), statuses)
        draw = arm_mean_sampler(x, np.random.default_rng([seed, stream, replicate, 99])) if resample_arm_means else None
        sampled[ensemble] = names
        for number, variant in enumerate(variants, start=1):
            layer = Layer(x, variant, means=draw() if draw else None, horizon=24.)  # only the first day is scored
            result = evaluate(layer, ensemble, piroxicam, parity=False)
            for key in ["scenario", "w_for_parity_day1", *asdict(variant)]:
                result.pop(key, None)
            rows.append(dict(ensemble=ensemble, set=number, **asdict(variant),
                             suppression_combo_6h=layer.s_combo[i6], suppression_gap_6h=layer.s_combo[i6] - layer.s_para[i6],
                             suppression_combo_24h=layer.s_combo[i24],
                             day1_suppression_gap=average(layer.s_test - layer.s_ref, layer.t), **result))
    return pd.DataFrame(rows), sampled


def population_summary(population):
    """How many plausible sets survive each criterion, and the first-day advantage among the survivors."""
    rows = []
    for ensemble, group in population.groupby("ensemble", sort=False):
        fit = group[group.admissible]
        def within(prefix, tolerance):
            errors = fit[[f"{prefix}_error_12", f"{prefix}_error_24"]]
            return errors.notna().all(axis=1) & (errors.abs() <= tolerance).all(axis=1)
        criteria = [("sampled", group), ("calibratable", group[group.w_fit.notna()]), ("admissible", fit),
                    ("piroxicam_calibratable", fit[fit.piroxicam_site_drive.notna()])]
        for assay in ("wba", "whma"):  # piroxicam predicted from whole-blood potency, all three visits within 1 point
            potency = fit[[f"piroxicam_{assay}_error_{hour}" for hour in VISITS]]
            criteria.append((f"piroxicam_from_{assay}_potency_within_1", fit[(potency.abs() <= 1.).all(axis=1)]))
        if len(fit):
            criteria.append(("lowest_tenth_heldout_rmse", fit[fit.heldout_rmse <= fit.heldout_rmse.quantile(.1)]))
        for tolerance in TOLERANCES:
            tag = f"within_{tolerance:g}".replace(".", "p")
            arms = {arm: within(arm, tolerance) for arm in ["para", "combo", "piroxicam"]}
            criteria += [(f"paracetamol_{tag}", fit[arms["para"]]), (f"combination_{tag}", fit[arms["combo"]]),
                         (f"piroxicam_{tag}", fit[arms["piroxicam"]]),
                         (f"all_arms_{tag}", fit[arms["para"] & arms["combo"] & arms["piroxicam"]])]
        for criterion, part in criteria:
            advantage = part.day1_advantage.dropna()
            quantiles = np.quantile(advantage, [.025, .5, .975]) if len(advantage) else [np.nan] * 3
            rows.append(dict(ensemble=ensemble, criterion=criterion, sets=len(part), share_of_sampled=len(part) / len(group),
                             share_of_admissible=len(part) / len(fit) if len(fit) and criterion not in ("sampled", "calibratable") else np.nan,
                             day1_advantage_min=advantage.min() if len(advantage) else np.nan,
                             day1_advantage_q025=quantiles[0], day1_advantage_median=quantiles[1],
                             day1_advantage_q975=quantiles[2], day1_advantage_max=advantage.max() if len(advantage) else np.nan,
                             share_with_positive_advantage=float((advantage > 0.).mean()) if len(advantage) else np.nan))
    return pd.DataFrame(rows)


def robustness_table(x, q, ledger, piroxicam, seed, reference, structures=()):
    """Do the counts hold in other samples, in a larger pooled sample, and when the arm means are uncertain?

    structures lists further variants as (label, experiment). Each repeats the first sample with the
    same parameter sets and other plasma curves.
    """
    held = [f"{arm}_error_{hour}" for arm in ["para", "combo", "piroxicam"] for hour in VISITS[1:]]
    def rows(analysis, replicate, population):
        out = []
        for ensemble, group in population.groupby("ensemble", sort=False):
            fit = group[group.admissible]
            complete = fit[held].notna().all(axis=1)
            near = fit[complete & (fit[held].abs() <= 1.).all(axis=1)]
            out.append(dict(analysis=analysis, ensemble=ensemble, replicate=replicate, sets=len(group), admissible=len(fit),
                            combination_within_1=int((fit[["combo_error_12", "combo_error_24"]].abs() <= 1.).all(axis=1).sum()),
                            all_arms_within_1=len(near),
                            all_arms_within_0p5=int((complete & (fit[held].abs() <= .5).all(axis=1)).sum()),
                            admissible_share=len(fit) / len(group),
                            day1_advantage_median=fit.day1_advantage.median() if len(fit) else np.nan,
                            share_with_positive_advantage=float((fit.day1_advantage > 0.).mean()) if len(fit) else np.nan,
                            within_1_favoring_combination=int((near.day1_advantage > 0.).sum()),
                            within_1_day1_advantage_median=near.day1_advantage.median() if len(near) else np.nan))
        return out
    keep = ["ensemble", "admissible", "day1_advantage", *held]
    samples = [reference[keep]]
    table = rows("reference_sample", 0, reference)
    for replicate in range(1, REPLICATES + 1):
        population, _ = virtual_population(x, q, ledger, piroxicam, seed, replicate=replicate)
        samples.append(population[keep])
        table += rows("further_sample", replicate, population)
    table += rows("pooled_samples", -1, pd.concat(samples, ignore_index=True))
    resampled, _ = virtual_population(x, q, ledger, piroxicam, seed, resample_arm_means=True)
    table += rows("arm_means_resampled", 0, resampled)
    for label, experiment in structures:
        varied, _ = virtual_population(experiment, q, ledger, piroxicam, seed)
        table += rows(label, 0, varied)
    return pd.DataFrame(table)


def prcc(inputs, output):
    """Partial rank correlation of each input column with the output, adjusting for the other columns."""
    ranks = np.column_stack([rankdata(column) for column in np.column_stack([inputs, output]).T])
    precision = np.linalg.inv(np.corrcoef(ranks, rowvar=False))
    coefficient = -precision[:-1, -1] / np.sqrt(np.diag(precision)[:-1] * precision[-1, -1])
    df = len(output) - inputs.shape[1] - 1
    p = 2. * student_t.sf(np.abs(coefficient) * np.sqrt(df / (1. - coefficient**2)), df)
    return coefficient, p


def global_sensitivity(population, sampled):
    """Partial rank correlations over the sampled ranges.

    Outputs that exist for every set use all sets. The fitted fraction uses the calibratable sets and
    the held-out outputs use the admissible sets, so those coefficients are conditional on that selection.
    """
    outputs = [("suppression_combo_6h", "all"), ("suppression_gap_6h", "all"), ("suppression_combo_24h", "all"),
               ("day1_suppression_gap", "all"), ("admissible", "all"), ("w_fit", "calibratable"),
               ("combo_error_24", "admissible"), ("heldout_rmse", "admissible"), ("day1_advantage", "admissible")]
    rows = []
    for ensemble, group in population.groupby("ensemble", sort=False):
        names = sampled[ensemble]
        for output, subset in outputs:
            part = group if subset == "all" else group[group.w_fit.notna()] if subset == "calibratable" else group[group.admissible]
            part = part[part[output].notna()]
            if len(part) < len(names) + 10:
                continue
            coefficient, p = prcc(part[names].to_numpy(float), part[output].to_numpy(float))
            for name, value, pv in zip(names, coefficient, p):
                rows.append(dict(ensemble=ensemble, output=output, sets_used=subset, n=len(part), parameter=name,
                                 prcc=value, p_value=pv))
    table = pd.DataFrame(rows)
    table["rank_within_output"] = table.groupby(["ensemble", "output"]).prcc.transform(lambda v: v.abs().rank(ascending=False)).astype(int)
    return table


def qualification(x, q, exvivo, tissue, printed_pk, paracetamol):
    """Compare the layer with human measurements that took no part in building it.

    Ex vivo rows use plasma concentrations at whole-blood potency. The published mean inhibitions are
    unweighted means over the sampling times, so the model is averaged over the same times. The tissue rows
    use prostaglandin E2 measured at a dental surgical site after paracetamol 1000 mg given one hour before surgery.
    """
    layer = Layer(x, q)
    index = lambda hour: round(hour / x.dt)
    sampled = paracetamol.time_h[paracetamol.time_h > 0].to_numpy(float)
    def mean_at(values, end):
        return float(np.mean([values[index(hour)] for hour in sampled if hour <= end]))
    dose = ((0, 1000),)
    apap = layer.paracetamol_um(dose)
    apap_cox1, apap_cox2 = layer.blood_inhibition(para=dose)
    ace_cox1, ace_cox2 = layer.blood_inhibition(ace=((0, 100),))
    diclofenac, _ = layer.plasma_um(((0, 100),))
    twice_daily = tuple((hour, 100) for hour in range(0, 72, 12))
    steady = slice(index(60), index(72) + 1)  # sixth interval: the measured curve ends at 48 h, so this is steady state
    steady_diclofenac = layer.plasma_um(twice_daily)[0][steady]
    by_diclofenac = 1. - 1. / (1. + (steady_diclofenac / q.diclofenac_ic50_cox2_um) ** q.diclofenac_hill_cox2)
    model = {
        "paracetamol_1000mg_tmax_h": float(x.t[apap.argmax()]),
        "paracetamol_1000mg_peak_um": float(apap.max()),
        "paracetamol_1000mg_terminal_half_h": x.p.apap_half,
        "paracetamol_1000mg_max_cox2_inhibition": apap_cox2.max(),
        "paracetamol_1000mg_max_cox1_inhibition": apap_cox1.max(),
        "paracetamol_1000mg_mean_cox2_inhibition_0p25_5h": mean_at(apap_cox2, 5.),
        "paracetamol_1000mg_mean_cox1_inhibition_0p25_5h": mean_at(apap_cox1, 5.),
        "paracetamol_1000mg_mean_cox2_inhibition_0p25_24h": mean_at(apap_cox2, 24.),
        "paracetamol_1000mg_mean_cox1_inhibition_0p25_24h": mean_at(apap_cox1, 24.),
        "paracetamol_1000mg_hours_above_cox2_ic50": float(np.sum(apap >= q.apap_ic50_cox2_um) * x.dt),
        "aceclofenac_100mg_max_cox1_inhibition_measured": ace_cox1.max(),
        "aceclofenac_100mg_peak_cox1_inhibition_calculated": ace_cox1.max(),
        "aceclofenac_100mg_peak_cox2_inhibition_calculated": ace_cox2.max(),
        "aceclofenac_100mg_steady_state_trough_cox2_inhibition_calculated": by_diclofenac.min(),
        "aceclofenac_100mg_steady_state_peak_cox2_inhibition_calculated": by_diclofenac.max(),
        "aceclofenac_100mg_diclofenac_um_at_24h": diclofenac[index(24)],
    }
    published = exvivo.set_index("check")
    rows = [dict(check=key, model_value=value, published_relation=published.published_relation[key],
                 published_value=published.published_value[key], unit=published.unit[key], source=published.source[key],
                 note=published.note[key]) for key, value in model.items()]
    rows.append(dict(check="aceclofenac_100mg_peak_diclofenac_um", model_value=diclofenac.max(), published_relation="=",
                     published_value=printed_pk.set_index("species").cmax_um["diclofenac"], unit="micromol/L", source="S3",
                     note="The published value is the mean of individual peaks. The model value is the peak of the curve in use, "
                          "which for the measured mean curve is lower because individual peaks fall at different times."))
    # Tissue: samples from 100 to 180 min after surgery, when cyclooxygenase-2 dominates. Each sample collects
    # 20 min of dialysate, so its midpoint is 10 min earlier. The dose was given 60 min before surgery.
    late = tissue[tissue.time_after_surgery_min >= 100]
    observed = float((late.paracetamol_1000mg_pg_ml / late.placebo_pg_ml).mean())
    spared = float((late.rofecoxib_50mg_pg_ml / late.placebo_pg_ml).mean())
    at = np.interp(1. + (late.time_after_surgery_min - 10.) / 60., x.t, apap)
    def site_ratio(scale):
        cox2 = 1. / (1. + scale * at / q.apap_ic50_cox2_um)
        cox1 = 1. / (1. + scale * at / q.apap_ic50_cox1_um)
        return float(np.mean(q.cox1_share * cox1 + (1. - q.cox1_share) * cox2))
    implied = brentq(lambda scale: site_ratio(scale) - observed, 0., 20.) if site_ratio(20.) < observed < site_ratio(0.) else np.nan
    rows += [
        dict(check="paracetamol_1000mg_site_pge2_vs_placebo_100_to_180min", model_value=site_ratio(q.apap_peripheral_scale),
             published_relation="=", published_value=observed, unit="fraction", source="S30",
             note="Mean of five microdialysis samples at a third-molar surgical site, read from a figure. The model value uses "
                  "the reference site potency and cyclooxygenase-1 share with no change in enzyme level."),
        dict(check="paracetamol_site_potency_implied_by_tissue_pge2", model_value=q.apap_peripheral_scale, published_relation="=",
             published_value=implied, unit="ratio", source="S30",
             note="Site potency of paracetamol relative to whole blood that reproduces the tissue ratio above at the reference "
                  "cyclooxygenase-1 share. It is not used to set the parameter."),
        dict(check="cox1_share_bound_from_rofecoxib_site_pge2", model_value=q.cox1_share, published_relation="<=",
             published_value=spared, unit="fraction", source="S30",
             note="Prostaglandin E2 left by rofecoxib 50 mg relative to placebo over the same samples. If rofecoxib blocks "
                  "cyclooxygenase-2 fully and spares cyclooxygenase-1, this bounds the cyclooxygenase-1 share from above."),
    ]
    table = pd.DataFrame(rows)
    table["model_minus_published"] = table.model_value - table.published_value
    return table


def nsaid_tissue_check(x, q, ledger, drugs, tissue):
    """Prostanoids at a dental surgical site after celecoxib and ibuprofen, predicted from plasma kinetics and whole-blood potency.

    Each drug was given 8 h and 1 h before third-molar surgery. Its plasma curve is the one-compartment curve through
    the printed peak, time of peak and half-life, and the site follows plasma with the partition and half-time of the
    layer. Prostaglandin E2 relative to placebo is f a1 + (1 - f) a2 with no change in enzyme level, as in the
    paracetamol tissue check, and thromboxane B2 relative to placebo is a1. Samples from 100 to 240 min after surgery
    are used. Each collects 20 min of dialysate, so its midpoint is 10 min earlier. None of these data took part in
    building or calibrating the layer.
    """
    dt = x.dt
    late = tissue[tissue.time_after_surgery_min >= 100]
    partition = ledger.set_index("parameter").loc["tissue_partition"]
    slope = lambda ic50, ic80: float(np.log(4.) / np.log(ic80 / ic50))  # the IC80 is where the drive equals 4
    rows = []
    for drug in drugs.itertuples():
        doses = sorted((float(hours) for hours in str(drug.doses_h_before_surgery).split(";")), reverse=True)
        time = np.arange(round((doses[0] + 5.) / dt) + 1) * dt  # starts at the first dose
        ke = np.log(2) / drug.half_life_h
        ka = brentq(lambda rate: np.log(rate / ke) / (rate - ke) - drug.tmax_h, ke * 1.001, 1000.)
        shape = np.exp(-ke * time) - np.exp(-ka * time)
        single = drug.cmax_ug_ml_per_dose * 1000. / drug.molar_mass_g_mol * shape / shape.max()
        plasma = oral_sum(single, [(doses[0] - hours, 1.) for hours in doses], dt, 1.)
        at = np.round((doses[0] + (late.time_after_surgery_min.to_numpy(float) - 10.) / 60.) / dt).astype(int)
        lagged = lag(plasma, dt, q.tissue_half_h)[at]
        cox1 = (drug.ic50_cox1_um, slope(drug.ic50_cox1_um, drug.ic80_cox1_um))
        activity = lambda site, potency: 1. / (1. + (site / potency[0]) ** potency[1])
        name = f"{drug.drug}_{drug.dose_mg:g}mg"
        for marker, assay in [("pge2", "wba"), ("pge2", "whma"), ("txb2", "")]:
            cox2 = (getattr(drug, f"ic50_cox2_{assay}_um"), slope(getattr(drug, f"ic50_cox2_{assay}_um"), getattr(drug, f"ic80_cox2_{assay}_um"))) if assay else None
            def predicted(kp):
                a1 = activity(kp * lagged, cox1)
                return float(np.mean(a1 if cox2 is None else q.cox1_share * a1 + (1. - q.cox1_share) * activity(kp * lagged, cox2)))
            observed = float((late[f"{name}_{marker}_pg_ml"] / late[f"placebo_{marker}_pg_ml"]).mean())
            implied = brentq(lambda kp: predicted(kp) - observed, 1e-4, 100.) if predicted(1e-4) > observed > predicted(100.) else np.nan
            rows.append(dict(drug=drug.drug, dose_mg=drug.dose_mg, marker=marker, cox2_assay=assay if assay else "not_used", samples=len(late),
                             plasma_um_at_first_sample=float(plasma[at[0]]), plasma_um_at_last_sample=float(plasma[at[-1]]),
                             observed_ratio_to_placebo=observed, model_ratio_to_placebo=predicted(q.tissue_partition),
                             model_ratio_at_low_partition=predicted(partition.low), model_ratio_at_high_partition=predicted(partition.high),
                             implied_site_partition=implied,
                             implied_partition_in_sampled_range=bool(partition.low <= implied <= partition.high)))
    table = pd.DataFrame(rows)
    table["model_minus_observed"] = table.model_ratio_to_placebo - table.observed_ratio_to_placebo
    return table


def paracetamol_time_course(x, q, measured):
    """Model against the mean plasma concentration and ex vivo inhibition measured after paracetamol 1000 mg.

    The measured values were read from published figures. Inhibition is 1 minus activity relative to baseline.
    The model applies whole-blood potency to its own plasma concentration. Of these data only the area under
    the plasma curve, taken from the printed table, enters the model.
    """
    layer = Layer(x, q)
    dose = ((0, 1000),)
    cox1, cox2 = layer.blood_inhibition(para=dose)
    at = lambda values: np.array([values[round(hour / x.dt)] for hour in measured.time_h])
    table = pd.DataFrame(dict(
        time_h=measured.time_h, measured_plasma_um=measured.paracetamol_um, model_plasma_um=at(layer.paracetamol_um(dose)),
        measured_cox2_inhibition=1. - measured.cox2_activity_pct / 100., model_cox2_inhibition=at(cox2),
        measured_cox1_inhibition=1. - measured.cox1_activity_pct / 100., model_cox1_inhibition=at(cox1)))
    for name in ("plasma_um", "cox2_inhibition", "cox1_inhibition"):
        table[f"{name}_model_minus_measured"] = table["model_" + name] - table["measured_" + name]
    return table


def profiles(x, q, selection):
    """Pathway states over the first day and biomarker predictions at the proposed sampling times.

    Nothing here depends on the pain calibration, so the predictions hold for any w.
    """
    schedules = [("single_para650", SINGLE_PARA, ()), ("single_combo325_100", *SINGLE_COMBO),
                 ("P650", x.regs[0].para, x.regs[0].ace), ("C325", x.regs[1].para, x.regs[1].ace)]
    day = x.t <= 24
    courses, markers = [], []
    for label, variant, stimulus in named_scenarios(q, x.p):
        if label not in selection:
            continue
        layer = Layer(x, variant, stimulus)
        for name, para, ace in schedules:
            path = layer.pathway(para, ace)
            cox1, cox2 = layer.blood_inhibition(para, ace)
            frame = pd.DataFrame(dict(scenario=label, schedule=name, time_h=x.t,
                site_diclofenac_um=layer.site_um(ace)[0], site_hydroxydiclofenac_um=layer.site_um(ace)[1],
                plasma_paracetamol_um=layer.paracetamol_um(para),
                blood_cox1_inhibition=cox1, blood_cox2_inhibition=cox2,
                site_cox1_activity=path.cox1_activity, site_cox2_activity=path.cox2_activity,
                site_cox2_enzyme_vs_untreated=path.cox2_enzyme / layer.untreated.cox2_enzyme,
                site_pge2_vs_untreated=path.pge2 / layer.untreated.pge2,
                sensitization_suppression=layer.suppression(para, ace)))
            courses.append(frame[day])
            markers.append(frame.iloc[[layer.index(h) for h in DESIGN_HOURS]].assign(time_h=DESIGN_HOURS))
    keep = ["scenario", "schedule", "time_h", "blood_cox1_inhibition", "blood_cox2_inhibition",
            "site_cox2_enzyme_vs_untreated", "site_pge2_vs_untreated", "sensitization_suppression"]
    return pd.concat(courses, ignore_index=True), pd.concat(markers, ignore_index=True)[keep]


def local_sensitivity(x, q):
    """Move one parameter at a time by 10% in each direction. A parameter at zero is raised to 0.1 instead.

    The fitted fraction can leave the unit interval, so the table reports it raw together with
    pathway outputs that need no calibration.
    """
    i, day = round(6 / x.dt), x.t <= 24
    def outputs(variant):
        layer = Layer(x, variant)
        ratio, w = layer.calibrate()
        return dict(w_fit=w, peak_over_ec50=ratio, suppression_combo_6h=layer.s_combo[i], suppression_para_6h=layer.s_para[i],
                    day1_mean_suppression_c325=average(layer.s_test[day], x.t[day]),
                    day1_mean_suppression_p650=average(layer.s_ref[day], x.t[day]))
    reference = outputs(q)
    rows = []
    for name, value in asdict(q).items():
        low, high = (0., .1) if value == 0. else (.9 * value, 1.1 * value)
        a, b = outputs(replace(q, **{name: low})), outputs(replace(q, **{name: high}))
        row = dict(parameter=name, reference_value=value, low_value=low, high_value=high)
        for key in reference:
            row[key + "_low"], row[key + "_high"] = a[key], b[key]
        # Relative change in the fitted fraction per relative change in the parameter.
        row["normalized_w_sensitivity"] = np.nan if value == 0. else (b["w_fit"] - a["w_fit"]) / reference["w_fit"] / .2
        row["w_fit_change"] = b["w_fit"] - a["w_fit"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("w_fit_change", key=np.abs, ascending=False, ignore_index=True)


def qsp_tables(x, finer, inputs, seed):
    """All tables, runtime checks and summary values of the layer for one executed Experiment."""
    q = load_parameters(inputs / "qsp_parameters.csv")
    ledger = pd.read_csv(inputs / "qsp_parameters.csv")
    exvivo = pd.read_csv(inputs / "qsp_exvivo.csv")
    tissue = pd.read_csv(inputs / "lee2007_tissue_pge2.csv")
    printed_pk = pd.read_csv(inputs / "hinz2003_pk_summary.csv")
    paracetamol = pd.read_csv(inputs / "hinz2008_paracetamol.csv")
    measured_plasma = pd.read_csv(inputs / "hinz2003_plasma.csv")
    second_reading = pd.read_csv(inputs / "second_reading.csv")
    piroxicam = load_piroxicam(inputs)
    tables = {"qsp_scenarios": scenario_table(x, q, piroxicam),
              "qsp_mechanism_scan": mechanism_scan(x, q, piroxicam),
              "qsp_resolution": resolution_table(x, q, piroxicam),
              "qsp_qualification": qualification(x, q, exvivo, tissue, printed_pk, paracetamol),
              "qsp_paracetamol_time_course": paracetamol_time_course(x, q, paracetamol),
              "qsp_nsaid_tissue_check": nsaid_tissue_check(x, q, ledger, pd.read_csv(inputs / "tissue_check_drugs.csv"),
                                                           pd.read_csv(inputs / "khan2002_tissue.csv")),
              "qsp_sensitivity": local_sensitivity(x, q)}
    tables["qsp_time_courses"], tables["qsp_biomarkers"] = profiles(
        x, q, ("reference", "tissue_retention_12h", "cox2_feedback_0p9"))
    tables["qsp_hypotheses"] = hypothesis_table(tables["qsp_mechanism_scan"], tables["qsp_scenarios"], tables["qsp_resolution"])
    population, sampled = virtual_population(x, q, ledger, piroxicam, seed)
    tables["qsp_virtual_population"] = population
    tables["qsp_population_summary"] = population_summary(population)
    tables["qsp_global_sensitivity"] = global_sensitivity(population, sampled)
    theta = metabolite_pk.fit(x.pk)
    tables["metabolite_pk_fit"] = metabolite_pk.fit_table(x.pk, theta, metabolite_pk.fit(x.pk, first_pass=False))
    # Structural checks: the same experiment with other plasma curves for the active species.
    other = "kang2008_summary_curves" if x.plasma == "hinz2003" else "hinz2003_measured_curves"
    alternative = copy.copy(x)
    if x.plasma == "hinz2003":
        alternative.species = dict(x.summary_species)
    else:
        alternative.species = {**x.summary_species, **measured_profiles(x.t, measured_plasma)}
    mechanistic = copy.copy(x)  # formation-and-elimination model fitted to the summary statistics
    mechanistic.species = metabolite_pk.profiles(x.t, x.pk, theta)
    # Formation-and-elimination model fitted to the measured curves: smooth, and not cut off at 48 h.
    measured_theta = metabolite_pk.fit_measured(measured_plasma)
    limited_theta = metabolite_pk.fit_measured(measured_plasma, diclofenac_slow_phase=False)
    tables["metabolite_pk_measured_fit"] = metabolite_pk.measured_fit_table(measured_plasma, measured_theta, limited_theta)
    fitted_curves = metabolite_pk.measured_model(x.t, measured_theta)
    fitted = copy.copy(x)
    fitted.species = {**x.species, **{name: fitted_curves[name] * metabolite_pk.MOLAR_MASS[name] / 1000.
                                      for name in ("diclofenac", "hydroxydiclofenac")}}
    # The measured curves as read a second time, by image analysis.
    reread = measured_plasma.copy()
    for column in ("diclofenac_um", "hydroxydiclofenac_um"):
        part = second_reading[(second_reading.file == "hinz2003_plasma.csv") & (second_reading.column == column)]
        reread[column] = np.maximum(np.interp(reread.time_h, part.time, part.value), 0.)
    second = copy.copy(x)
    second.species = {**x.species, **measured_profiles(x.t, reread)}
    # Paracetamol with a slow second phase at the reported terminal half-life, fitted to the measured mean curve.
    slow_half = float(exvivo.set_index("check").published_value["paracetamol_1000mg_terminal_half_h"])
    after = paracetamol[paracetamol.time_h > 0]
    fast_half, slow_share = fit_paracetamol_tail(after.time_h, after.paracetamol_um, x.p.ka, slow_half)
    two_phase = copy.copy(x)
    two_phase.p = replace(x.p, apap_half=fast_half, apap_slow_half=slow_half, apap_slow_share=slow_share)
    structures = [(other, alternative), ("mechanistic_metabolite_kinetics", mechanistic),
                  ("kinetics_fitted_to_measured_curves", fitted), ("second_reading_of_plasma_curves", second),
                  ("paracetamol_two_phase", two_phase)]
    tables["qsp_robustness"] = robustness_table(x, q, ledger, piroxicam, seed, population, structures)
    structure_rows = []
    for label, experiment in [("reference", x)] + structures:
        for model, variant, stimulus in [("reduced_model_limit", reduced_limit(q, experiment.p), "constant"), ("pathway_reference_values", q, "placebo_course")]:
            result = evaluate(Layer(experiment, variant, stimulus), model, piroxicam)
            structure_rows.append(dict(structure=label, model=model, **{key: result[key] for key in [
                "peak_over_ec50", "w_fit", "admissible", "combo_error_12", "combo_error_24", "para_error_24",
                "day1_advantage", "w_for_parity_day1"]}))
    tables["qsp_structure_checks"] = pd.DataFrame(structure_rows)
    scenarios = tables["qsp_scenarios"].set_index("scenario")
    reference, limit = scenarios.loc["reference"], scenarios.loc["reduced_model_limit"]
    collapsed = Layer(x, reduced_limit(q, x.p), "constant")
    difference = max(float(np.max(np.abs(collapsed.suppression(*SINGLE_COMBO) - x.drive(SINGLE_COMBO[1], x.p)))),
                     float(np.max(np.abs(collapsed.suppression(x.regs[1].para, x.regs[1].ace) - x.drive(x.regs[1].ace, x.p)))))
    half_step = Layer(finer, q)
    half_ratio, half_w = half_step.calibrate()
    j, k = round(6 / x.dt), round(6 / finer.dt)
    full = Layer(x, q)
    courses = tables["qsp_time_courses"]
    unit = ["blood_cox1_inhibition", "blood_cox2_inhibition", "site_cox1_activity", "site_cox2_activity",
            "site_cox2_enzyme_vs_untreated", "site_pge2_vs_untreated", "sensitization_suppression"]
    fitted = pd.concat([tables[key] for key in ["qsp_scenarios", "qsp_mechanism_scan", "qsp_resolution",
                                                "qsp_virtual_population"]]).query("admissible")
    ranged = ledger[ledger.sampling != "fixed"].set_index("parameter")
    in_range = all(population[name].between(ranged.low[name] - 1e-12, ranged.high[name] + 1e-12).all()
                   for names in sampled.values() for name in names)
    first = population[population.ensemble == "pathway"]
    strata = np.floor((first.feedback - ranged.low["feedback"]) / (ranged.high["feedback"] - ranged.low["feedback"]) * len(first))
    errors = fitted.filter(regex="_error_")
    checks = {
        "qsp_reduces_to_semi_mechanistic_model": bool(
            difference < 1e-9 and abs(limit.w_fit - x.fit_and_check(x.p)[1]) < 1e-9),
        "qsp_states_physical": bool(courses[unit].stack().between(-1e-12, 1. + 1e-12).all()
                                    and np.all(np.abs(errors.stack().dropna()) < 10.)),
        "qsp_step_halving": bool(abs(half_w - reference.w_fit) < .001 and abs(half_ratio - reference.peak_over_ec50) < .001
                                 and abs(half_step.s_combo[k] - full.s_combo[j]) < .001),
        "qsp_fitted_visits_reproduced": bool(np.allclose(fitted[["para_error_6", "combo_error_6"]], 0., atol=1e-8)
                                             and np.allclose(fitted.piroxicam_error_6.dropna(), 0., atol=1e-6)),
        "qsp_population_covers_ledger_ranges": bool(in_range and strata.nunique() == len(first)
                                                    and (population[population.ensemble == "pathway"].resolution_rate_per_h == 0.).all()),
        "qsp_robustness_reference_matches_population": bool(all(
            row.admissible == tables["qsp_population_summary"].set_index(["ensemble", "criterion"]).sets[(row.ensemble, "admissible")]
            and row.all_arms_within_1 == tables["qsp_population_summary"].set_index(["ensemble", "criterion"]).sets[(row.ensemble, "all_arms_within_1")]
            for row in tables["qsp_robustness"].query("analysis == 'reference_sample'").itertuples())),
    }
    scan = tables["qsp_mechanism_scan"]
    alone = scan[scan.admissible]
    shared = tables["qsp_resolution"].query("admissible and scenario != 'reduced_model_limit'")
    close = shared[shared.combo_error_24.abs() < .5]  # shared rates that bring the combination near its 24-hour mean
    def span(values):
        values = values.dropna()
        return [float(values.min()), float(values.max())] if len(values) else None
    findings = dict(scan_total=len(scan), scan_calibratable=int(scan.w_fit.notna().sum()), scan_admissible=len(alone),
                    admissible_min_tissue_partition=float(alone.tissue_partition.min()) if len(alone) else None,
                    combo_error_24=span(alone.combo_error_24), heldout_rmse=span(alone.heldout_rmse),
                    day1_advantage=span(alone.day1_advantage), shared_rate_admissible=len(shared),
                    shared_rate_heldout_rmse=span(shared.heldout_rmse), shared_rate_day1_advantage=span(shared.day1_advantage),
                    shared_rate_para_error_24_when_combo_within_half_point=span(close.para_error_24),
                    shared_rate_piroxicam_error_24_when_combo_within_half_point=span(close.piroxicam_error_24))
    summary_rows = tables["qsp_population_summary"].set_index(["ensemble", "criterion"])
    def number(value):
        return None if pd.isna(value) else float(value)
    populations = {}
    for ensemble, names in sampled.items():
        part = summary_rows.loc[ensemble]
        admissible = population[(population.ensemble == ensemble) & population.admissible]
        held = admissible[[f"{arm}_error_{hour}" for arm in ["para", "combo", "piroxicam"] for hour in VISITS[1:]]]
        best = admissible[held.notna().all(axis=1) & (held.abs() <= 1.).all(axis=1)]
        top = tables["qsp_global_sensitivity"].query("ensemble == @ensemble and output == 'w_fit'").sort_values("rank_within_output")
        populations[ensemble] = dict(
            sampled_parameters=len(names), sets=int(part.sets["sampled"]),
            **{key: int(part.sets[key]) for key in part.index if key != "sampled"},
            admissible_share=float(part.share_of_sampled["admissible"]),
            day1_advantage_q025=number(part.day1_advantage_q025["admissible"]),
            day1_advantage_median=number(part.day1_advantage_median["admissible"]),
            day1_advantage_q975=number(part.day1_advantage_q975["admissible"]),
            share_with_positive_advantage=number(part.share_with_positive_advantage["admissible"]),
            combo_error_24=span(admissible.combo_error_24), heldout_rmse=span(admissible.heldout_rmse),
            best_fit_day1_advantage=[number(part.day1_advantage_min["all_arms_within_1"]), number(part.day1_advantage_max["all_arms_within_1"])],
            best_fit_day1_advantage_median=number(part.day1_advantage_median["all_arms_within_1"]),
            best_fit_positive=int(((best.day1_advantage > 0.)).sum()),
            most_influential_for_w=list(top.parameter.head(3)))
    robust = tables["qsp_robustness"]
    robustness = {}
    for ensemble in sampled:
        part = robust[robust.ensemble == ensemble].set_index("analysis")
        five = part.loc[["reference_sample", "further_sample"]]
        pooled, moved = part.loc["pooled_samples"], part.loc["arm_means_resampled"]
        robustness[ensemble] = dict(
            samples=len(five), admissible_across_samples=[int(five.admissible.min()), int(five.admissible.max())],
            within_1_across_samples=[int(five.all_arms_within_1.min()), int(five.all_arms_within_1.max())],
            within_0p5_across_samples=[int(five.all_arms_within_0p5.min()), int(five.all_arms_within_0p5.max())],
            median_advantage_across_samples=[float(five.day1_advantage_median.min()), float(five.day1_advantage_median.max())],
            pooled_sets=int(pooled.sets), pooled_admissible=int(pooled.admissible), pooled_within_1=int(pooled.all_arms_within_1),
            pooled_within_0p5=int(pooled.all_arms_within_0p5), pooled_within_1_favoring_combination=int(pooled.within_1_favoring_combination),
            pooled_within_1_median_advantage=number(pooled.within_1_day1_advantage_median),
            resampled_admissible=int(moved.admissible), resampled_within_1=int(moved.all_arms_within_1),
            resampled_within_0p5=int(moved.all_arms_within_0p5),
            resampled_within_1_favoring_combination=int(moved.within_1_favoring_combination),
            resampled_median_advantage=number(moved.day1_advantage_median),
            resampled_share_with_positive_advantage=number(moved.share_with_positive_advantage),
            structures={label: dict(admissible=int(part.admissible[label]), within_1=int(part.all_arms_within_1[label]),
                                    within_0p5=int(part.all_arms_within_0p5[label]),
                                    within_1_favoring_combination=int(part.within_1_favoring_combination[label]),
                                    median_advantage=number(part.day1_advantage_median[label]),
                                    within_1_median_advantage=number(part.within_1_day1_advantage_median[label]))
                        for label, _ in structures})
    checks_table = tables["qsp_qualification"].set_index("check")
    course = tables["qsp_paracetamol_time_course"].query("time_h > 0")
    two_phase_course = paracetamol_time_course(two_phase, q, paracetamol).query("time_h > 0")
    rms = lambda values: float(np.sqrt(np.mean(values**2)))
    late = tissue[tissue.time_after_surgery_min >= 100]
    reread_tissue = second_reading[second_reading.file == "lee2007_tissue_pge2.csv"].pivot(index="time", columns="column", values="value").loc[late.time_after_surgery_min]
    digitization = dict(
        paracetamol_plasma_rmse_um=rms(course.plasma_um_model_minus_measured),
        paracetamol_plasma_max_abs_difference_um=float(course.plasma_um_model_minus_measured.abs().max()),
        paracetamol_cox2_mean_abs_difference=float(course.cox2_inhibition_model_minus_measured.abs().mean()),
        paracetamol_cox2_max_abs_difference=float(course.cox2_inhibition_model_minus_measured.abs().max()),
        paracetamol_cox1_mean_abs_difference=float(course.cox1_inhibition_model_minus_measured.abs().mean()),
        paracetamol_cox1_max_abs_difference=float(course.cox1_inhibition_model_minus_measured.abs().max()),
        paracetamol_measured_um_at_24h=float(course.measured_plasma_um.iloc[-1]), paracetamol_model_um_at_24h=float(course.model_plasma_um.iloc[-1]),
        paracetamol_two_phase=dict(fast_half_h=fast_half, slow_half_h=slow_half, slow_share=slow_share,
                                   plasma_rmse_um=rms(two_phase_course.plasma_um_model_minus_measured),
                                   model_um_at_24h=float(two_phase_course.model_plasma_um.iloc[-1])),
        tissue_ratio_first_reading=float((late.paracetamol_1000mg_pg_ml / late.placebo_pg_ml).mean()),
        tissue_ratio_second_reading=float((reread_tissue.paracetamol_1000mg_pg_ml / reread_tissue.placebo_pg_ml).mean()))
    fit = population[population.admissible]
    by_potency = {}
    for assay in piroxicam.potency:
        errors6 = fit[fit.ensemble == "pathway"][f"piroxicam_{assay}_error_6"]
        by_potency[assay] = dict(
            ic50_cox2_um=piroxicam.potency[assay][0], hill_cox2=piroxicam.potency[assay][1],
            median_error_6h=number(errors6.median()), error_6h=span(errors6),
            within_1_at_all_visits={ensemble: int(summary_rows.sets[(ensemble, f"piroxicam_from_{assay}_potency_within_1")])
                                    for ensemble in sampled})
    summary = dict(parameters=asdict(q), measured_parameters=int((ledger.status == "measured").sum()),
                   derived_parameters=int((ledger.status == "derived").sum()), plasma_source=x.plasma,
                   tissue=dict(observed_site_pge2_ratio=number(checks_table.published_value["paracetamol_1000mg_site_pge2_vs_placebo_100_to_180min"]),
                               model_site_pge2_ratio=number(checks_table.model_value["paracetamol_1000mg_site_pge2_vs_placebo_100_to_180min"]),
                               implied_paracetamol_site_potency=number(checks_table.published_value["paracetamol_site_potency_implied_by_tissue_pge2"]),
                               cox1_share_bound=number(checks_table.published_value["cox1_share_bound_from_rofecoxib_site_pge2"])),
                   piroxicam=dict(half_h=piroxicam.half_h, peak_um=piroxicam.peak_um, ic50_cox1_um=piroxicam.potency["wba"][2],
                                  hill_cox1=piroxicam.potency["wba"][3], by_potency=by_potency),
                   ledger=[dict(parameter=r.parameter, value=float(r.value), low=number(r.low), high=number(r.high),
                                sampling=r.sampling, status=r.status) for r in ledger.itertuples()],
                   robustness=robustness,
                   metabolite_model=metabolite_pk.parameters(x.pk, theta),
                   measured_kinetics=metabolite_pk.measured_parameters(measured_plasma, measured_theta),
                   formation_limited_kinetics=metabolite_pk.measured_parameters(measured_plasma, limited_theta),
                   external_curves=digitization,
                   nsaid_tissue={f"{r.drug}_{r.marker}" + ("" if r.cox2_assay == "not_used" else "_" + r.cox2_assay): dict(
                       observed=float(r.observed_ratio_to_placebo), model=float(r.model_ratio_to_placebo),
                       model_at_low_partition=float(r.model_ratio_at_low_partition), model_at_high_partition=float(r.model_ratio_at_high_partition),
                       implied_site_partition=number(r.implied_site_partition), in_sampled_range=bool(r.implied_partition_in_sampled_range))
                       for r in tables["qsp_nsaid_tissue_check"].itertuples()},
                   total_parameters=len(ledger), findings=findings, populations=populations, piroxicam_half_h=piroxicam.half_h,
                   reference_peak_over_ec50=float(reference.peak_over_ec50), reference_w_fit=float(reference.w_fit),
                   reduced_limit_w_fit=float(limit.w_fit), reduced_limit_max_suppression_difference=difference,
                   step_halving_w_difference=float(abs(half_w - reference.w_fit)))
    return tables, checks, summary
