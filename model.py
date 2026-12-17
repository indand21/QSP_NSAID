"""Semi-mechanistic pain model. Time is in hours. Oral doses are in mg."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import expm
from scipy.signal import lfilter
from scipy.optimize import brentq, least_squares
from scipy.integrate import trapezoid

# Molar masses in g/mol convert total plasma ug/mL to micromol/L.
DICLOFENAC_G_MOL = 296.15
HYDROXYDICLOFENAC_G_MOL = 312.15


@dataclass(frozen=True)
class Parameters:
    apap_half: float = 2.5
    ka: float = 2.4
    ke0: float = 1.3
    emax: float = 0.6
    hill: float = 1.0
    tissue_scale: float = 0.3
    hydroxy_potency: float = 0.1
    turnover_half: float = 2.0
    diclofenac_ic50_um: float = 0.024
    apap_slow_half: float = 0.
    apap_slow_share: float = 0.


@dataclass(frozen=True)
class Regimen:
    key: str
    title: str
    para: tuple
    ace: tuple
    role: str


def oral(dose, interval, stop=72, start=0):
    return tuple((t, dose) for t in range(start, stop, interval))


def regimens():
    p = oral(325, 12)
    a = oral(100, 12)
    return [
        Regimen("P650", "Paracetamol 650 mg every 8 h", oral(650, 8), (), "comparator"),
        Regimen("C325", "325/100 mg every 12 h", p, a, "label_strength"),
        Regimen("C350", "350/100 mg every 12 h", oral(350, 12), a, "hypothetical_strength"),
        Regimen("C350q8", "350/100 mg every 8 h", oral(350, 8), oral(100, 8), "above_label_simulation_only"),
        Regimen("P325", "Paracetamol 325 mg every 12 h", p, (), "component"),
        Regimen("A100", "Aceclofenac 100 mg every 12 h", (), a, "component"),
        Regimen("one_switch", "One 325/100 mg dose, then P650 at hour 8", ((0, 325),) + oral(650, 8, start=8), ((0, 100),), "step_down"),
        Regimen("day1_switch", "325/100 mg for 24 h, then P650", oral(325, 12, 24) + oral(650, 8, start=24), oral(100, 12, 24), "step_down"),
        Regimen("day2_switch", "325/100 mg for 48 h, then P650", oral(325, 12, 48) + oral(650, 8, start=48), oral(100, 12, 48), "step_down"),
        Regimen("day1_stop_ace", "P325 every 12 h, aceclofenac day 1 only", p, oral(100, 12, 24), "matched_paracetamol"),
    ]


def oral_sum(single, doses, dt, reference_dose):
    result = np.zeros_like(single)
    for time, dose in doses:
        index = round(time / dt)
        if index < len(result):
            result[index:] += (dose / reference_dose) * single[:len(result) - index]
    return result


@lru_cache(maxsize=64)
def apap_effect_site(dt, horizon, half, ka, ke0, slow_half=0., slow_share=0.):
    """Effect-site paracetamol after one oral dose, scaled to a peak of 1.

    A slow_share above zero adds a second plasma phase with half-life slow_half (see apap_plasma_unit_area).
    """
    k = np.log(2) / half
    if slow_share > 0.:
        ks = np.log(2) / slow_half
        matrix = np.array([[-ka, 0, 0, 0], [ka, -k, 0, 0], [ka, 0, -ks, 0],
                           [0, ke0 * (1. - slow_share), ke0 * slow_share, -ke0]])
    else:
        matrix = np.array([[-ka, 0, 0], [ka, -k, 0], [0, ke0, -ke0]])
    step = expm(matrix * dt)
    state = np.zeros(len(matrix))
    state[0] = 1.
    count = round(horizon / dt) + 1
    response = np.empty(count)
    for i in range(count):
        response[i] = state[-1]
        state = step @ state
    return response / response.max()


def apap_plasma_unit_area(time, ka, half, slow_half=0., slow_share=0.):
    """Plasma paracetamol after one oral dose, scaled to unit area under the curve.

    With slow_share s above zero the curve is (1 - s) B(ka, k) + s B(ka, k_slow), where B is the
    one-compartment curve for a unit dose. With s = 0 it is the one-compartment curve.
    """
    time = np.asarray(time, dtype=float)
    k = np.log(2) / half
    phase = lambda rate: ka / (ka - rate) * (np.exp(-rate * time) - np.exp(-ka * time))
    if slow_share <= 0.:
        return k * phase(k)
    ks = np.log(2) / slow_half
    return ((1. - slow_share) * phase(k) + slow_share * phase(ks)) / ((1. - slow_share) / k + slow_share / ks)


def fit_paracetamol_tail(time, concentration, ka, slow_half):
    """Fast half-life and slow share of a two-phase curve fitted to a measured mean curve by least squares.

    The absorption rate and the slow half-life are given and the scale is free. Used for a structural check.
    """
    time, concentration = np.asarray(time, dtype=float), np.asarray(concentration, dtype=float)
    errors = lambda theta: theta[2] * apap_plasma_unit_area(time, ka, theta[0], slow_half, theta[1]) - concentration
    start = [min(2., .5 * slow_half), .2, trapezoid(concentration, time)]
    result = least_squares(errors, start, bounds=([.3, 0., 0.], [.95 * slow_half, 1., np.inf]), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return float(result.x[0]), float(result.x[1])


def apap_effect(ce_ratio, emax, hill):
    power = np.maximum(ce_ratio, 0.) ** hill
    return emax * power / (1. + power)


def background(time, obs_time, placebo, history="pulpitis", tail_half=24.):
    if history == "constant":
        return np.full_like(time, placebo[0], dtype=float)
    knots = placebo.copy()
    if history == "flat_first6":
        knots[0] = knots[1]
    base = np.interp(time, obs_time, knots)
    return base * np.exp(-np.log(2) * np.maximum(time - obs_time[-1], 0) / tail_half)


def species_kernel(time, row):
    # A reduced plasma profile constrained to the reported Tmax, Cmax and terminal slope.
    # The rising segment is empirical. It does not identify a metabolic formation rate.
    rise = np.minimum(time / row.tmax_h, 1.)
    terminal = np.exp(-np.log(2) * np.maximum(time - row.tmax_h, 0.) / row.terminal_half_h)
    return row.cmax_ug_ml * rise * terminal


def measured_profiles(time, table):
    """Mean plasma curves of the active species read from a published figure, in ug/mL after 100 mg.

    Values between samples are interpolated linearly. The last sample is 48 h and the curve is zero after it.
    """
    masses = {"diclofenac": DICLOFENAC_G_MOL, "hydroxydiclofenac": HYDROXYDICLOFENAC_G_MOL}
    return {name: np.interp(time, table.time_h, table[name + "_um"], right=0.) * mass / 1000. for name, mass in masses.items()}


def inflammatory_suppression(diclofenac, hydroxydiclofenac, dt, par):
    # Convert total plasma ug/mL to micromol/L. The unmeasured bridge also absorbs
    # assay-to-tissue differences. It is distinct from a measured free fraction.
    equivalents = (diclofenac * (1000. / DICLOFENAC_G_MOL)
                   + par.hydroxy_potency * hydroxydiclofenac * (1000. / HYDROXYDICLOFENAC_G_MOL))
    drive = par.tissue_scale * equivalents / par.diclofenac_ic50_um
    inhibition = drive / (1. + drive)
    return turnover(inhibition, dt, par.turnover_half)


def turnover(inhibition, dt, half):
    kdt = np.log(2) * dt / half
    decay = np.exp(-kdt)
    # Exact step for piecewise-linear input with a first order turnover process.
    last_weight = 1. + np.expm1(-kdt) / kdt
    first_weight = -np.expm1(-kdt) - last_weight
    return lfilter([last_weight, first_weight], [1., -decay], inhibition)


def residual(background_vas, para_effect, suppression, fraction, structure="serial"):
    remaining = 1. - para_effect
    if structure == "serial":
        return background_vas * remaining * (1. - fraction * suppression)
    if structure == "capped_additive":
        return background_vas * np.maximum(0., remaining - fraction * suppression)
    raise ValueError(structure)


def average(values, times):
    return float(trapezoid(values, times) / (times[-1] - times[0]))


def required_fraction(times, background_vas, benchmark, para_effect, suppression, gain, structure):
    # Solve for a mean difference of gain VAS points over the specified window.
    target = average(benchmark, times) - gain
    y0 = background_vas * (1. - para_effect)
    loss = average(y0, times) - target
    if loss <= 1e-10:
        return 0.
    slope = background_vas * suppression
    if structure == "serial":
        slope = slope * (1. - para_effect)
    denom = average(slope, times)
    if denom <= 1e-12 or loss > denom + 1e-10:
        return np.nan
    guess = min(1., loss / denom)
    if structure == "serial" or np.min(y0 - guess * slope) >= -1e-12:
        return guess
    objective = lambda w: average(np.maximum(0., y0 - w * slope), times) - target
    if objective(1.) > 1e-10:
        return np.nan
    return brentq(objective, 0., 1.) if objective(1.) < 0. else 1.


def calibration_ce_ratio(observed_effect_6h, ce_at_6h, emax, hill):
    if not 0 < observed_effect_6h < emax:
        return np.nan
    return (observed_effect_6h / (emax - observed_effect_6h)) ** (1. / hill) / ce_at_6h
