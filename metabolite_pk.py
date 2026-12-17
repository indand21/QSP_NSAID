"""Formation-and-elimination model of aceclofenac and its three plasma metabolites.

model.species_kernel draws each plasma species as a straight rise to the published peak followed
by exponential decline. That reproduces the published peak, time of peak and terminal half-life
of every species exactly, but nothing in it connects a metabolite to its precursor. This module
is the mechanistic alternative used as a structural check. After an absorption lag,

    gut                  dG/dt  = -ka G
    aceclofenac          dP/dt  = ka G - k_p P
    4'-OH-aceclofenac    formed during first pass (from ka G) and from circulating aceclofenac (k_p P)
    diclofenac           formed during first pass (from ka G) and from circulating aceclofenac (k_p P)
    4'-OH-diclofenac     formed during first pass (from ka G) and from circulating diclofenac (k_d D)

and each metabolite is eliminated at its own first-order rate. A metabolite's concentration is a
scale times a mixture of its two routes, with the first-pass share between 0 and 1. A model with
systemic formation only puts the peaks of the hydroxy metabolites hours later than published, which
is why the first-pass route is included (see sequential_only in fit_table).

The elimination rates of aceclofenac and of the two hydroxy metabolites are fixed by their
published terminal half-lives. Ten quantities are fitted to twelve published summary values, so
the fit describes the profiles and does not identify formation fractions or volumes. A metabolite
formed this way cannot decline faster than its precursor, so diclofenac inherits the half-life of
aceclofenac.
"""
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.optimize import least_squares

from model import turnover

SPECIES = ("aceclofenac", "hydroxyaceclofenac", "diclofenac", "hydroxydiclofenac")
METABOLITES = SPECIES[1:]
FINE = np.arange(0., 24.0001, .01)  # grid on which the summary statistics of the model are read
LONG = np.arange(0., 48.0001, .01)  # grid on which the model is compared with curves measured to 48 h
MEASURED = ("aceclofenac", "diclofenac", "hydroxydiclofenac")
MOLAR_MASS = {"aceclofenac": 354.18, "diclofenac": 296.15, "hydroxydiclofenac": 312.15}  # g/mol


def chain(since, rates):
    """Last compartment of a chain with a unit amount in the first one (the Bateman solution).

    Compartment i empties into compartment i + 1 at rates[i] and the last one is eliminated at rates[-1].
    """
    rates = np.array(rates, dtype=float)
    for i in range(1, len(rates)):  # equal rates make the formula singular, so nudge them apart
        while np.min(np.abs(rates[i] - rates[:i])) < 1e-7 * rates[i]:
            rates[i] *= 1. + 1e-6
    total = np.zeros_like(since)
    for i, rate in enumerate(rates):
        others = np.delete(rates, i)
        total += np.exp(-rate * since) / np.prod(others - rate)
    return np.prod(rates[:-1]) * total


def fixed_rates(pk):
    half = pk.set_index("species").terminal_half_h
    return np.log(2) / half["aceclofenac"], np.log(2) / half["hydroxyaceclofenac"], np.log(2) / half["hydroxydiclofenac"]


def profiles(time, pk, theta, first_pass=True):
    """Plasma concentration of each species in ug/mL after 100 mg, for fitted parameters theta."""
    k_p, k_m1, k_m2 = fixed_rates(pk)
    ka, lag, k_d = np.exp(theta[0]), theta[1], np.exp(theta[2])
    time = np.asarray(time, dtype=float)
    since = np.maximum(time - lag, 0.)
    started = time >= lag
    routes = {"hydroxyaceclofenac": ([ka, k_m1], [ka, k_p, k_m1]), "diclofenac": ([ka, k_d], [ka, k_p, k_d]),
              "hydroxydiclofenac": ([ka, k_m2], [ka, k_p, k_d, k_m2])}
    curves = {"aceclofenac": np.exp(theta[3]) * chain(since, [ka, k_p]) * started}
    for i, name in enumerate(METABOLITES):
        share = theta[7 + i] if first_pass else 0.
        presystemic, systemic = routes[name]
        curves[name] = np.exp(theta[4 + i]) * (share * chain(since, presystemic) + (1. - share) * chain(since, systemic)) * started
    return curves


def summaries(curves, time=FINE):
    """Peak, time of peak, area to 24 h and terminal half-life of each curve."""
    rows = {}
    late = (time >= 16.) & (time <= 24.)
    for name, curve in curves.items():
        i = int(np.argmax(curve))
        peak_time = time[i]
        if 0 < i < len(time) - 1:  # refine the time of peak with a parabola through its neighbors
            a, b, c = curve[i - 1], curve[i], curve[i + 1]
            peak_time += .5 * (a - c) / (a - 2. * b + c) * (time[1] - time[0])
        slope = np.polyfit(time[late], np.log(np.maximum(curve[late], 1e-300)), 1)[0]
        rows[name] = dict(cmax_ug_ml=curve[i], tmax_h=peak_time, auc_0_24=trapezoid(curve, time), terminal_half_h=-np.log(2) / slope)
    return rows


def fit(pk, first_pass=True):
    """Least-squares fit to the published peak, time of peak and area of the four species."""
    published = pk.set_index("species")
    def errors(theta):
        model = summaries(profiles(FINE, pk, theta, first_pass))
        out = []
        for name in SPECIES:
            out += [np.log(model[name]["cmax_ug_ml"] / published.cmax_ug_ml[name]),
                    (model[name]["tmax_h"] - published.tmax_h[name]) / published.tmax_h[name],
                    np.log(model[name]["auc_0_24"] / published.auc_t_ug_h_ml[name])]
        return np.array(out)
    scales = np.log(published.cmax_ug_ml[list(SPECIES)].to_numpy() * 3.)
    lower = np.array([np.log(.1), 0., np.log(.05), *([-20.] * 4), 0., 0., 0.])
    upper = np.array([np.log(30.), 1.45, np.log(60.), *([20.] * 4), 1., 1., 1.])
    best = None
    for lag in (.2, .7, 1.1):  # a few starting points, because the lag and the absorption rate trade off
        start = np.array([np.log(3.), lag, np.log(2.), *scales, .5, .5, .5])
        result = least_squares(errors, start, bounds=(lower, upper), xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if result.success and (best is None or result.cost < best.cost):
            best = result
    if best is None:
        raise RuntimeError("The metabolite model could not be fitted")
    return best.x


def fit_table(pk, theta, sequential=None):
    """Published and modeled summary statistics side by side, with the systemic-only fit for comparison."""
    published = pk.set_index("species")
    model = summaries(profiles(FINE, pk, theta))
    alone = summaries(profiles(FINE, pk, sequential, first_pass=False)) if sequential is not None else None
    columns = {"cmax_ug_ml": "cmax_ug_ml", "tmax_h": "tmax_h", "auc_0_24": "auc_t_ug_h_ml", "terminal_half_h": "terminal_half_h"}
    rows = []
    for name in SPECIES:
        for statistic, source in columns.items():
            reported, value = published[source][name], model[name][statistic]
            rows.append(dict(species=name, statistic=statistic, published=reported, model=value,
                             relative_error=value / reported - 1., used_in_fit=statistic != "terminal_half_h",
                             sequential_only=alone[name][statistic] if alone else np.nan))
    return pd.DataFrame(rows)


def parameters(pk, theta):
    k_p, k_m1, k_m2 = fixed_rates(pk)
    return dict(absorption_rate_per_h=float(np.exp(theta[0])), lag_h=float(theta[1]),
                diclofenac_elimination_rate_per_h=float(np.exp(theta[2])),
                aceclofenac_elimination_rate_per_h=float(k_p), hydroxyaceclofenac_elimination_rate_per_h=float(k_m1),
                hydroxydiclofenac_elimination_rate_per_h=float(k_m2),
                **{f"{name}_scale_ug_ml": float(np.exp(theta[3 + i])) for i, name in enumerate(SPECIES)},
                **{f"{name}_first_pass_share": float(theta[7 + i]) for i, name in enumerate(METABOLITES)})


def measured_model(time, theta):
    """Formation-and-elimination model for curves measured to 48 h, in micromol/L on a uniform time grid.

        aceclofenac        scale x [(1 - s) B(ka, a) + s B(ka, b)] after a lag, where B is the Bateman curve
        diclofenac         formed during first pass and from circulating aceclofenac, eliminated at k_d
        4'-OH-diclofenac   formed during first pass and from circulating diclofenac, eliminated at k_m

    Measured aceclofenac declines in two phases. A metabolite that is eliminated faster than it is formed
    follows its precursor, so the slow phase of aceclofenac carries part of the slow tail of diclofenac. It
    does not carry all of it: the ratio of diclofenac to aceclofenac rises from 0.01 at 1 h to 0.09 at 24 h.
    With 14 parameters diclofenac therefore has a slow phase of its own, with unit response
    (1 - u) exp(-k_d t) + u exp(-k_s t). With 12 parameters it has none, which is the formation-limited model.
    Each formation route delivers a unit amount, so a first-pass share is the fraction of the metabolite formed
    before aceclofenac reaches the circulation.
    """
    time = np.asarray(time, dtype=float)
    dt = time[1] - time[0]
    ka, lag, fast, slow, share = np.exp(theta[0]), theta[1], np.exp(theta[2]), np.exp(theta[3]), theta[4]
    k_d, k_m = np.exp(theta[5]), np.exp(theta[6])
    since = np.maximum(time - lag, 0.)
    started = time >= lag
    bateman = lambda rate: chain(since, [ka, rate]) * started
    parent = (1. - share) * bateman(fast) + share * bateman(slow)
    parent_area = (1. - share) / fast + share / slow
    def formed(precursor, area, rate):  # a unit amount delivered in proportion to the precursor curve
        return turnover(precursor / area, dt, np.log(2) / rate) / rate
    own, k_s = (theta[12], np.exp(theta[13])) if len(theta) > 12 else (0., k_d)
    def phase(rate):
        return theta[10] * bateman(rate) + (1. - theta[10]) * formed(parent, parent_area, rate)
    diclofenac = (1. - own) * phase(k_d) + own * phase(k_s)
    hydroxy = theta[11] * bateman(k_m) + (1. - theta[11]) * formed(diclofenac, (1. - own) / k_d + own / k_s, k_m)
    return {"aceclofenac": np.exp(theta[7]) * parent, "diclofenac": np.exp(theta[8]) * diclofenac,
            "hydroxydiclofenac": np.exp(theta[9]) * hydroxy}


def fit_measured(curves, diclofenac_slow_phase=True):
    """Least-squares fit of measured_model to the mean curves of the three species.

    Errors are relative to the measured value plus 5% of the peak of the species, so that the tail counts
    without the last samples near zero dominating.
    """
    sampled = curves[curves.time_h > 0]
    times = sampled.time_h.to_numpy(float)
    targets = {name: sampled[name + "_um"].to_numpy(float) for name in MEASURED}
    def errors(theta):
        model = measured_model(LONG, theta)
        return np.concatenate([(np.interp(times, LONG, model[name]) - observed) / (observed + .05 * observed.max())
                               for name, observed in targets.items()])
    rate = lambda half: np.log(np.log(2) / half)
    peaks = [np.log(targets[name].max() * 2.) for name in MEASURED]
    lower = np.array([np.log(.1), 0., rate(3.), rate(30.), 0., rate(10.), rate(80.), *([-20.] * 3), 0., 0.])
    upper = np.array([np.log(30.), .33, rate(.3), rate(3.), 1., rate(.1), rate(2.), *([20.] * 3), 1., 1.])
    if diclofenac_slow_phase:
        lower, upper = np.append(lower, [0., rate(60.)]), np.append(upper, [1., rate(3.)])
    best = None
    for lag in (.05, .2):  # a few starting points, because lag, absorption and first-pass shares trade off
        for diclofenac_half in (.5, 1.5):
            start = np.array([np.log(3.), lag, rate(1.2), rate(6.), .1, rate(diclofenac_half), rate(15.), *peaks, .5, .5])
            if diclofenac_slow_phase:
                start = np.append(start, [.1, rate(12.)])
            result = least_squares(errors, start, bounds=(lower, upper), xtol=1e-12, ftol=1e-12, gtol=1e-12)
            if result.success and (best is None or result.cost < best.cost):
                best = result
    if best is None:
        raise RuntimeError("The metabolite model could not be fitted to the measured curves")
    return best.x


def measured_fit_table(curves, theta, formation_limited=None):
    """Measured and modeled concentration of each species at every sampling time."""
    model = measured_model(LONG, theta)
    limited = measured_model(LONG, formation_limited) if formation_limited is not None else None
    rows = []
    for name in MEASURED:
        for hour, value in zip(curves.time_h, curves[name + "_um"]):
            rows.append(dict(species=name, time_h=hour, measured_um=value, model_um=float(np.interp(hour, LONG, model[name])),
                             formation_limited_um=float(np.interp(hour, LONG, limited[name])) if limited else np.nan))
    table = pd.DataFrame(rows)
    table["model_minus_measured_um"] = table.model_um - table.measured_um
    return table


def measured_parameters(curves, theta):
    half = lambda i: float(np.log(2) / np.exp(theta[i]))
    table = measured_fit_table(curves, theta)
    error = {f"{name}_rmse_over_peak": float(np.sqrt(np.mean(part.model_minus_measured_um**2)) / part.measured_um.max())
             for name, part in table.groupby("species", sort=False)}
    return dict(absorption_rate_per_h=float(np.exp(theta[0])), lag_h=float(theta[1]), aceclofenac_fast_half_h=half(2),
                aceclofenac_slow_half_h=half(3), aceclofenac_slow_share=float(theta[4]), diclofenac_elimination_half_h=half(5),
                hydroxydiclofenac_elimination_half_h=half(6), diclofenac_first_pass_share=float(theta[10]),
                hydroxydiclofenac_first_pass_share=float(theta[11]),
                diclofenac_slow_share=float(theta[12]) if len(theta) > 12 else 0.,
                diclofenac_slow_half_h=half(13) if len(theta) > 12 else None, **error)
