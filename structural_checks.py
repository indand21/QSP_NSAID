"""Alternative response structures prompted by the failure of the transient model."""
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from model import average, residual, turnover

DELAY_HALF_TIMES = (3., 6., 12., 24.)
RATE_LIMIT = 1.  # upper bound on a recovery rate, per hour
TIGHT = dict(ftol=1e-12, xtol=1e-12, gtol=1e-12)


def at_limit(rate):
    return bool(rate >= RATE_LIMIT - 1e-6)


def slow_recovery(x, ratio, w_transient):
    p = x.p
    c = x.arms["combo325_100"]
    scale = c.mean_vas[0]/x.pbo[0]
    ce = x.effect(((0,325),),p,ratio)
    single = x.drive(((0,100),),p)
    reg = x.regs[1]
    repeated = x.drive(reg.ace,p)
    e_repeat = x.effect(reg.para,p,ratio)
    bench = x.h*(1.-x.effect(x.regs[0].para,p,ratio))
    day = x.t <= 24
    cal = np.rint(np.array([6,12])/x.dt).astype(int)
    observed = c.mean_vas.to_numpy()[1:3]
    sd_mean = c.reported_dispersion.to_numpy()[1:3] / np.sqrt(c.n_analyzed.to_numpy()[1:3])
    def describe(label, delay, w, rate, prediction, pred_repeated, fitted):
        # A fit that stops at the rate limit no longer reproduces the visits it was fitted to.
        return dict(structure=label, delay_half_h=delay, transient_fraction=w, recovery_rate_per_h=rate,
                    predicted_6=prediction[cal[0]],predicted_12=prediction[cal[1]],
                    predicted_24=prediction[round(24/x.dt)],observed_24=c.mean_vas.iloc[-1],
                    error_24=prediction[round(24/x.dt)]-c.mean_vas.iloc[-1],
                    repeated_day1_advantage=average((bench-pred_repeated)[day],x.t[day]),
                    rate_at_upper_bound=at_limit(rate),
                    max_abs_error_at_fitted_visits=float(np.max(np.abs((prediction[cal]-observed)[:fitted]))))
    direct = residual(x.h*scale,ce,single,w_transient)
    direct_repeat = residual(x.h,e_repeat,repeated,w_transient)
    rows = [describe("transient_6h_fit",np.nan,w_transient,0.,direct,direct_repeat,1)]
    profiles = [pd.DataFrame(dict(time_h=x.t[day],structure="transient_6h_fit",single_dose_model_vas=direct[day]))]
    for delay in DELAY_HALF_TIMES:
        slow = cumulative_trapezoid(turnover(single,x.dt,delay),x.t,initial=0.)
        def predict(b):
            return residual(x.h*scale,ce,single,b[0])*np.exp(-b[1]*slow)
        def errors(b):
            return (predict(b)[cal] - observed)/sd_mean
        fit = least_squares(errors,[.5,.1],bounds=([0.,0.],[1.,RATE_LIMIT]),**TIGHT)
        if not fit.success:
            raise RuntimeError(fit.message)
        w, rate = fit.x
        curve = predict(fit.x)
        slow_repeat = cumulative_trapezoid(turnover(repeated,x.dt,delay),x.t,initial=0.)
        pred_repeat = residual(x.h,e_repeat,repeated,w)*np.exp(-rate*slow_repeat)
        label = "delayed_" + str(int(delay)) + "h"
        rows.append(describe(label,delay,w,rate,curve,pred_repeat,2))
        profiles.append(pd.DataFrame(dict(time_h=x.t[day],structure=label,single_dose_model_vas=curve[day])))
    return pd.DataFrame(rows),pd.concat(profiles,ignore_index=True)


def comparator_recovery(x, ratio, combination_only):
    """Give paracetamol the same kind of delayed recovery before comparing regimens.

    slow_recovery lets only the anti-inflammatory process speed recovery, so the repeated-dose
    benchmark keeps the transient response that overpredicts its own 24-hour mean. Here a recovery
    factor exp(-rate * integral of Z) with Z following the paracetamol effect is fitted to the
    paracetamol arm and applied to paracetamol in every regimen. The combination fraction and its
    anti-inflammatory recovery rate are then re-fitted at 6 and 12 h. Fitting the comparator through
    24 h uses the visit that motivated the alternatives, so neither variant validates a mechanism.
    """
    p, t, dt = x.p, x.t, x.dt
    pa, co = x.arms["para650"], x.arms["combo325_100"]
    visits = np.rint(np.array([6,12,24])/dt).astype(int)
    day = t <= 24
    background = {key: x.h*arm.mean_vas[0]/x.pbo[0] for key,arm in [("pa",pa),("co",co)]}
    se = {key: (arm.reported_dispersion/np.sqrt(arm.n_analyzed)).to_numpy()[1:] for key,arm in [("pa",pa),("co",co)]}
    obs = {key: arm.mean_vas.to_numpy()[1:] for key,arm in [("pa",pa),("co",co)]}
    ref, reg = x.regs[0], x.regs[1]
    single = x.drive(((0,100),),p)
    repeated = x.drive(reg.ace,p)
    reference = combination_only.set_index("delay_half_h").repeated_day1_advantage
    def area(signal, delay):
        return cumulative_trapezoid(turnover(signal,dt,delay),t,initial=0.)
    rows = []
    for label,count in [("6h_12h",2),("6h_12h_24h",3)]:
        for delay in DELAY_HALF_TIMES:
            def para(b, doses, h):
                effect = x.effect(doses,p,b[0])
                return h*(1.-effect)*np.exp(-b[1]*area(effect,delay)), effect
            def para_errors(b):
                return (para(b,((0,650),),background["pa"])[0][visits[:count]] - obs["pa"][:count])/se["pa"][:count]
            fit_p = least_squares(para_errors,[ratio,.01],bounds=([.01,0.],[200.,RATE_LIMIT]),**TIGHT)
            if not fit_p.success:
                raise RuntimeError(fit_p.message)
            new_ratio, rate_p = fit_p.x
            para_curve = para(fit_p.x,((0,650),),background["pa"])[0]
            effect = x.effect(((0,325),),p,new_ratio)
            para_factor = np.exp(-rate_p*area(effect,delay))
            nsaid_area = area(single,delay)
            def combo(b):
                return residual(background["co"],effect,single,b[0])*para_factor*np.exp(-b[1]*nsaid_area)
            def combo_errors(b):
                return (combo(b)[visits[:2]] - obs["co"][:2])/se["co"][:2]
            fit_c = least_squares(combo_errors,[.5,.1],bounds=([0.,0.],[1.,RATE_LIMIT]),**TIGHT)
            if not fit_c.success:
                raise RuntimeError(fit_c.message)
            w, rate_a = fit_c.x
            combo_curve = combo(fit_c.x)
            bench = para((new_ratio,rate_p),ref.para,x.h)[0]
            pred, _ = para((new_ratio,rate_p),reg.para,x.h)
            pred = pred*(1.-w*repeated)*np.exp(-rate_a*area(repeated,delay))
            rows.append(dict(comparator_fit_visits=label, delay_half_h=delay, peak_over_ec50=new_ratio,
                paracetamol_recovery_rate_per_h=rate_p,
                para650_predicted_6=para_curve[visits[0]], para650_predicted_12=para_curve[visits[1]],
                para650_predicted_24=para_curve[visits[2]], para650_error_24=para_curve[visits[2]]-obs["pa"][2],
                nsaid_fraction=w, nsaid_recovery_rate_per_h=rate_a, nsaid_rate_at_upper_bound=at_limit(rate_a),
                combo_predicted_6=combo_curve[visits[0]], combo_predicted_12=combo_curve[visits[1]],
                combo_predicted_24=combo_curve[visits[2]], combo_error_24=combo_curve[visits[2]]-obs["co"][2],
                repeated_day1_advantage=average((bench-pred)[day],t[day]),
                combination_only_recovery_advantage=reference.loc[delay]))
    return pd.DataFrame(rows)


def sustained_exposure_check(x, half_lives):
    """Does concurrent exposure explain the late response when exposure is sustained?

    Piroxicam is eliminated over days, so its plasma concentration changes little between 6 and
    24 h. The pain removed relative to placebo at 6 h is carried forward under two bounding
    assumptions: a saturated response that stays constant, and a response proportional to a
    concentration that declines with each published half-life. No potency is assumed.
    """
    arm = x.arms["piroxicam20"]
    untreated = x.pbo * arm.mean_vas[0] / x.pbo[0]
    observed = arm.mean_vas.to_numpy()
    start = 1. - observed[1] / untreated[1]
    hours = arm.time_h.to_numpy()
    options = [("saturated_response", "none", np.nan)] + [
        ("proportional_to_concentration", row.source, row.half_life_h) for row in half_lives.itertuples()]
    rows = []
    for label, source, half in options:
        retained = np.ones(2) if np.isnan(half) else np.exp(-np.log(2) * (hours[2:] - hours[1]) / half)
        predicted = untreated[2:] * (1. - start * retained)
        rows.append(dict(response_assumption=label, half_life_source=source, half_life_h=half,
            reduction_at_6h=start, predicted_12=predicted[0], observed_12=observed[2],
            error_12=predicted[0] - observed[2], predicted_24=predicted[1], observed_24=observed[3],
            error_24=predicted[1] - observed[3]))
    return pd.DataFrame(rows)


def interaction_ridge(x, ratio):
    p, j = x.p, round(6/x.dt)
    s = x.drive(((0,100),),p)[j]
    ep = x.effect(((0,325),),p,ratio)[j]
    c = x.arms["combo325_100"].mean_vas
    H = x.pbo[1]*c[0]/x.pbo[0]
    rows = []
    for gamma in [-1.,-.5,0.,.5,1.]:
        w = (1.-c[1]/(H*(1.-ep))) / (s*(1.+gamma*ep))
        reconstructed = H*(1.-ep)*(1.-w*s*(1.+gamma*ep))
        rows.append((gamma,w,0<=w<=1,reconstructed))
    return pd.DataFrame(rows,columns=["interaction_parameter","implied_w","physically_admissible_w","reconstructed_combo_6h"])
