"""Run the QSP_NSAID analysis locally with python run_analysis.py."""
import argparse
import hashlib
import itertools
import json
import platform
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
import scipy
from scipy.integrate import trapezoid
from evidence_analysis import (arm_data, arm_effect_profiles, design_sample_size, direct_contrasts, rescue_mbma,
                               source_dispersion_checks, source_reduction_checks, source_test_checks)
from structural_checks import comparator_recovery, interaction_ridge, slow_recovery, sustained_exposure_check
from qsp_layer import qsp_tables
from model import (DICLOFENAC_G_MOL, HYDROXYDICLOFENAC_G_MOL, Parameters, apap_effect, apap_effect_site, average, background,
                   calibration_ce_ratio, inflammatory_suppression, measured_profiles, oral_sum, regimens, required_fraction,
                   residual, species_kernel)

ROOT = Path(__file__).resolve().parent
SEED = 20261207
# Peak plasma diclofenac after aceclofenac 100 mg in an independent cohort (Hinz et al. 2003), micromol/L.
EXTERNAL_DICLOFENAC_PEAK_UM = .39
DESIGN_HOURS = (0, 2, 4, 6, 8, 12, 18, 24)
# Plasma source for diclofenac and 4'-hydroxydiclofenac. "hinz2003" uses mean curves measured to 48 h.
# "kang2008" uses curves drawn through the summary statistics of another cohort, which stop short of the slow tail.
PLASMA_SOURCE = "hinz2003"
ARCHIVE_NAME = "QSP_NSAID.zip"


class Experiment:
    def __init__(self, inputs, dt=.05, plasma=PLASMA_SOURCE):
        if plasma not in ("hinz2003", "kang2008"):
            raise ValueError(plasma)
        self.dt = dt
        self.plasma = plasma
        self.t = np.arange(round(72 / dt) + 1) * dt
        self.pain = pd.read_csv(inputs / "endodontic_pain.csv")
        self.pk = pd.read_csv(inputs / "aceclofenac_pk.csv")
        self.arms = {arm: arm_data(self.pain, arm) for arm in self.pain.arm.unique()}
        self.obs_time = self.arms["placebo"].time_h.to_numpy()
        self.pbo = self.arms["placebo"].mean_vas.to_numpy()
        self.h = background(self.t, self.obs_time, self.pbo)
        self.summary_species = {row.species: species_kernel(self.t, row) for row in self.pk.itertuples()}
        self.species = dict(self.summary_species)
        if plasma == "hinz2003":
            self.species.update(measured_profiles(self.t, pd.read_csv(inputs / "hinz2003_plasma.csv")))
        self.regs = regimens()
        self.p = Parameters()

    def ce(self, p):
        return apap_effect_site(self.dt, 72., p.apap_half, p.ka, p.ke0, p.apap_slow_half, p.apap_slow_share)

    def ratio(self, p):
        arm = self.arms["para650"].mean_vas
        target = 1. - arm[1] / (self.pbo[1] * arm[0] / self.pbo[0])
        return calibration_ce_ratio(target, self.ce(p)[round(6/self.dt)], p.emax, p.hill)

    def compound(self, key, doses):
        return oral_sum(self.species[key], doses, self.dt, 100.)

    def drive(self, doses, p):
        return inflammatory_suppression(self.compound("diclofenac", doses),
            self.compound("hydroxydiclofenac", doses), self.dt, p)

    def effect(self, doses, p, ratio):
        return apap_effect(oral_sum(self.ce(p), doses, self.dt, 650.) * ratio, p.emax, p.hill)

    def fit_and_check(self, p, structure="serial"):
        ratio = self.ratio(p)
        effects = {key: self.effect(((0, dose),), p, ratio) for key, dose in [("para650", 650), ("combo325_100", 325)]}
        s = self.drive(((0, 100),), p)
        i = round(6/self.dt)
        c = self.arms["combo325_100"].mean_vas
        remaining = 1. - effects["combo325_100"][i]
        target = c[1] / (self.pbo[1]*c[0]/self.pbo[0])
        raw_w = (remaining - target) / (s[i] * (remaining if structure == "serial" else 1.))
        w = np.clip(raw_w, 0., 1.)
        out = []
        for key, ep in effects.items():
            arm = self.arms[key]
            nh = self.h * arm.mean_vas[0] / self.pbo[0]
            pred = residual(nh, ep, s, w if key == "combo325_100" else 0., structure)
            for row in arm.itertuples():
                j = round(row.time_h/self.dt)
                out.append((key, row.time_h, row.mean_vas, pred[j], pred[j] - row.mean_vas,
                            {0:"baseline_input", 6:"calibration", 12:"temporal_holdout", 24:"temporal_holdout"}[row.time_h]))
        return ratio, raw_w, pd.DataFrame(out, columns=["arm","time_h","observed","model","error_model_minus_observed","use"])

    def strategy_results(self, p, ratio):
        ep_ref = self.effect(self.regs[0].para, p, ratio)
        benchmark = self.h * (1.-ep_ref)
        thresholds, outcomes, profiles = [], [], []
        for reg in self.regs:
            ep = self.effect(reg.para, p, ratio)
            s = self.drive(reg.ace, p)
            plasma = self.compound("aceclofenac", reg.ace)
            for start, end in [(0,24),(24,48),(48,72),(0,72)]:
                window = (self.t >= start) & (self.t <= end)
                t = self.t[window]
                nsaid = sum(d for h,d in reg.ace if start <= h < end)
                para = sum(d for h,d in reg.para if start <= h < end)
                args = [t, self.h[window], benchmark[window], ep[window], s[window]]
                for structure in ["serial","capped_additive"]:
                    for target in [0., .5, 1.]:
                        w = required_fraction(*args, target, structure)
                        thresholds.append((reg.key, start, end, structure, target, w, bool(np.isfinite(w))))
                for w in [0., .1, .25, .5, .75, 1.]:
                    y = residual(self.h[window],ep[window],s[window],w)
                    outcomes.append((reg.key, reg.role, start,end,w,para,nsaid,trapezoid(plasma[window],t),
                                     average(y,t),average(benchmark[window]-y,t)))
            if reg.key in ["P650","C325","C350","C350q8","day1_switch"]:
                profiles.append(pd.DataFrame(dict(regimen=reg.key,time_h=self.t,background_vas=self.h,
                    paracetamol_effect=ep,pg_suppression=s,aceclofenac_ug_ml=plasma,
                    diclofenac_ug_ml=self.compound("diclofenac",reg.ace),
                    hydroxydiclofenac_ug_ml=self.compound("hydroxydiclofenac",reg.ace),
                    model_vas_at_w_0p5=residual(self.h,ep,s,.5))))
        return (pd.DataFrame(thresholds,columns=["regimen","start_h","end_h","structure","target_vas","fraction_required","achievable"]),
                pd.DataFrame(outcomes,columns=["regimen","role","start_h","end_h","w","paracetamol_mg","aceclofenac_mg",
                    "parent_auc_ug_h_ml","model_mean_vas","advantage_vs_P650"]),
                pd.concat(profiles,ignore_index=True))

    def grid(self):
        # Re-fit paracetamol at hour 6 for each PD/PK shape. Only the first day enters this grid.
        window = self.t <= 24
        time = self.t[window]
        c325, c350 = self.regs[1:3]
        histories = {name:background(time,self.obs_time,self.pbo,name) for name in ["pulpitis","constant","flat_first6"]}
        drives = {}
        for scale,oh,half in itertools.product([.03,.3,1.],[0.,.1,.5],[1.,2.,6.]):
            p = replace(self.p,tissue_scale=scale,hydroxy_potency=oh,turnover_half=half)
            drives[scale,oh,half] = self.drive(c325.ace,p)[window]
        rows = []
        for hl,m,hill in itertools.product([1.25,2.5,4.],[.5,.6,.8],[.7,1.,2.]):
            p = replace(self.p,apap_half=hl,emax=m,hill=hill)
            ratio = self.ratio(p)
            ep_ref = self.effect(self.regs[0].para,p,ratio)[window]
            for reg in [c325,c350]:
                ep = self.effect(reg.para,p,ratio)[window]
                for (scale,oh,turn),s in drives.items():
                    for name,H in histories.items():
                        for struct in ["serial","capped_additive"]:
                            args = (time,H,H*(1.-ep_ref),ep,s)
                            thresholds = [required_fraction(*args,d,struct) for d in [0.,.5,1.]]
                            rows.append((reg.key,hl,m,hill,ratio,scale,oh,turn,name,struct,*thresholds))
        return pd.DataFrame(rows,columns=["regimen","para_half_h","emax","hill","peak_over_ec50","tissue_scale",
            "hydroxy_relative_potency","turnover_half_h","natural_history","structure","w_for_parity","w_for_0p5","w_for_1p0"])

    def identifiability(self):
        rows = []
        for gain,hhalf,oh,struct in itertools.product([.03,.1,.3,1.],[1.,2.,6.],[0.,.1,.5],["serial","capped_additive"]):
            p = replace(self.p,tissue_scale=gain,turnover_half=hhalf,hydroxy_potency=oh)
            ratio,w,check = self.fit_and_check(p,struct)
            held = check.query("use=='temporal_holdout' and arm=='combo325_100'")
            rows.append((gain,hhalf,oh,struct,ratio,w,0. <= w <= 1.,float(np.sqrt(np.mean(held.error_model_minus_observed**2)))))
        return pd.DataFrame(rows,columns=["tissue_scale","turnover_half_h","hydroxy_relative_potency","structure",
            "peak_over_ec50","w_implied","fit_in_unit_interval","holdout_combo_rmse"])

    def historical_replication(self):
        t, p = self.t, self.p
        ep_ref = self.effect(self.regs[0].para,p,1.)
        rows = []
        for reg in [self.regs[2],self.regs[3]]:
            ep = self.effect(reg.para,p,1.)
            for lo,hi in [(0,24),(48,72)]:
                ix = (t>=lo) & (t<=hi)
                fraction = trapezoid((ep_ref-ep)[ix],t[ix])/trapezoid((1.-ep)[ix],t[ix])
                rows.append((reg.key,lo,hi,fraction))
        return pd.DataFrame(rows,columns=["regimen","start_h","end_h","effective_input_threshold"])


def frontier(outcomes):
    # Minimize both mean pain and cumulative aceclofenac within the eligible schedule set.
    rows = []
    for _, group in outcomes.query("start_h==0 and end_h==72 and role!='above_label_simulation_only'").groupby("w"):
        for row in group.itertuples():
            cheaper = group.aceclofenac_mg <= row.aceclofenac_mg
            better = group.model_mean_vas <= row.model_mean_vas + 1e-10
            strict = (group.aceclofenac_mg < row.aceclofenac_mg) | (group.model_mean_vas < row.model_mean_vas - 1e-10)
            competitors = group[cheaper & better & strict].regimen
            rows.append((row.w,row.regimen,row.aceclofenac_mg,row.paracetamol_mg,row.model_mean_vas,
                         row.advantage_vs_P650,len(competitors)==0,"|".join(competitors)))
    return pd.DataFrame(rows,columns=["w","regimen","aceclofenac_mg","paracetamol_mg","model_mean_vas",
                                      "advantage_vs_P650","on_frontier","dominated_by"])


def tail_sensitivity(x,ratio):
    rows = []
    ref = x.effect(x.regs[0].para,x.p,ratio)
    for half in [12.,24.,48.,np.inf]:
        h = background(x.t,x.obs_time,x.pbo,tail_half=half)
        benchmark = h*(1.-ref)
        for reg in x.regs:
            if reg.role == "above_label_simulation_only":
                continue
            ep = x.effect(reg.para,x.p,ratio)
            pg = x.drive(reg.ace,x.p)
            for w in [.25,.5,.75]:
                y = residual(h,ep,pg,w)
                rows.append((reg.key,half,w,average(benchmark-y,x.t)))
    return pd.DataFrame(rows,columns=["regimen","assumed_post24_healing_half_h","w","mean_0_72h_advantage"])


def sampling_uncertainty(x, n=4000):
    rng = np.random.default_rng(SEED)
    ce = x.ce(x.p)[round(6/x.dt)]
    s = x.drive(((0,100),),x.p)[round(6/x.dt)]
    rows = []
    for rho in [0.,.5,.9]:
        sample = {}
        for key in ["placebo","para650","combo325_100"]:
            obs = x.arms[key].iloc[:2]
            se = obs.reported_dispersion.to_numpy()/np.sqrt(obs.n_analyzed.to_numpy())
            cov = np.outer(se,se)*np.array([[1.,rho],[rho,1.]])
            sample[key] = rng.multivariate_normal(obs.mean_vas,cov,size=n)
        untreated_ratio = sample["placebo"][:,1]/sample["placebo"][:,0]
        pa, co = sample["para650"], sample["combo325_100"]
        e = 1.-pa[:,1]/(untreated_ratio*pa[:,0])
        ok = (e>0.) & (e<x.p.emax)
        ratio = (e[ok]/(x.p.emax-e[ok]))**(1./x.p.hill) / ce
        remaining = 1.-apap_effect(ce*ratio*325/650,x.p.emax,x.p.hill)
        w = (1.-co[ok,1]/(co[ok,0]*untreated_ratio[ok]*remaining))/s
        admissible = (w>=0.) & (w<=1.)
        rows.append((rho,n,int(ok.sum()),int(admissible.sum()),*np.quantile(w,[.025,.5,.975]),
                     *np.quantile(ratio,[.025,.5,.975])))
    return pd.DataFrame(rows,columns=["rho","draws","para_calibratable","both_calibratable","w_unclipped_q025",
        "w_unclipped_median","w_unclipped_q975","peak_over_ec50_q025","peak_over_ec50_median","peak_over_ec50_q975"])


def absorption_sensitivity(x):
    """Halve and double the paracetamol absorption and effect-site rates, then recalibrate at 6 h."""
    day = x.t <= 24
    time = x.t[day]
    reg = x.regs[1]
    rows = []
    for ka_scale,ke0_scale in itertools.product([.5,1.,2.],repeat=2):
        p = replace(x.p,ka=x.p.ka*ka_scale,ke0=x.p.ke0*ke0_scale)
        ratio,w,check = x.fit_and_check(p)
        benchmark = (x.h*(1.-x.effect(x.regs[0].para,p,ratio)))[day]
        ep,s = x.effect(reg.para,p,ratio)[day],x.drive(reg.ace,p)[day]
        held = check.query("arm=='combo325_100' and time_h==24").error_model_minus_observed.iloc[0]
        rows.append((p.ka,p.ke0,ratio,w,required_fraction(time,x.h[day],benchmark,ep,s,0.,"serial"),
                     average(benchmark-residual(x.h[day],ep,s,float(np.clip(w,0.,1.))),time),held))
    return pd.DataFrame(rows,columns=["ka_per_h","ke0_per_h","peak_over_ec50","w_implied","w_for_parity_day1",
                                      "day1_advantage_at_fitted_w","combo_error_24"])


def digitization_checks(inputs):
    """Compare the values read from published figures with a second reading made by image analysis."""
    second = pd.read_csv(inputs/"second_reading.csv")
    rows = []
    for (name,column),part in second.groupby(["file","column"],sort=False):
        first = pd.read_csv(inputs/name)
        both = part.merge(first[[first.columns[0],column]],left_on="time",right_on=first.columns[0])
        if len(both) != len(part):
            raise ValueError(f"second reading of {name} {column} has times that the first reading lacks")
        gap = (both.value-both[column]).abs()
        rows.append(dict(file=name,column=column,points_in_first_reading=len(first),points_read_twice=len(both),
            mean_absolute_difference=gap.mean(),max_absolute_difference=gap.max(),time_of_max_difference=float(both.time[gap.idxmax()]),
            units_per_pixel=float(part.units_per_pixel.iloc[0]),max_difference_in_pixels=gap.max()/float(part.units_per_pixel.iloc[0])))
    return pd.DataFrame(rows)


def calculate(out, inputs, dt):
    out.mkdir(exist_ok=True,parents=True)
    x = Experiment(inputs,dt)
    ratio,w,held = x.fit_and_check(x.p)
    tables = {}
    tables["single_dose_contrasts"],tables["integrated_contrasts"] = direct_contrasts(x.pain)
    tables["arm_effect_profiles"] = arm_effect_profiles(x.pain,np.random.default_rng(SEED))
    tables["source_test_checks"] = source_test_checks(x.pain,pd.read_csv(inputs/"endodontic_reported_tests.csv"))
    tables["source_dispersion_checks"] = source_dispersion_checks(x.pain)
    tables["source_reduction_checks"] = source_reduction_checks(x.pain,pd.read_csv(inputs/"endodontic_reported_reduction.csv"))
    tables["temporal_check"] = held
    tables["sustained_exposure_check"] = sustained_exposure_check(x,pd.read_csv(inputs/"piroxicam_pk.csv"))
    tables["design_sample_size"] = design_sample_size(x.pain)
    tables["source_risk_of_bias"] = pd.read_csv(inputs/"risk_of_bias.csv")
    tables["regimen_thresholds"],tables["regimen_outcomes"],tables["time_courses"] = x.strategy_results(x.p,ratio)
    tables["pareto_frontier"] = frontier(tables["regimen_outcomes"])
    tables["deescalation_sensitivity"] = tail_sensitivity(x,ratio)
    tables["threshold_sensitivity"] = x.grid()
    tables["identifiability"] = x.identifiability()
    tables["absorption_sensitivity"] = absorption_sensitivity(x)
    tables["structural_alternatives"],tables["structural_profiles"] = slow_recovery(x,ratio,np.clip(w,0.,1.))
    tables["comparator_recovery_sensitivity"] = comparator_recovery(x,ratio,tables["structural_alternatives"].iloc[1:])
    tables["interaction_ridge"] = interaction_ridge(x,ratio)
    sp = tables["structural_profiles"].pivot(index="time_h",columns="structure",values="single_dose_model_vas")
    # Rows follow the time grid, so select by position and label with the nominal hour.
    extra = sp.iloc[[round(hour/dt) for hour in DESIGN_HOURS]].copy()
    extra.index = pd.Index(DESIGN_HOURS,name="time_h")
    extra["separation_transient_minus_6h_delay"] = extra.transient_6h_fit - extra.delayed_6h
    tables["design_time_points"] = extra.reset_index()
    tables["sampling_uncertainty"] = sampling_uncertainty(x)
    rescue_input = pd.read_csv(inputs/"rescue_dental_6h.csv")
    tables["rescue_models"],tables["rescue_arm_checks"] = rescue_mbma(rescue_input,x.t,x.ce(x.p),ratio,x.p)
    tables["prior_threshold_replication"] = x.historical_replication()
    pk_checks = x.pk.copy()
    # The summary curves are compared with the areas of the cohort they were drawn from.
    pk_checks["model_auc_0_24"] = [trapezoid(x.summary_species[k][x.t<=24],x.t[x.t<=24]) for k in x.pk.species]
    pk_checks["auc_relative_error"] = pk_checks.model_auc_0_24 / pk_checks.auc_t_ug_h_ml - 1.
    tables["pk_checks"] = pk_checks
    # The measured mean curves are compared with the summary statistics printed in the same report.
    measured = pd.read_csv(inputs/"hinz2003_plasma.csv")
    printed = pd.read_csv(inputs/"hinz2003_pk_summary.csv").set_index("species")
    day = measured.time_h <= 24
    rows = []
    for name, mass in [("diclofenac",DICLOFENAC_G_MOL),("hydroxydiclofenac",HYDROXYDICLOFENAC_G_MOL)]:
        curve = measured[name+"_um"]
        used = x.species[name]*1000/mass
        summary_curve = x.summary_species[name]*1000/mass
        rows.append(dict(species=name, curve_auc_0_24_um_h=trapezoid(curve[day],measured.time_h[day]),
            reported_auc_t_um_h=printed.auc_t_um_h[name], curve_peak_um=curve.max(), reported_mean_individual_cmax_um=printed.cmax_um[name],
            curve_um_at_12h=float(np.interp(12,measured.time_h,curve)), curve_um_at_24h=float(np.interp(24,measured.time_h,curve)),
            summary_curve_um_at_12h=float(summary_curve[round(12/dt)]), summary_curve_um_at_24h=float(summary_curve[round(24/dt)]),
            analysis_uses=x.plasma, analysis_um_at_12h=float(used[round(12/dt)])))
    tables["plasma_source_checks"] = pd.DataFrame(rows)
    tables["digitization_checks"] = digitization_checks(inputs)
    oa = pd.read_csv(inputs/"oa_flare.csv")
    oa["added_relief_with_paracetamol"] = oa.pid_ace100-oa.pid_combo500_100
    tables["oa_flare_contrasts"] = oa
    safety = pd.read_csv(inputs/"safe2_safety.csv")
    safety["reported_events_per_100_enrolled"] = 100*safety.reported_count/safety.group_n
    tables["external_safety_context"] = safety
    sub = tables["regimen_thresholds"].query("regimen=='C325' and start_h==0 and end_h==24 and structure=='serial' and target_vas==0")
    w0 = sub.fraction_required.iloc[0]
    window = x.t<=24
    reg = x.regs[1]
    c = residual(x.h,x.effect(reg.para,x.p,ratio),x.drive(reg.ace,x.p),w0)
    m = x.h*(1.-x.effect(x.regs[0].para,x.p,ratio))
    finer = Experiment(inputs,dt/2)
    r2, w2, _ = finer.fit_and_check(finer.p)
    reg2 = finer.regs[1]
    tf = finer.t<=24
    f0 = required_fraction(finer.t[tf],finer.h[tf],(finer.h*(1.-finer.effect(finer.regs[0].para,finer.p,r2)))[tf],
        finer.effect(reg2.para,finer.p,r2)[tf],finer.drive(reg2.ace,finer.p)[tf],0.,"serial")
    qsp, qsp_checks, qsp_summary = qsp_tables(x, finer, inputs, SEED)
    tables.update(qsp)
    dup = tables["prior_threshold_replication"].effective_input_threshold.to_numpy()
    prof = tables["time_courses"]
    zero_drug = x.drive((),x.p)
    symmetric = tables["comparator_recovery_sensitivity"].query("comparator_fit_visits=='6h_12h'")
    checks = {
        "prior_four_thresholds_within_0p02_percentage_points":bool(max(abs(dup-np.array([.1337,.1419,.0903,.0935])))<.0002),
        "break_even_auc_equality":bool(abs(average((m-c)[window],x.t[window])) < 1e-9),
        "step_halving_parity_and_calibration":bool(abs(w0-f0)<.001 and abs(w-w2)<.001 and abs(ratio-r2)/ratio<.001),
        "physical_states_and_scores":bool(prof.pg_suppression.between(0.,1.).all() and prof.model_vas_at_w_0p5.between(0.,10.).all() and max(abs(zero_drug))==0.),
        "matched_paracetamol_ratio":bool(np.allclose(oral_sum(x.ce(x.p),x.regs[3].para,dt,650),
                            (350/650)*oral_sum(x.ce(x.p),x.regs[0].para,dt,650))),
        "source_denominators":bool(x.pain.query("time_h==0").n_analyzed.sum()==115 and rescue_input.n.sum()==928),
        "source_rescue_percent_roundtrip":bool(all(round(row.rescued/row.n*100,1)==float(row.source_value.rstrip("%"))
                                  for row in rescue_input.query("study=='Qi2012'").itertuples())),
        "above_label_excluded_from_frontier":bool("C350q8" not in set(tables["pareto_frontier"].regimen)),
        # A blank threshold marks an unreachable target. pandas 3 keeps blanks when stacking, so drop them here.
        "physical_grid_thresholds":bool(tables["threshold_sensitivity"].filter(regex="^w_for").stack().dropna().between(0.,1.).all()),
        "dispersions_cannot_all_be_standard_errors":bool(not tables["source_dispersion_checks"].se_reading_possible.all()),
        "comparator_recovery_reproduces_fitted_visits":bool(
            np.allclose(symmetric.para650_predicted_6,x.arms["para650"].mean_vas[1],atol=1e-6)
            and np.allclose(symmetric.para650_predicted_12,x.arms["para650"].mean_vas[2],atol=1e-6)),
        **qsp_checks,
    }
    if not all(checks.values()):
        raise RuntimeError(checks)
    for key,data in tables.items():
        data.to_csv(out/(key+".csv"),index=False,float_format="%.8g")
    summary = dict(parameters=asdict(x.p),peak_over_ec50_fit=ratio,w_fit_raw=float(w),
        external_diclofenac_peak_observed_um=EXTERNAL_DICLOFENAC_PEAK_UM,
        model_diclofenac_peak_um=float(x.species["diclofenac"].max()*1000/DICLOFENAC_G_MOL),
        summary_curve_diclofenac_peak_um=float(x.summary_species["diclofenac"].max()*1000/DICLOFENAC_G_MOL),
        plasma_source=x.plasma,
        qsp_layer=qsp_summary,checks=checks,dt_h=dt,w0_step_halving_absolute_difference=abs(f0-w0),seed=SEED,
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                      pandas=pd.__version__,matplotlib=matplotlib.__version__),
        input_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(inputs.glob("*.csv"))})
    (out/"run_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    return x,tables,summary


def archive(out):
    """Write one ZIP holding the code, the inputs and the contents of the output directory."""
    out = Path(out)
    target = out/ARCHIVE_NAME
    project = [ROOT/"README.md",ROOT/"requirements.txt",ROOT/"requirements-lock.txt",ROOT/"pytest.ini",*sorted(ROOT.glob("*.py")),
               *sorted((ROOT/"inputs").glob("*.csv")),*sorted((ROOT/"tests").glob("*.py")),
               *sorted(f for f in (ROOT/"manuscript").rglob("*") if f.suffix in {".md",".bib",".json",".py",".docx"} and not f.name.startswith("~$"))]
    produced = [f for f in sorted(out.iterdir()) if f.is_file() and f.suffix in {".csv",".json",".png",".pdf"}]
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as bundle:
        for f in project:
            bundle.write(f,f.relative_to(ROOT).as_posix())
        for f in produced:
            bundle.write(f,"results/"+f.name)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--dt",type=float,choices=[.1,.05,.025],default=.05)
    parser.add_argument("--tables-only",action="store_true",help="Skip the PDF report and figures")
    parser.add_argument("--archive",action="store_true",help=f"Also write {ARCHIVE_NAME} with code, inputs and outputs")
    args = parser.parse_args()
    experiment,results,summary = calculate(args.out,ROOT/"inputs",args.dt)
    if not args.tables_only:
        from report import build_report
        build_report(args.out,experiment,results,summary)
    if args.archive:
        print(f"Archive written to {archive(args.out).resolve()}")
    print(f"Completed {len(results)} result tables and {len(summary['checks'])} numerical checks in {args.out.resolve()}")
