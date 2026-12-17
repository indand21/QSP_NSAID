"""Render the report and publication-scale plots from the executed analysis."""
from pathlib import Path
from xml.sax.saxutils import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle
from model import DICLOFENAC_G_MOL, apap_plasma_unit_area, residual


INK = "#183040"
TEAL = "#007769"
ORANGE = "#a34b22"
BLUE = "#2e6194"
MUTED = "#516875"
# Series colors for the pathway figure, in fixed order. They pass the lightness, chroma and color-vision checks.
SERIES = ["#008a78", "#b3501f", "#2468b4"]
PARAMETER_LABELS = {"tissue_partition":"Site partition","tissue_half_h":"Site half-time",
    "sens_half_h":"Sensitization half-time","sens_k":"Sensitization half-saturation","cox1_share":"COX-1 share of PGE₂",
    "feedback":"PGE₂ feedback on COX-2","hydroxy_potency":"4′-OH-diclofenac potency",
    "apap_peripheral_scale":"Peripheral paracetamol potency","diclofenac_ic50_cox2_um":"Diclofenac IC50, COX-2",
    "diclofenac_ic50_cox1_um":"Diclofenac IC50, COX-1","apap_ic50_cox2_um":"Paracetamol IC50, COX-2",
    "apap_ic50_cox1_um":"Paracetamol IC50, COX-1","apap_bioavailability":"Paracetamol bioavailability",
    "apap_auc_um_h_per_1000mg":"Paracetamol area under the curve after 1000 mg (µmol·h/L)",
    "diclofenac_hill_cox2":"Diclofenac Hill slope, COX-2","diclofenac_hill_cox1":"Diclofenac Hill slope, COX-1",
    "hydroxydiclofenac_ic50_cox2_um":"4′-OH-diclofenac IC50, COX-2","hydroxydiclofenac_ic50_cox1_um":"4′-OH-diclofenac IC50, COX-1",
    "hydroxydiclofenac_hill_cox2":"4′-OH-diclofenac Hill slope, COX-2",
    "body_weight_kg":"Body weight","cox2_half_h":"COX-2 enzyme half-time","resolution_rate_per_h":"Resolution rate"}
HELD_OUT = [f"{arm}_error_{hour}" for arm in ["para","combo","piroxicam"] for hour in [12,24]]
NUMBER_WORDS = ["zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve"]


def count_word(n):
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else f"{n:,}"


def join_words(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# Extra outputs for a journal package. manuscript/jcp/build_jcp.py fills these before calling figures():
# formats is a list of (folder, suffix, dpi, savefig options) and substitutions rewrites figure text in those copies only.
EXPORT = {"formats": [], "substitutions": {}}


def figures(out,x,t,s):
    ratio,w=s["peak_over_ec50_fit"],float(np.clip(s["w_fit_raw"],0.,1.))
    day=x.t<=24
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":INK,"text.color":INK,
                         "axes.edgecolor":"#899ca0","xtick.color":MUTED,"ytick.color":MUTED,
                         "savefig.facecolor":"white","axes.axisbelow":True})
    def save(fig,name):
        fig.savefig(out/name,dpi=210,bbox_inches="tight",pad_inches=.1)
        if EXPORT["formats"]:
            from matplotlib.text import Text
            from matplotlib.category import StrCategoryFormatter
            from matplotlib.ticker import FixedFormatter,FuncFormatter
            def swap(label):
                for old,new in EXPORT["substitutions"].items():
                    label=label.replace(old,new)
                return label
            for item in fig.findobj(Text):
                item.set_text(swap(item.get_text()))
            for ax in fig.axes:  # fixed tick labels are redrawn from their formatter, so change them there too
                for axis in (ax.xaxis,ax.yaxis):
                    formatter=axis.get_major_formatter()
                    if isinstance(formatter,(FixedFormatter,FuncFormatter,StrCategoryFormatter)):
                        axis.set_major_formatter(FuncFormatter(lambda value,pos,old=formatter:swap(old(value,pos))))
            fig.canvas.draw()
            for folder,suffix,dpi,options in EXPORT["formats"]:
                fig.savefig(Path(folder)/(Path(name).stem+suffix),dpi=dpi,bbox_inches="tight",pad_inches=.1,**options)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharey=True,layout="constrained")
    for ax,(key,title) in zip(axes,[("para650","Paracetamol 650 mg"),("combo325_100","Paracetamol 325 + aceclofenac 100 mg")]):
        arm=x.arms[key]
        dose=((0,650),) if key=="para650" else ((0,325),)
        curve=residual(x.h*arm.mean_vas[0]/x.pbo[0],x.effect(dose,x.p,ratio),x.drive(((0,100),),x.p),w if key=="combo325_100" else 0.)
        ax.plot(x.t[day],curve[day],"--",lw=2,color=ORANGE,label="Transient model, fitted at 6 h")
        if key=="combo325_100":
            delayed=t["structural_profiles"].query("structure=='delayed_6h'")
            ax.plot(delayed.time_h,delayed.single_dose_model_vas,lw=1.8,color=BLUE,label="Exploratory delayed model")
        ax.errorbar(arm.time_h,arm.mean_vas,yerr=1.96*arm.reported_dispersion/np.sqrt(arm.n_analyzed),
                    fmt="o",color=TEAL,capsize=3,ms=5,label="Published mean ± 1.96 SE",zorder=4)
        ax.set(title=title,xlabel="Hours after first dose",xticks=[0,6,12,18,24],ylim=(0,9.1))
        ax.grid(axis="y",alpha=.2)
        ax.legend(fontsize=7.2,loc="upper right",facecolor="white",framealpha=.95)
    axes[0].set_ylabel("Pain intensity (0–10 VAS)")
    save(fig,"single_dose_pain.png")

    fig,ax=plt.subplots(figsize=(7.8,3.2),layout="constrained")
    profile=t["arm_effect_profiles"].query("assumed_baseline_visit_correlation==.5")
    for shift,(key,label,col,mark) in zip([-.35,0.,.35],[("piroxicam20","Piroxicam 20 mg",BLUE,"s"),
        ("combo325_100","Paracetamol 325 + aceclofenac 100 mg",TEAL,"o"),("para650","Paracetamol 650 mg",ORANGE,"D")]):
        z=profile[profile.arm==key]
        y=100*z.placebo_normalized_reduction
        ax.errorbar(z.time_h+shift,y,yerr=[y-100*z.ci_low,100*z.ci_high-y],marker=mark,ms=5,lw=1.8,capsize=3,color=col,label=label)
    ax.set(xticks=[6,12,24],xlim=(4,26),ylim=(0,90),xlabel="Hours after the single dose",
           ylabel="Pain removed relative to placebo course (%)")
    ax.grid(axis="y",alpha=.2)
    ax.legend(loc="upper left",fontsize=7.8,facecolor="white",framealpha=.96)
    save(fig,"arm_effect_profiles.png")

    fig,ax=plt.subplots(figsize=(7.9,2.9),layout="constrained")
    alt=t["structural_alternatives"]
    labels=["Transient only"]+[f"Delayed recovery, {h:.0f} h" for h in alt.delay_half_h.iloc[1:]]
    values=alt.repeated_day1_advantage.to_numpy()
    ax.barh(np.arange(len(values)),values,color=[ORANGE]+[TEAL]*(len(values)-1),height=.57)
    for j,v in enumerate(values):
        ax.text(v + (.022 if v>=0 else -.022),j,f"{v:+.2f}",va="center",ha="left" if v>=0 else "right",fontsize=9)
    ax.set(yticks=range(len(values)),yticklabels=labels,xlim=(-.27,max(1.02,max(values)+.2)),
           xlabel="Modeled 24-hour mean pain difference (positive favors combination)")
    ax.axvline(0,color=INK,lw=.9)
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.17)
    save(fig,"response_structure.png")

    fig,ax=plt.subplots(figsize=(7.8,3.4),layout="constrained")
    d=t["regimen_outcomes"].query("start_h==0 and end_h==24")
    for reg,label,col,ls in [("C325","325/100 mg every 12 h",TEAL,"-"),("C350","350/100 mg every 12 h",BLUE,"--"),
        ("C350q8","350/100 mg every 8 h (above label)",ORANGE,":"),("one_switch","One 325/100 mg dose, then P650","#626182","-.")]:
        z=d[d.regimen==reg]
        ax.plot(z.w*100,z.advantage_vs_P650,color=col,ls=ls,lw=2.2,label=label)
    ax.axhline(0,color=INK,lw=.9)
    ax.axhline(.5,color="#999999",ls=":",lw=.8)
    ax.set(xlim=(0,100),xlabel="Assumed NSAID-sensitive fraction of baseline pain (%)",
           ylabel="Mean VAS advantage over 24 h")
    ax.grid(axis="both",alpha=.16)
    ax.legend(loc="upper left",fontsize=7.5,ncol=2,facecolor="white",framealpha=.96)
    save(fig,"phenotype_thresholds.png")

    fig,ax=plt.subplots(figsize=(7.9,3.05),layout="constrained")
    d=t["rescue_arm_checks"].query("dose_mg>0").reset_index(drop=True)
    for i,r in d.iterrows():
        ax.plot([r.observed_fraction*100,r.leave_study_out_conditional*100],[i,i],color="#a5b3b5",lw=2)
    ax.scatter(d.observed_fraction*100,d.index,s=38,c=TEAL,label="Published frequency",zorder=3)
    ax.scatter(d.leave_study_out_conditional*100,d.index,marker="D",s=32,c=ORANGE,label="Prediction using held-study placebo",zorder=3)
    study_names={"Qi2012":"Qi","Yue2013_II":"Yue II","Lyngstad2021":"Lyngstad"}
    ax.set(yticks=d.index,yticklabels=[f"{study_names[r.study]}  {r.dose_mg} mg" for r in d.itertuples()],
           xlim=(0,100),xlabel="Patients using rescue analgesia by 6 hours (%)")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    ax.legend(loc="lower center",bbox_to_anchor=(.52,1.),ncol=2,fontsize=8,frameon=False)
    save(fig,"external_rescue.png")

    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout="constrained")
    ax=axes[0]
    course=t["qsp_time_courses"].query("schedule=='single_combo325_100'")
    first=course[course.scenario=="reference"]
    ax.plot(first.time_h,100*first.blood_cox2_inhibition,color=INK,ls=(0,(4,2)),lw=2,label="Whole-blood COX-2 inhibition")
    for (key,label,ls),col in zip([("reference","Site PGE₂ suppression, reference values","-"),
            ("tissue_retention_12h","Site PGE₂ suppression, 12 h site half-time","-."),
            ("cox2_feedback_0p9","Site PGE₂ suppression, strong feedback",":")],SERIES):
        z=course[course.scenario==key]
        ax.plot(z.time_h,100*(1.-z.site_pge2_vs_untreated),color=col,ls=ls,lw=2,label=label)
    ax.set(title="A  After one 325/100 mg dose",xlabel="Hours after the dose",xticks=[0,6,12,18,24],ylim=(0,100),
           ylabel="Inhibition or suppression (%)")
    ax.title.set_ha("left"); ax.title.set_x(0.)
    ax.grid(axis="y",alpha=.2)
    ax.legend(fontsize=7,loc="upper right",facecolor="white",framealpha=.95)
    ax=axes[1]
    scan=t["qsp_mechanism_scan"].query("admissible")
    shared=t["qsp_resolution"].query("admissible and scenario!='reduced_model_limit'")
    limit=t["qsp_scenarios"].query("scenario=='reduced_model_limit'")
    ax.axhline(0,color=INK,lw=.8); ax.axvline(0,color=INK,lw=.8)
    for data,label,col,mark in [(scan,"Pathway mechanisms only",SERIES[0],"o"),
            (shared,"With a shared resolution rate",SERIES[1],"s"),(limit,"Reduced model",SERIES[2],"D")]:
        data=data.dropna(subset=["combo_error_24","piroxicam_error_24"])
        if data.empty:  # the reduced model calibrates no piroxicam drive, so it has no point here
            continue
        ax.scatter(data.combo_error_24,data.piroxicam_error_24,s=34,color=col,marker=mark,edgecolor="white",linewidth=.8,label=label,zorder=3)
    ax.scatter([0],[0],marker="+",s=130,color=INK,linewidth=1.6,zorder=4)
    ax.annotate("Both arms reproduced",(0,0),xytext=(8,9),textcoords="offset points",fontsize=7.6,color=INK)
    ax.set(title="B  24-hour error of each admissible parameter set",xlabel="Combination, predicted minus observed VAS",
           ylabel="Piroxicam, predicted minus observed VAS")
    ax.title.set_ha("left"); ax.title.set_x(0.)
    ax.grid(alpha=.17)
    ax.legend(fontsize=7.4,loc="upper left",facecolor="white",framealpha=.95)
    save(fig,"qsp_pathway.png")

    # Model against independent human measurements. Points are measurements read from published figures.
    q=s["qsp_layer"]
    par=q["parameters"]
    fig,axes=plt.subplots(2,2,figsize=(9,6.9),layout="constrained")
    ax=axes[0,0]
    fit=t["metabolite_pk_measured_fit"].query("species=='diclofenac' and time_h>0")
    late=x.t<=48
    start=x.t>=fit.time_h.min()
    ax.plot(x.t[late&start],x.summary_species["diclofenac"][late&start]*1000/DICLOFENAC_G_MOL,color=SERIES[1],ls=(0,(4,2)),lw=1.8,
            label="Second-cohort summary curve")
    ax.plot(fit.time_h,fit.measured_um,color=SERIES[0],lw=1.6,label="Model input (interpolated)")
    ax.plot(fit.time_h,fit.measured_um,"o",color=SERIES[0],ms=5.5,mec="white",mew=.8,label="Measured mean, 12 volunteers",zorder=4)
    ax.axhline(par["diclofenac_ic50_cox2_um"],color=MUTED,lw=.9,ls=":")
    ax.annotate("COX-2 IC50",(47.5,par["diclofenac_ic50_cox2_um"]),xytext=(0,3),textcoords="offset points",ha="right",fontsize=7.4,color=MUTED)
    ax.set(yscale="log",ylim=(.001,.6),xlim=(0,49),xticks=[0,6,12,24,36,48],title="A  Plasma diclofenac after aceclofenac 100 mg",
           xlabel="Hours after the dose",ylabel="Concentration (µmol/L, log scale)")
    ax.grid(axis="y",alpha=.2)
    ax.legend(fontsize=7,loc="upper right",facecolor="white",framealpha=.95)

    course=t["qsp_paracetamol_time_course"]
    after=course[course.time_h>0]
    hours=np.linspace(0,24,481)
    plasma=par["apap_auc_um_h_per_1000mg"]*apap_plasma_unit_area(hours,x.p.ka,x.p.apap_half,x.p.apap_slow_half,x.p.apap_slow_share)
    ax=axes[0,1]
    ax.plot(hours,plasma,color=SERIES[0],lw=1.8,label="Model")
    ax.plot(course.time_h,course.measured_plasma_um,"o",color=SERIES[0],ms=5.5,mec="white",mew=.8,label="Measured mean, 5 volunteers",zorder=4)
    for value,label in [(par["apap_ic50_cox2_um"],"COX-2 IC50"),(par["apap_ic50_cox1_um"],"COX-1 IC50")]:
        ax.axhline(value,color=MUTED,lw=.9,ls=":")
        ax.annotate(label,(23.6,value),xytext=(0,3),textcoords="offset points",ha="right",fontsize=7.4,color=MUTED)
    ax.set(xlim=(0,24.5),ylim=(0,125),xticks=[0,6,12,18,24],title="B  Plasma paracetamol after 1000 mg",xlabel="Hours after the dose",
           ylabel="Concentration (µmol/L)")
    ax.grid(axis="y",alpha=.2)
    ax.legend(fontsize=7,loc="center right",facecolor="white",framealpha=.95)

    ax=axes[1,0]
    for key,label,col,mark in [("cox2","COX-2",SERIES[0],"o"),("cox1","COX-1",SERIES[1],"s")]:
        ax.plot(hours,100*plasma/(plasma+par[f"apap_ic50_{key}_um"]),color=col,lw=1.8,label=f"{label}, model")
        ax.plot(after.time_h,100*after[f"measured_{key}_inhibition"],mark,color=col,ms=5.5,mec="white",mew=.8,
                label=f"{label}, measured mean",zorder=4)
    ax.axhline(0,color=INK,lw=.8)
    ax.set(xlim=(0,24.5),ylim=(-12,100),xticks=[0,6,12,18,24],title="C  Ex vivo inhibition after paracetamol 1000 mg",xlabel="Hours after the dose",
           ylabel="Inhibition in whole blood (%)")
    ax.grid(axis="y",alpha=.2)
    ax.legend(fontsize=7,loc="upper right",facecolor="white",framealpha=.95)

    ax=axes[1,1]
    tissue=t["qsp_nsaid_tissue_check"].set_index(["drug","marker","cox2_assay"])
    site=q["tissue"]
    rows=[("PGE₂, paracetamol 1000 mg",site["observed_site_pge2_ratio"],site["model_site_pge2_ratio"],None)]
    for label,key in [("PGE₂, celecoxib 200 mg",("celecoxib","pge2","wba")),("PGE₂, ibuprofen 600 mg",("ibuprofen","pge2","wba")),
                      ("Thromboxane B₂, ibuprofen",("ibuprofen","txb2","not_used")),("Thromboxane B₂, celecoxib",("celecoxib","txb2","not_used"))]:
        r=tissue.loc[key]
        rows.append((label,r.observed_ratio_to_placebo,r.model_ratio_to_placebo,(r.model_ratio_at_high_partition,r.model_ratio_at_low_partition)))
    for i,(label,observed,model,span) in enumerate(rows):
        if span:
            ax.plot([100*span[0],100*span[1]],[i,i],color="#c3ced0",lw=5,solid_capstyle="round",
                    label="Model, partition 0.1 to 1" if i==1 else None,zorder=1)
        ax.plot([100*model],[i],"D",color=SERIES[1],ms=6.5,mec="white",mew=.8,label="Model, reference values" if i==0 else None,zorder=3)
        ax.plot([100*observed],[i],"o",color=SERIES[0],ms=6.5,mec="white",mew=.8,label="Observed" if i==0 else None,zorder=4)
    ax.set(yticks=range(len(rows)),yticklabels=[r[0] for r in rows],xlim=(0,100),title="D  Prostanoids at a dental surgical site",
           xlabel="Level relative to placebo (%)")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    ax.legend(fontsize=7,loc="center right",facecolor="white",framealpha=.95)
    for ax in axes.flat:
        ax.title.set_fontsize(9.5)
        ax.title.set_ha("left"); ax.title.set_x(0.)
    save(fig,"qsp_qualification.png")

    fig,axes=plt.subplots(1,2,figsize=(9,3.9),layout="constrained",gridspec_kw=dict(width_ratios=[1.,1.05]))
    ax=axes[0]
    rank=t["qsp_global_sensitivity"].query("ensemble=='pathway' and output=='w_fit'").sort_values("prcc",key=np.abs)
    ax.barh([PARAMETER_LABELS[k] for k in rank.parameter],rank.prcc,color=SERIES[2],height=.62)
    ax.axvline(0,color=INK,lw=.9)
    ax.set(title="What the fitted fraction w depends on",xlabel="Partial rank correlation with w",xlim=(-1,1),xticks=[-1,-.5,0,.5,1])
    ax.tick_params(axis="y",labelsize=7.4)
    ax.grid(axis="x",alpha=.17)
    ax=axes[1]
    population=t["qsp_virtual_population"]
    scored=population[population.admissible & population[HELD_OUT].notna().all(axis=1)]
    for (key,label,mark),col in zip([("pathway","Pathway mechanisms only","o"),
            ("pathway_with_resolution","With a shared resolution rate","s")],SERIES):
        z=scored[scored.ensemble==key]
        ax.scatter(z[HELD_OUT].abs().max(axis=1),z.day1_advantage,s=15,color=col,marker=mark,edgecolor="white",linewidth=.4,label=label,zorder=3)
    ax.axhline(0,color=INK,lw=.9)
    for limit,dx,align in [(.5,-3,"right"),(1.,3,"left")]:
        ax.axvline(limit,color=MUTED,lw=.9,ls=(0,(4,3)))
        ax.annotate(f"{limit:g} point",(limit,1.),xycoords=("data","axes fraction"),xytext=(dx,-4),textcoords="offset points",
                    rotation=90,ha=align,va="top",fontsize=7,color=MUTED)
    ax.set(title="Plausible parameter sets",xlabel="Largest error across held-out visits (VAS)",
           ylabel="First-day advantage of the combination (VAS)",xlim=(0,None),ylim=(None,.56))
    ax.grid(alpha=.17)
    ax.legend(fontsize=7.4,loc="lower left",facecolor="white",framealpha=.95)
    save(fig,"qsp_population.png")

    fig,ax=plt.subplots(figsize=(9,4.1),layout="constrained")
    ax.set(xlim=(0,100),ylim=(-1,47)); ax.axis("off")
    def box(x,y,w,h,text,fill="#eef3f2",weight="normal"):
        ax.add_patch(plt.Rectangle((x,y),w,h,facecolor=fill,edgecolor="#899ca0",linewidth=1.1,zorder=2))
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=8,color=INK,fontweight=weight,zorder=3,linespacing=1.25)
    def link(start,end,inhibit=False,dashed=False,rad=0.):
        style="|-|,widthA=0,widthB=.55" if inhibit else "-|>,head_length=.5,head_width=.25"
        ax.annotate("",xy=end,xytext=start,zorder=4,arrowprops=dict(arrowstyle=style,color=ORANGE if inhibit else INK,lw=1.4,
                    ls=(0,(4,3)) if dashed else "-",shrinkA=1,shrinkB=2,connectionstyle=f"arc3,rad={rad}"))
    for y,h,name in [(32.5,13,"PLASMA"),(0,30.5,"INFLAMED SITE AND PAIN")]:
        ax.add_patch(plt.Rectangle((1,y),98,h,facecolor="none",edgecolor="#c5d1d1",linewidth=1,ls=(0,(2,2))))
        ax.text(2.2,y+h-1.2,name,fontsize=7.4,color=MUTED,fontweight="bold",va="top")
    box(5,35,15,7,"Aceclofenac\n100 mg")
    box(25,35,22,7,"Diclofenac and\n4′-OH-diclofenac")
    box(58,35,18,7,"Paracetamol")
    box(27,20.5,18,7,"NSAID at the site\n(partition, half-time)")
    box(84,20.5,14,7,"Central\neffect")
    box(3,3,14,7,"Injury stimulus\n(placebo course)")
    ax.add_patch(plt.Rectangle((22.5,3),17,13,facecolor="#f8faf9",edgecolor="#899ca0",linewidth=1.1,zorder=1))
    box(24,10.5,14,4.2,"COX-1",fill="white")
    box(24,4.3,14,4.2,"COX-2 (induced)",fill="white")
    box(47,6,12,7,"Tissue\nPGE₂",weight="bold")
    box(65,6,15,7,"Nociceptor\nsensitization")
    box(86,6,12,7,"Pain\n(VAS)",weight="bold")
    link((20,38.5),(25,38.5)); link((36,35),(36,27.5))
    link((33,20.5),(31,16),inhibit=True)
    link((61,35),(39.5,14.5),inhibit=True)
    link((73,35),(91,27.5),rad=-.2); link((91,20.5),(92,13),inhibit=True)
    link((17,6.4),(24,6.4)); link((39.5,11.3),(47,11.3))
    link((47,7.3),(38,6.4),dashed=True)
    link((59,9.5),(65,9.5)); link((80,9.5),(86,9.5))
    link((72.5,6),(92,6),dashed=True,rad=.45)
    ax.text(43.3,4.6,"feedback",fontsize=7,color=MUTED,ha="center")
    ax.text(83,3.9,"resolution",fontsize=7,color=MUTED,ha="center")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([],[],color=INK,lw=1.4,label="Drives or produces"),Line2D([],[],color=ORANGE,lw=1.4,label="Inhibits"),
                       Line2D([],[],color=INK,lw=1.4,ls=(0,(4,3)),label="Optional process")],
              loc="upper right",bbox_to_anchor=(.985,.965),fontsize=7.4,frameon=False,handlelength=2.6)
    save(fig,"qsp_diagram.png")


def register_fonts():
    tt=Path(matplotlib.get_data_path())/"fonts"/"ttf"
    for name,file in [("StudySans","DejaVuSans.ttf"),("StudyBold","DejaVuSans-Bold.ttf"),("StudySerif","DejaVuSerif.ttf")]:
        pdfmetrics.registerFont(TTFont(name,str(tt/file)))
    pdfmetrics.registerFontFamily("StudySans",normal="StudySans",bold="StudyBold")


class Book:
    def __init__(self,path):
        register_fonts()
        self.c=canvas.Canvas(str(path),pagesize=A4,invariant=1)
        self.c.setTitle("Paracetamol and aceclofenac in acute dental pain")
        self.c.setAuthor("QSP_NSAID research project")
        self.w,self.h=A4
        self.x=43
        self.area=self.w-2*self.x
        self.n=0
        self.style=ParagraphStyle("text",fontName="StudySans",fontSize=9.1,leading=14,textColor=colors.HexColor(INK))
    def para(self,s,size=9.1,space=8,font="StudySans",color=INK):
        style=ParagraphStyle("_",parent=self.style,fontName=font,fontSize=size,leading=size*1.5,textColor=colors.HexColor(color))
        p=Paragraph(s,style)
        _,h=p.wrap(self.area,680)
        p.drawOn(self.c,self.x,self.y-h)
        self.y-=h+space
    def sub(self,s):
        self.para(s,11.8,4,"StudyBold",TEAL)
    def table(self,head,rows,shares=None):
        shares=shares or [1/len(head)]*len(head)
        data=[]
        for i,row in enumerate([head]+list(rows)):
            st=ParagraphStyle("_",parent=self.style,fontSize=8.45,leading=11.6,
                fontName="StudyBold" if i==0 else "StudySans",textColor=colors.white if i==0 else colors.HexColor(INK),alignment=TA_LEFT)
            data.append([Paragraph(escape(str(val)),st) for val in row])
        obj=Table(data,colWidths=[self.area*f for f in shares],hAlign="LEFT")
        obj.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#214651")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f1f6f5"),colors.white]),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),6),
            ("RIGHTPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),4),
            ("BOTTOMPADDING",(0,0),(-1,-1),4),("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#b9c7c6"))]))
        _,ht=obj.wrap(self.area,690)
        obj.drawOn(self.c,self.x,self.y-ht)
        self.y-=ht+9
    def fig(self,path,height):
        from reportlab.lib.utils import ImageReader
        img=ImageReader(str(path))
        w,h=img.getSize()
        scale=min(self.area/w,height/h)
        fw,fh=w*scale,h*scale
        self.c.drawImage(img,self.x+(self.area-fw)/2,self.y-fh,fw,fh,mask="auto")
        self.y-=fh+9
    def page(self,kicker,title):
        if self.n:
            self.close_page()
        self.n+=1
        self.y=self.h-45
        self.para("QSP_NSAID  /  "+kicker.upper(),8,7,"StudyBold",TEAL)
        self.para(title,21,12,"StudySerif")
    def close_page(self):
        if self.y<47:
            raise ValueError(f"Report page {self.n} overflows at {self.y:.1f}")
        c=self.c
        c.setStrokeColor(colors.HexColor("#ced9d9"))
        c.line(self.x,36,self.w-self.x,36)
        c.setFillColor(colors.HexColor(MUTED)); c.setFont("StudySans",7.6)
        c.drawString(self.x,22,"QSP_NSAID   /   Quantitative systems pharmacology analysis of published data   /   10 December 2026")
        c.drawRightString(self.w-self.x,22,str(self.n))
        c.showPage()
    def finish(self):
        self.close_page()
        self.c.save()


def build_report(out,x,t,s):
    out=Path(out)
    figures(out,x,t,s)
    b=Book(out/"QSP_NSAID_Report.pdf")
    alt=t["structural_alternatives"]
    slow=alt.iloc[1:]
    direct=t["single_dose_contrasts"].set_index("time_h")
    held=t["temporal_check"]
    transient=alt.iloc[0]
    slow6=slow[slow.delay_half_h==6].iloc[0]
    threshold=t["regimen_thresholds"].query("start_h==0 and end_h==24 and structure=='serial'")
    threshold=threshold.pivot(index="regimen",columns="target_vas",values="fraction_required")
    def pct(v):
        return f"{100*v:.1f}%" if np.isfinite(v) else "Unreached"
    para24=held.query("arm=='para650' and time_h==24").iloc[0]
    symmetric=t["comparator_recovery_sensitivity"].set_index("comparator_fit_visits").repeated_day1_advantage
    early,through24=symmetric.loc["6h_12h"],symmetric.loc["6h_12h_24h"]
    limited=slow[slow.rate_at_upper_bound]
    limit_note=""
    if len(limited):
        limit_note=(f" The {join_words(f'{h:.0f} h' for h in limited.delay_half_h)} alternative"
                    f"{'s' if len(limited)>1 else ''} stopped at the upper rate limit and missed a fitted mean by up to "
                    f"{limited.max_abs_error_at_fitted_visits.max():.2f} points.")

    q=s["qsp_layer"]
    found=q["findings"]
    pop=q["populations"]
    one,two=pop["pathway"],pop["pathway_with_resolution"]
    def sets_word(n):
        return f"{n} comes" if n==1 else f"{n} come"
    b.page("Summary","Can prostanoid pathway pharmacology explain the persistent response?")
    b.para("A quantitative systems pharmacology analysis of published pain data after endodontic instrumentation",12,12,color=MUTED)
    b.para("A single-dose trial found lower pain at 12 and 24 hours with paracetamol 325 mg plus aceclofenac 100 mg than with paracetamol 650 mg, although plasma diclofenac formed from aceclofenac falls to a tenth of its peak by 12 hours. Whether the combination makes up for less paracetamol when both are redosed depends on why its effect outlasts its exposure. [1, 3]",11.3,10)
    b.table(["Question","What the analysis found"],[
        ["What was observed?",f"The 24-hour mean difference was {direct.loc[24,'observed_difference']:.2f} VAS points favoring the combination, which tracked long-acting piroxicam at 12 and 24 hours."],
        ["Does exposure explain it?",f"No. With plasma curves measured to 48 hours, a model in which effect follows exposure predicts {transient.predicted_24:.2f}/10 for the combination at 24 hours against a published {transient.observed_24:.2f}/10. It gives 325/100 mg every 12 h a first-day advantage of {transient.repeated_day1_advantage:+.2f} over 650 mg every 8 h."],
        ["Does the prostanoid pathway explain it?",f"Not by itself. Of {one['sets']:,} plausible parameter sets, {one['admissible']} fit the 6-hour means and {sets_word(one['all_arms_within_1'])} within 1 point of the later means of all three drugs."],
        ["What if suppression speeds resolution?",f"{two['all_arms_within_1']} of {two['sets']:,} sets then come within 1 point and {two['all_arms_within_0p5']} within 0.5 points. {two['best_fit_positive']} of those {two['all_arms_within_1']} favor the combination, by a median of {two['best_fit_day1_advantage_median']:+.2f} points on the first day."]],[.31,.69])
    b.fig(out/"qsp_diagram.png",166)
    b.para("The pathway model. Solid dark arrows drive or produce, orange bars inhibit, and dashed arrows mark two optional processes: induction of cyclooxygenase-2 by prostaglandin E₂ and faster resolution of pain while the pathway is suppressed.",8.1,10,color=MUTED)
    b.sub("The research decision")
    b.para("Published data cannot tell whether the late response is pharmacology or a product of how the trial was run. The next experiment needs pain, drug concentrations and prostaglandin E₂ at the inflamed site between 2 and 24 hours. A late blood sample cannot separate the candidate mechanisms.")
    b.para("Throughout, combination doses give paracetamol first and aceclofenac second. The Indian 325/100 mg product specifies twice-daily use. The original 350/100 mg every-8-h comparison delivers 300 mg/day of aceclofenac and appears only as a simulation. [12, 13]",8.4,color=MUTED)

    b.page("Human observations","What the endodontic trial measured")
    b.para("Solete and Ramesh randomized 120 adults with severe symptomatic irreversible pulpitis. They gave one oral dose after shaping and cleaning the canal. The baseline score was obtained before the procedure. Both active arms below contributed 29 of 30 randomized participants to the published pain analysis. [1]")
    b.fig(out/"single_dose_pain.png",194)
    b.table(["Time","650 mg alone","325/100 mg","Difference (95% CI)"],[
        [f"{i:.0f} h",f"{r.para650:.2f}",f"{r.combo325_100:.2f}",f"{r.observed_difference:+.2f} ({r.pointwise_ci_low:+.2f}, {r.pointwise_ci_high:+.2f})"] for i,r in direct.iterrows()],[.13,.23,.22,.42])
    b.para("Positive values indicate lower mean pain with the combination. Intervals are calculated from independent randomized arms using Welch’s method on completers. The paper’s printed dispersions were treated as SD. The intervals are pointwise and do not adjust for multiple visits.",8.1,9,color=MUTED)
    b.sub("Magnitude and missing observations")
    a=t["integrated_contrasts"].query("endpoint=='time_weighted_pain_difference' and assumed_within_person_correlation==0.6").iloc[0]
    rel=t["integrated_contrasts"].query("endpoint=='time_weighted_baseline_referenced_relief'").iloc[0]
    b.para(f"Trapezoidal integration through hours 0, 6, 12 and 24 gives a mean advantage of {a.point_estimate:.2f}/10, with an approximate interval of {a.ci_low:.2f} to {a.ci_high:.2f} if the within-person correlation is 0.6. Baseline-referenced pain relief gives {rel.point_estimate:.2f} points. The pre-procedure baseline and the unsampled first six hours make both summaries sensitive to interpolation.")
    b.para(f"Two placebo recipients and one from each active group used rescue and were excluded by 12 hours. Letting the unobserved 24-hour pain in each of the two relevant arms take any value from 0 to 10 bounds the all-randomized raw difference at {direct.loc[24,'full_randomized_lower_bound']:.2f} to {direct.loc[24,'full_randomized_upper_bound']:.2f} points. These bounds condition on the reported arm means and counts. They do not include sampling error. The paper also gives inconsistent percentage changes, so the analysis uses Table 1.")

    b.page("Source appraisal","What the other arms and the source checks show")
    b.para("The trial also randomized a piroxicam 20 mg arm. Each active arm can be expressed as pain removed relative to the placebo course, 1 − (arm ÷ arm baseline) / (placebo ÷ placebo baseline). This summary needs no drug model. [1]")
    b.fig(out/"arm_effect_profiles.png",178)
    profile=t["arm_effect_profiles"].query("assumed_baseline_visit_correlation==.5").set_index(["arm","time_h"])
    def cell(key,hour):
        r=profile.loc[(key,hour)]
        return f"{100*r.placebo_normalized_reduction:.0f}% ({100*r.ci_low:.0f} to {100*r.ci_high:.0f})"
    b.table(["Single dose","6 h","12 h","24 h"],[[label,*[cell(key,h) for h in [6,12,24]]] for key,label in
        [("piroxicam20","Piroxicam 20 mg"),("combo325_100","Paracetamol 325 + aceclofenac 100 mg"),("para650","Paracetamol 650 mg")]],[.37,.21,.21,.21])
    b.para("Intervals resample the published arm means with a baseline-to-visit correlation of 0.5. Results for correlations of 0 and 0.9 are in arm_effect_profiles.csv.",8.1,9,color=MUTED)
    b.sub("Exposure does not explain the late response in any arm")
    sus=t["sustained_exposure_check"]
    combo24=held.query("arm=='combo325_100' and time_h==24").iloc[0]
    b.para(f"Piroxicam has a plasma half-life of {sus.half_life_h.min():g} to {sus.half_life_h.max():g} h, so its exposure changes little between 6 and 24 hours. Carrying its 6-hour effect forward, either unchanged or in proportion to the declining concentration, reproduces the 12-hour mean within {sus.error_12.abs().max():.2f} points but overpredicts the 24-hour mean by {sus.error_24.min():.2f} to {sus.error_24.max():.2f} points. The transient model overpredicts the paracetamol arm by {para24.error_model_minus_observed:.2f} and the combination by {combo24.error_model_minus_observed:.2f} points. The combination follows piroxicam at 12 and 24 hours although plasma diclofenac falls to a tenth of its peak by 12 hours. A late response beyond concurrent exposure is therefore present in all three active arms and is largest where the NSAID is short-lived. [1, 2, 16-18]")
    b.sub("Consistency of the published report")
    disp=t["source_dispersion_checks"]
    tests=t["source_test_checks"]
    odd=tests[~tests.consistent_with_report]
    red=t["source_reduction_checks"]
    b.para(f"Read as standard errors, {(~disp.se_reading_possible).sum()} of the {len(disp)} printed dispersions would exceed the largest SD that a 0 to 10 score with the printed mean can have. They were therefore treated as SD. Recomputing the {len(tests)} between-arm comparisons described in the article from its Table 1 agrees with {tests.consistent_with_report.sum()}. The exceptions are paracetamol versus placebo at 12 and 24 hours, reported as not significant, where the tabulated values give P = {odd.welch_p.iloc[0]:.4f} and {odd.welch_p.iloc[1]:.4f}. Printed percentage reductions differ from those implied by the tabulated means by more than one point in {(red.reported_minus_recomputed.abs()>1).sum()} of {len(red)} cells, both in the placebo arm.")
    rob=t["source_risk_of_bias"].set_index("domain").judgment
    concerns=[d.lower() for d,j in rob.items() if j=="Some concerns"]
    b.para(f"A preliminary appraisal with the RoB 2 domains rated the randomization process {rob['Randomization process'].lower()} risk, raised some concerns for {join_words(concerns)}, and gave an overall judgment of {rob['Overall'].lower()} risk. It is a single assessment that awaits an independent second assessor. The supporting text is in inputs/risk_of_bias.csv.",8.3,color=MUTED)

    marker=t["qsp_biomarkers"].query("schedule=='single_combo325_100' and time_h==18").set_index("scenario")
    b.page("Pathway model","From plasma concentration to pain")
    b.para("The model carries diclofenac and 4′-hydroxydiclofenac to the inflamed site, inhibits cyclooxygenase-1 and cyclooxygenase-2 at human whole-blood potencies, lets paracetamol inhibit the same enzymes, and passes tissue prostaglandin E₂ to nociceptor sensitization. Pain is the untreated course, reduced by the central effect of paracetamol and by the prostanoid-dependent fraction w times the fall in sensitization. [3, 19–23]")
    def span(row):
        return "Fixed" if row["sampling"]=="fixed" else f"{row['low']:g} to {row['high']:g}"
    b.table(["Parameter","Value","Sampled range","Status"],[
        [PARAMETER_LABELS[row["parameter"]],f"{row['value']:g}",span(row),row["status"].capitalize()] for row in q["ledger"]],[.46,.14,.22,.18])
    b.para(f"{count_word(q['measured_parameters']).capitalize()} of the {q['total_parameters']} parameters are measured in man and {count_word(q['derived_parameters'])} are Hill slopes derived from inhibitions that the source calculated from its own curves. Ranges of measured values are the mean plus or minus two standard errors. Plasma diclofenac and 4′-hydroxydiclofenac are mean curves measured to 48 hours in twelve volunteers, and the paracetamol profile is scaled to a measured area under the curve. With the added processes switched off, the model returns the reduced exposure-response model to within {q['reduced_limit_max_suppression_difference']:.0e}. Units and sources are in inputs/qsp_parameters.csv. [3, 19]",8.3,color=MUTED)

    qual=t["qsp_qualification"].set_index("check")
    def reading(key):
        r=qual.loc[key]
        return [f"{100*r.model_value:.0f}%",f"{100*r.published_value:.0f}%"]
    b.page("Pathway model","Does it agree with independent human measurements?")
    b.para("None of the measurements on this page was used to build or calibrate the model. Ex vivo rows compare whole-blood inhibition predicted from plasma concentrations with inhibition measured in blood drawn from volunteers. The tissue rows compare prostanoids at a third-molar surgical site with the model's prediction for the same doses and times. [3, 19, 22]")
    b.table(["Check","Model","Published"],[
        ["Paracetamol 1000 mg, mean COX-2 inhibition over five samples to 5 h",*reading("paracetamol_1000mg_mean_cox2_inhibition_0p25_5h")],
        ["Paracetamol 1000 mg, mean COX-1 inhibition over five samples to 5 h",*reading("paracetamol_1000mg_mean_cox1_inhibition_0p25_5h")],
        ["Paracetamol 1000 mg, mean COX-2 inhibition over eight samples to 24 h",*reading("paracetamol_1000mg_mean_cox2_inhibition_0p25_24h")],
        ["Paracetamol 1000 mg, mean COX-1 inhibition over eight samples to 24 h",*reading("paracetamol_1000mg_mean_cox1_inhibition_0p25_24h")],
        ["Aceclofenac 100 mg, maximal COX-1 inhibition in blood",*reading("aceclofenac_100mg_max_cox1_inhibition_measured")],
        ["Paracetamol 1000 mg, PGE₂ at a dental surgical site relative to placebo",*reading("paracetamol_1000mg_site_pge2_vs_placebo_100_to_180min")]],[.62,.17,.21])
    ext=q["external_curves"]
    b.para(f"The published means are unweighted means over the sampling times, and the model is averaged the same way. At the eight sampling times the prediction differs from the measured mean by {100*ext['paracetamol_cox2_mean_abs_difference']:.0f} percentage points on average for cyclooxygenase-2 and {100*ext['paracetamol_cox1_mean_abs_difference']:.0f} for cyclooxygenase-1. The plasma profile, with a half-life of 2.5 h and the measured area under the curve, follows the measured mean concentrations within {ext['paracetamol_plasma_rmse_um']:.1f} µmol/L (root mean square). The reported terminal half-life of 4.47 h describes a tail of {ext['paracetamol_measured_um_at_24h']:.1f} µmol/L at 24 hours, far below the IC50 values.")
    tissue=q["tissue"]
    b.sub("Tissue prostaglandin E₂")
    b.para(f"From 100 to 180 minutes after third-molar surgery, prostaglandin E₂ in the wound after paracetamol 1000 mg was {100*tissue['observed_site_pge2_ratio']:.0f}% of placebo. The model predicts {100*tissue['model_site_pge2_ratio']:.0f}% with paracetamol at whole-blood potency at the site. The site potency that reproduces the observation exactly is {tissue['implied_paracetamol_site_potency']:.2f} times the whole-blood potency. Rofecoxib left {100*tissue['cox1_share_bound']:.0f}% of placebo, which bounds the cyclooxygenase-1 share of synthesis in that setting and lies above the reference share. The setting is surgery and not pulpitis, and the values were read from a published figure. [22]")
    b.page("Pathway model","Do whole-blood potencies carry over to the tissue?")
    b.para("Two further comparisons test the step from a whole-blood potency to an effect at the site, for drugs other than those in the index trial. Neither was used to build or calibrate the model.")
    nt=q["nsaid_tissue"]
    def tissue_row(label,key):
        r=nt[key]
        implied="outside 0.0001 to 100" if r["implied_site_partition"] is None else f"{r['implied_site_partition']:.2g}"
        return [label,f"{100*r['observed']:.0f}%",f"{100*r['model']:.0f}%",implied]
    b.sub("Celecoxib and ibuprofen at a surgical site")
    b.table(["Product in the wound, 100 to 240 min","Observed","Model","Site partition that fits"],[
        tissue_row("PGE₂ after celecoxib 200 mg twice","celecoxib_pge2_wba"),
        tissue_row("PGE₂ after ibuprofen 600 mg twice","ibuprofen_pge2_wba"),
        tissue_row("Thromboxane B₂ after ibuprofen","ibuprofen_txb2"),
        tissue_row("Thromboxane B₂ after celecoxib","celecoxib_txb2")],[.46,.15,.13,.26])
    b.para(f"Values are percentages of placebo. The model uses published plasma kinetics, whole-blood potencies from the standard assay and its own site partition of {q['parameters']['tissue_partition']:g}, with nothing fitted. Three of the four agree within {100*max(abs(nt[k]['model']-nt[k]['observed']) for k in ['celecoxib_pge2_wba','ibuprofen_pge2_wba','ibuprofen_txb2']):.0f} percentage points, and the partitions that would fit them exactly lie inside the sampled range of 0.1 to 1. The fourth fails: the whole-blood potency of celecoxib for cyclooxygenase-1 predicts a fall in thromboxane B₂ that the wound did not show. [24-27]",8.6)
    pir=q["piroxicam"]
    wba,whma=pir["by_potency"]["wba"],pir["by_potency"]["whma"]
    b.sub("Piroxicam predicted from its whole-blood potency")
    b.para(f"Piroxicam 20 mg peaks near {pir['peak_um']:.1f} µmol/L in plasma. Its whole-blood IC50 for cyclooxygenase-2 is {wba['ic50_cox2_um']:g} µmol/L in the standard assay and {whma['ic50_cox2_um']:g} µmol/L in a modified assay. Predicted from the standard potency, the model leaves a median of {wba['median_error_6h']:.1f} points more pain at 6 hours than the trial observed, and {wba['within_1_at_all_visits']['pathway']} of {one['admissible']} admissible sets are within 1 point at all three visits. With the modified-assay potency the median error is {whma['median_error_6h']:+.1f} points and {whma['within_1_at_all_visits']['pathway']} sets are within 1 point. The standard assay therefore understates the effect of piroxicam in this trial by a wide margin, and the choice of assay moves the prediction more than any model parameter. For the held-out score on later pages, the drive from piroxicam is calibrated to its own 6-hour mean, which needs no potency. [16-18, 24]",8.6)
    b.sub("The measurements behind these comparisons")
    b.fig(out/"qsp_qualification.png",212)
    b.para("Points are published means read from figures and lines are the model. A and B show plasma concentrations, C whole-blood inhibition after paracetamol, and D prostanoids in the wound from 100 minutes after surgery. The gray bars in D span the sampled range of the site partition. [3, 19, 22, 25]",8.3,color=MUTED)

    b.page("Pathway model","Do the candidate mechanisms explain the late response?")
    edge="That exceeds 1, so the ledger values are inadmissible." if q['reference_w_fit']>1 else "That is admissible but close to the limit of 1."
    b.para(f"With every parameter at its ledger value, the two 6-hour means require w = {q['reference_w_fit']:.2f}. {edge} A grid of {found['scan_total']} combinations then crossed four mechanisms that could make the response outlast plasma exposure, with three values of the site partition. {found['scan_admissible']} combinations reproduce both 6-hour means with w between 0 and 1.")
    b.fig(out/"qsp_pathway.png",172)
    hyp=t["qsp_hypotheses"].query("mechanism_present").set_index("hypothesis")
    names=[("site_retention","Drug retained at the site (half-time ≥ 6 h)"),("cox2_feedback","PGE₂ feedback on COX-2 induction (≥ 0.5)"),
           ("slow_sensitization","Slow reversal of sensitization (≥ 6 h)"),("peripheral_paracetamol","Paracetamol inhibits COX at the site"),
           ("shared_resolution_rate","Suppression speeds resolution, one shared rate")]
    b.table(["Candidate mechanism","Admissible sets","Combination error at 24 h","First-day advantage"],[
        [label,f"{hyp.admissible[k]} of {hyp.sets[k]}",f"{hyp.combo_error_24_min[k]:+.2f} to {hyp.combo_error_24_max[k]:+.2f}",
         f"{hyp.day1_advantage_min[k]:+.2f} to {hyp.day1_advantage_max[k]:+.2f}"] for k,label in names],[.43,.17,.22,.18])
    para_close=found["shared_rate_para_error_24_when_combo_within_half_point"]
    piroxicam_close=found["shared_rate_piroxicam_error_24_when_combo_within_half_point"]
    b.para(f"No pathway mechanism predicts the later visits. Across the grid the combination is overpredicted at 24 hours by {found['combo_error_24'][0]:.2f} to {found['combo_error_24'][1]:.2f} points. A shared resolution rate can bring the combination to its 24-hour mean, but where it is within 0.5 points the paracetamol error is {para_close[0]:+.2f} to {para_close[1]:+.2f} and the piroxicam error {piroxicam_close[0]:+.2f} to {piroxicam_close[1]:+.2f} points. Errors are predicted minus observed. Positive advantages favor the combination.")
    b.para(f"Eighteen hours after one combination dose, a whole-blood assay would read {100*marker.blood_cox2_inhibition.iloc[0]:.0f}% cyclooxygenase-2 inhibition in every scenario. Prostaglandin E₂ at the site would be {100*marker.loc['reference','site_pge2_vs_untreated']:.0f}%, {100*marker.loc['tissue_retention_12h','site_pge2_vs_untreated']:.0f}% or {100*marker.loc['cox2_feedback_0p9','site_pge2_vs_untreated']:.0f}% of the untreated level under the ledger, site-retention and feedback scenarios. A late measurement at the site separates mechanisms that a blood assay cannot. [19, 22, 23]",8.3,color=MUTED)

    summary=t["qsp_population_summary"].set_index(["ensemble","criterion"])
    b.page("Pathway model","What plausible parameter sets predict")
    b.para(f"The grid fixes most parameters. To cover their joint uncertainty, {one['sets']:,} parameter sets were drawn by Latin hypercube sampling over the ledger ranges of {one['sampled_parameters']} parameters, and a second {two['sets']:,} also drew a shared resolution rate. Each set was calibrated to the two 6-hour means. These sets are alternative parameterizations for published arm means. Their frequencies describe parameter space and do not estimate how many patients would benefit.")
    b.fig(out/"qsp_population.png",186)
    def cell(ensemble,criterion):
        r=summary.loc[(ensemble,criterion)]
        if not r.sets:
            return "0"
        if r.sets == 1:
            return f"1   (advantage {r.day1_advantage_median:+.2f})"
        return f"{int(r.sets)}   (advantage {r.day1_advantage_median:+.2f}, {r.day1_advantage_min:+.2f} to {r.day1_advantage_max:+.2f})"
    b.table(["Parameter sets that","Pathway only","With shared resolution rate"],[
        [label,cell("pathway",key),cell("pathway_with_resolution",key)] for key,label in
        [("admissible","reproduce both 6-hour means with w from 0 to 1"),("combination_within_1","also fit the combination within 1 point at 12 and 24 h"),
         ("all_arms_within_1","also fit all three arms within 1 point"),("all_arms_within_0p5","also fit all three arms within 0.5 points")]],[.36,.32,.32])
    gsa=t["qsp_global_sensitivity"].query("ensemble=='pathway'")
    def leaders(output,count=3):
        z=gsa[gsa.output==output].sort_values("rank_within_output").head(count)
        return join_words(f"{PARAMETER_LABELS[r.parameter].lower().replace('cox','COX').replace('pge','PGE').replace('ic50','IC50').replace('oh-','OH-').replace('hill','Hill')} ({r.prcc:+.2f})" for r in z.itertuples())
    b.para(f"The table gives counts, with the median and range of the first-day advantage in brackets. Pathway mechanisms alone leave {one['all_arms_within_1']} of {one['sets']:,} sets within 1 point of all six held-out means. With a shared resolution rate {two['all_arms_within_1']} sets are within 1 point and {two['all_arms_within_0p5']} within 0.5 points, and {two['best_fit_positive']} of those {two['all_arms_within_1']} favor the combination (range {two['best_fit_day1_advantage'][0]:+.2f} to {two['best_fit_day1_advantage'][1]:+.2f} points). Published arm means have standard errors near 0.1 to 0.2 points, so a 1-point tolerance is lenient.")
    b.para(f"Partial rank correlations show which unknowns matter. The fitted fraction w depends most on {leaders('w_fit')}. Among admissible sets, the first-day advantage depends most on {leaders('day1_advantage')}. These quantities are measurable and none was measured in the index trial. The sampling ranges, the tolerance and the resolution process were chosen after the 24-hour means were known.",8.3,color=MUTED)

    r1,r2=q["robustness"]["pathway"],q["robustness"]["pathway_with_resolution"]
    robust=t["qsp_robustness"].query("analysis!='further_sample'").set_index(["analysis","ensemble"])
    b.page("Pathway model","Do the conclusions hold?")
    b.para(f"Seven checks repeat the count of plausible parameter sets. Each row gives, without and with a shared resolution rate, the sets that fit all six held-out means within 1 point and within 0.5 points. The first sample of {one['sets']:,} sets is the reference.")
    def cells(key):
        out=[]
        for ensemble in ["pathway","pathway_with_resolution"]:
            r=robust.loc[(key,ensemble)]
            out.append(f"{int(r.all_arms_within_1)} and {int(r.all_arms_within_0p5)} of {int(r.admissible):,} admissible")
        return out
    b.table(["Check","Pathway only: within 1 and 0.5 points","Shared rate: within 1 and 0.5 points"],[
        [label,*cells(key)] for key,label in [("reference_sample","Reference sample"),
        ("pooled_samples",f"Five samples pooled ({r1['pooled_sets']:,} sets each)"),("arm_means_resampled","Published arm means resampled"),
        ("kang2008_summary_curves","Plasma curves drawn from the summary statistics of a second cohort"),
        ("mechanistic_metabolite_kinetics","Formation-and-elimination kinetics fitted to that cohort"),
        ("kinetics_fitted_to_measured_curves","Formation-and-elimination kinetics fitted to the measured curves"),
        ("second_reading_of_plasma_curves","Second reading of the measured curves"),
        ("paracetamol_two_phase","Paracetamol with a slow second phase")]],[.38,.31,.31])
    kin,drawn=r2["structures"]["mechanistic_metabolite_kinetics"],r2["structures"]["kang2008_summary_curves"]
    medians=[v for v in [r2['pooled_within_1_median_advantage'],two['best_fit_day1_advantage_median'],*[part['within_1_median_advantage'] for part in r2['structures'].values()]] if v is not None]
    b.para(f"No check produces a set within 0.5 points. With a shared rate, the sets within 1 point favor the combination in {r2['pooled_within_1_favoring_combination']} of {r2['pooled_within_1']} pooled sets, {r2['resampled_within_1_favoring_combination']} of {r2['resampled_within_1']} with resampled arm means, {drawn['within_1_favoring_combination']} of {drawn['within_1']} with the summary curves and {kin['within_1_favoring_combination']} of {kin['within_1']} with kinetics fitted to that cohort. Their median first-day advantage ranges from {min(medians):+.2f} to {max(medians):+.2f} points.")
    b.sub("Samples and arm means")
    b.para(f"Across the reference and {r1['samples']-1} further samples, admissible sets numbered {r1['admissible_across_samples'][0]} to {r1['admissible_across_samples'][1]} without a resolution rate and {r2['admissible_across_samples'][0]} to {r2['admissible_across_samples'][1]} with one. The published arm means are themselves uncertain, so every set was also calibrated and scored against its own draw of the arm means, with normal errors and a correlation of 0.5 between the visit means of an arm.")
    b.sub("Plasma curves")
    source=t["plasma_source_checks"].set_index("species")
    structure=t["qsp_structure_checks"].set_index(["structure","model"])
    fit=t["metabolite_pk_fit"]
    used=fit[fit.used_in_fit]
    b.para(f"The reference uses mean plasma curves measured to 48 hours, in which diclofenac is {source.curve_um_at_12h['diclofenac']:.3f} µmol/L at 12 hours and {source.curve_um_at_24h['diclofenac']:.3f} µmol/L at 24 hours, close to its cyclooxygenase-2 IC50 of 0.024 µmol/L. Curves drawn through the peak, time of peak and half-life reported for a second cohort have no such tail and give {source.summary_curve_um_at_12h['diclofenac']:.4f} µmol/L at 12 hours. With those curves the reference parameter values need w = {structure.w_fit[('kang2008_summary_curves','pathway_reference_values')]:.2f} against {q['reference_w_fit']:.2f}, and fewer sets come within 1 point. A formation-and-elimination model fitted to the second cohort reproduces its {len(used)} summary values within {100*used.relative_error.abs().max():.0f}% and gives w = {structure.w_fit[('mechanistic_metabolite_kinetics','pathway_reference_values')]:.2f}. The slow tail of diclofenac therefore matters for the fit at 6 hours but does not explain the late response. [2, 3]")
    dig=t["digitization_checks"].set_index("column")
    mk=q["measured_kinetics"]
    b.para(f"Read a second time by image analysis, the measured diclofenac curve differs by at most {dig.max_absolute_difference['diclofenac_um']:.3f} µmol/L and the 4′-hydroxydiclofenac curve by at most {dig.max_absolute_difference['hydroxydiclofenac_um']:.3f} µmol/L. Formation-and-elimination kinetics fitted to the measured curves reproduce diclofenac within {100*mk['diclofenac_rmse_over_peak']:.0f}% of its peak (root mean square). Neither changes the counts materially.")

    b.page("Reduced model","When effect follows concurrent exposure")
    b.para("With its added processes switched off, the pathway model becomes the two-parameter exposure-response model on this page.",8.4,6,color=MUTED)
    b.sub("Paracetamol and background pain")
    b.para(f"An oral depot feeds a linear central compartment and an effect site. Reference absorption and equilibration rates are 2.4/h and 1.3/h. The elimination half-life is 2.5 h, which fits the mean concentration curve measured after 1000 mg. A Hill response with maximum 0.60 and slope 1 links the effect site to fractional pain attenuation E. Calibration to the 6-hour paracetamol arm gives a single-dose 650 mg peak/EC50 ratio of {s['peak_over_ec50_fit']:.2f}. Reported placebo means supply the background H(t) at each visit, with linear interpolation. Calibration accounts for each arm’s baseline mean. [1, 4]")
    b.sub("Aceclofenac, metabolites and turnover")
    b.para("Diclofenac and 4′-hydroxydiclofenac provide the active input and follow mean plasma curves measured to 48 hours after 100 mg. Dose profiles superpose. Parent aceclofenac and 4′-hydroxyaceclofenac only describe exposure. The table gives the summary statistics of a second cohort, from which curves were drawn as a check: a linear rise to the peak followed by exponential decline at the terminal half-life. [2, 3]")
    pk=t["pk_checks"]
    names=["Aceclofenac","4′-OH aceclofenac","Diclofenac","4′-OH diclofenac"]
    b.table(["Species","Peak (µg/mL)","Tmax / half-life (h)","AUC reported / modeled*"],[
        [n,f"{r.cmax_ug_ml:g}",f"{r.tmax_h:g} / {r.terminal_half_h:g}",f"{r.auc_t_ug_h_ml:g} / {r.model_auc_0_24:.2f}"] for n,r in zip(names,pk.itertuples())],[.28,.2,.24,.28])
    b.para(f"*µg·h/mL, for the curves drawn from this cohort. Reported AUC ends at the last measurable sample, and simulated AUC ends at 24 h. In the measured cohort the mean of individual diclofenac peaks was {s['external_diclofenac_peak_observed_um']:.2f} µmol/L and the mean curve used here peaks at {s['model_diclofenac_peak_um']:.3f} µmol/L. Neither measures effect-site exposure. [2, 3]",8,8,color=MUTED)
    b.para("In assay-equivalent molar units, the reference drive is 0.30 × (diclofenac + 0.10 × hydroxydiclofenac) / 0.024. The bridge 0.30 and relative potency 0.10 are assumed. The denominator is an assay IC50 in µmol/L. One first-order turnover state S follows drive/(1 + drive) with a 2-hour half-time. The observational link is VAS = H × (1 − E) × (1 − wS). The latent fraction w represents NSAID-sensitive input. [3]")
    b.sub("What the fitted fraction identifies")
    viable=t["identifiability"].query("fit_in_unit_interval")
    b.para(f"The reference hour-6 fit implies w = {s['w_fit_raw']:.2f}. Across {len(viable)} admissible structural fits at that visit, w ranges from {viable.w_implied.min():.2f} to {viable.w_implied.max():.2f}. Positive, zero and negative interaction coefficients also reproduce the identical 6-hour combination mean when w changes. Individual responder status and synergy remain unidentified.")
    b.para("Delayed alternatives add a recovery factor exp(−λ ∫Z dt), where Z follows S with a 3, 6, 12 or 24 h half-time. The 6- and 12-hour means estimate w and λ, constrained to [0,1] and [0,1]/h. "+limit_note.strip()+" These post hoc alternatives use additional fit information. The 24-hour score motivated the investigation and cannot independently validate the mechanism.",8.4,6,color=MUTED)
    b.para(f"The transient model also overpredicts the paracetamol arm at 24 hours, by {para24.error_model_minus_observed:.2f} points, and the alternatives above leave the repeated-dose comparator transient. A comparator-symmetric check fits an analogous factor driven by E to the paracetamol arm and applies it to paracetamol in every regimen. The first-day advantage of 325/100 mg every 12 h is then {early.min():+.2f} to {early.max():+.2f} with the comparator fitted at 6 and 12 hours, and {through24.min():+.2f} to {through24.max():+.2f} when its 24-hour mean is also fitted.",8.4,color=MUTED)

    sign_note=("The dosing conclusion changes sign." if transient.repeated_day1_advantage*slow.repeated_day1_advantage.min()<0
               else "Both structures favor the combination, one by a negligible amount and the other by most of a point.")
    b.page("Reduced model","The dosing conclusion depends on the response structure")
    b.para(f"After matching the 6-hour active-arm means, the reduced model predicted {transient.predicted_24:.2f}/10 for the combination at 24 hours against a published {transient.observed_24:.2f}/10, and {para24.model:.2f}/10 for paracetamol alone against {para24.observed:.2f}/10. The first-day simulated advantage of 325/100 mg every 12 h over 650 mg every 8 h was {transient.repeated_day1_advantage:+.2f} with this transient effect and {slow.repeated_day1_advantage.min():+.2f} to {slow.repeated_day1_advantage.max():+.2f} across four delayed alternatives. {sign_note}")
    b.fig(out/"response_structure.png",178)
    b.para("Each delayed model uses a second response process fitted after observing the failure of the transient model. The range spans four assumed delay half-times. It is a structural sensitivity analysis. Positive values favor the combination."+limit_note+f" Giving the paracetamol comparator a delayed recovery fitted to its own arm leaves an advantage of {through24.min():+.2f} to {early.max():+.2f}.",8.1,11,color=MUTED)
    b.para("These empirical recovery factors are fitted to each arm separately. The pathway model asks the same question with one mechanism shared by all three drugs, and its shared resolution rate is their pathway-driven counterpart.")

    b.page("Reduced model","How much inflammatory pain would be needed?")
    b.para("These thresholds use the reduced model, in which effect follows concurrent exposure. For each regimen, the model solves for the fraction w of baseline pain that must be NSAID-sensitive for the first-day mean pain to match or improve on paracetamol 650 mg every eight hours. The thresholds depend on assumed tissue activity and on the course of untreated pain.")
    b.fig(out/"phenotype_thresholds.png",195)
    b.table(["Modeled regimen","Aceclofenac / day","Parity","Gain of 0.5","Gain of 1.0"],[
        [name,mg,*[pct(threshold.loc[key,v]) for v in [0.,.5,1.]]] for key,name,mg in
        [("C325","325/100 mg every 12 h","200 mg"),("C350","350/100 mg every 12 h","200 mg"),("C350q8","350/100 mg every 8 h*","300 mg"),("one_switch","One 325/100 mg, then P650","100 mg")]], [.32,.2,.15,.165,.165])
    b.para("*Above-label simulation. The 350 mg strengths are hypothetical. Unreached means the reference transient model cannot attain the stated gain even at w = 1. The 0.5- and 1.0-point average differences are planning targets. Patient-important within-person changes depend on the starting pain level and the anchor. [12–14]",8.1,9,color=MUTED)
    g=t["threshold_sensitivity"].query("regimen=='C325'")
    b.sub("What changes under other assumptions")
    b.para(f"For 325/100 mg twice daily, {g.w_for_parity.notna().sum():,} of {len(g):,} prespecified grid combinations permit parity. Among these, w ranges from {g.w_for_parity.min():.2f} to {g.w_for_parity.max():.2f}. Other configurations fail to reach parity even at w = 1. These counts describe parameter choices. Their frequencies do not estimate the proportion of patients who benefit.")
    b.para("The grid varies paracetamol half-life, Emax, Hill slope, plasma-to-tissue scaling, hydroxymetabolite potency, turnover speed, placebo recovery and serial versus capped additive action. A separate simulation samples uncertainty in the published arm means under three within-person correlations. The source data contain no individual biomarker-to-response pairs.")
    b.para("The earlier constant-background model reported the level of extra suppression needed after accounting for the paracetamol dose deficit. Its four numerical thresholds were reproduced. The present w is a different quantity because it precedes time-varying pathway suppression S.",8.2,color=MUTED)

    b.page("Reduced model","Can a shorter NSAID course retain relief?")
    b.para(f"{count_word(len(x.regs)).capitalize()} schedules were simulated. The table compares total exposure and the modeled 72-hour mean pain difference against paracetamol 650 mg every 8 h. The sign depends on the assumed phenotype. Background pain beyond 24 h declines with an assumed 24-hour half-life.")
    pf=t["pareto_frontier"]
    p50=pf.query("w==.5").set_index("regimen")
    p75=pf.query("w==.75").set_index("regimen")
    labels=[("P650","650 mg paracetamol every 8 h"),("one_switch","One combo dose, then P650 at 8 h"),
            ("day1_switch","Combo for 24 h, then P650"),("day2_switch","Combo for 48 h, then P650"),
            ("C325","325/100 mg every 12 h throughout"),("day1_stop_ace","P325 every 12 h, aceclofenac day 1 only")]
    b.table(["Strategy over 72 h","Para. total (mg)","Ace. total (mg)","Gain at w=.50","Gain at w=.75"],
        [[label,int(p50.loc[k,"paracetamol_mg"]),int(p50.loc[k,"aceclofenac_mg"]),f"{p50.loc[k,'advantage_vs_P650']:+.2f}",
          f"{p75.loc[k,'advantage_vs_P650']:+.2f}"] for k,label in labels],[.36,.16,.16,.16,.16])
    b.para("Combo denotes 325/100 mg every 12 h while active. P650 denotes 650 mg paracetamol every 8 h. A switch changes both paracetamol dose and interval. The final row retains paracetamol 325 mg every 12 h to isolate NSAID withdrawal.",8.1,10,color=MUTED)
    b.sub("Interpreting the trade-off")
    b.para(f"With w = 0.50, one initial combination dose uses 100 mg aceclofenac over 72 h and gives a modeled mean advantage of {p50.loc['one_switch','advantage_vs_P650']:.2f}/10. Restricting the twice-daily combination to day 1 uses 200 mg, compared with 600 mg over three days. The table shows how much the additional paracetamol contributes after a switch. Such small differences and the failed late pain predictions preclude selecting a clinical schedule.")
    b.para("The Pareto analysis minimizes cumulative aceclofenac dose and modeled pain across eligible strategies. A schedule is dominated when another gives equal or lower values on both axes and a strictly lower value on one. The results file lists every competitor. Additional simulations hold background pain constant after day 1 or use healing half-lives of 12 and 48 h. This is an exposure-efficiency calculation. Estimating net clinical benefit would require a comparative harm model.")
    b.sub("Available repeated-dose efficacy and safety evidence")
    b.para("SAFE-2 randomized 600 Indian patients with mixed acute pain. Of 150 allocated to 325/100 mg twice daily, 22 had a dental extraction and 14 had other dental pain. Day-7 pain fell by 3.47 points (SD 1.30) within the combination arm. Its active comparators, mixed conditions and late visits prevent direct validation of the first-day endodontic contrast. [8]")
    b.para("SAFE-2 reports 21 treatment-emergent events in this arm. Table 2 assigns three abnormal renal-function and five elevated liver-enzyme events to the combination. The narrative disagrees on some categories. Neither event counts nor cumulative dose specify an individual’s short-course risk. [8, 12]",8.3,color=MUTED)

    b.page("External evidence","Can paracetamol exposure predict rescue use?")
    rr=t["rescue_models"].iloc[0]
    b.para(f"A targeted aggregate-data model used {rr.participants:,} participants in {count_word(rr.arms)} conventional-paracetamol or placebo arms from {count_word(rr.studies)} independent single-dose third-molar extraction trials. Individual study intercepts represent differences in baseline rescue frequency. A shared slope links the log odds of rescue by 6 h to the first six hours of simulated paracetamol effect, scaled to the 650 mg dose. [5–7]")
    b.fig(out/"external_rescue.png",172)
    dll=t["rescue_models"].iloc[1]
    worst=t["rescue_arm_checks"].query("dose_mg>0").conditional_error.abs().max()
    b.table(["Dose–response model","650 mg vs placebo odds ratio*","Residual deviance (df)","Lack-of-fit P"],[
        [label,f"{row.odds_ratio_650_vs_placebo:.2f} ({row.ci_low:.2f}–{row.ci_high:.2f})",f"{row.deviance:.2f} ({row.df})",f"{row.lack_of_fit_p:.4f}"]
        for label,row in [("Dose scaled by modeled effect",rr),("Linear dose on log odds",dll)]],[.28,.3,.23,.19])
    b.para(f"*Model-based 95% intervals assume a common slope. Withheld-study predictions borrow only its placebo rate. The largest absolute active-arm error was {100*worst:.0f} percentage points. The effect-scaled model underestimates dose dependence in some settings. Different rescue rules and populations can also contribute. [5–7]",8.2,10,color=MUTED)
    b.sub("Where the clinical signal transfers")
    b.para("In a placebo-controlled third-molar study of 217 participants, a single 150 mg dose of aceclofenac failed to separate from placebo, while ibuprofen did. In a separate premedication endodontic trial, 32% of patients given immediate-release aceclofenac 100 mg used rescue, compared with 8% given 200 mg controlled release. Dose, formulation, timing and rescue window differ. [9, 10]")
    b.para("In an open randomized osteoarthritis-flare study of 199 patients, adding paracetamol 500 mg to twice-daily aceclofenac improved first-dose pain reduction by 0.31 to 0.51 points across 0.5–4 h. The end-of-treatment outcomes were similar. A review of six acute musculoskeletal-injury trials (1,254 participants) found no clinically important overall advantage for combination oral analgesia. Neither source identifies an endodontic NSAID-responsive patient. [11, 15]")
    b.para("The rescue model supports a paracetamol dose effect in dental extraction and detects poor transport of the fitted paracetamol curve. The evidence set lacks an independent repeated-dose endodontic trial with both target regimens, so the combination’s rescue odds and between-study heterogeneity remain unestimated.",8.3,color=MUTED)

    b.page("Clinical translation","The experiment that would distinguish the mechanisms")
    b.para("The unresolved question is whether a short pulse of prostaglandin inhibition accelerates clinical recovery after endodontic instrumentation. The pathway model shows that inhibition kinetics alone do not produce the late response. A prolonged response could also arise from the dental procedure, rescue use or differences in reporting. The present analysis defines observations that distinguish these explanations.")
    sample=t["design_time_points"].set_index("time_h")
    b.table(["Measurement after first dose","What it resolves"],[
        ["Before and immediately after instrumentation","Separate procedural relief and local anesthesia from the preoperative pain score. Record anesthetic and procedural details."],
        ["Hours 2, 4 and 6","Collect pain, paracetamol and aceclofenac/metabolite concentrations. Add a prespecified PGE₂ measure at the inflamed site and an ex-vivo COX measure in blood, each with a defined matrix and collection time."],
        ["Predose hour 12, and hours 18 and 24",f"Track late pain and repeat the PGE₂ measure at the site. By 18 h a whole-blood assay reads the same under every mechanism, and the two reduced single-dose models differ by {sample.loc[18,'separation_transient_minus_6h_delay']:.2f} VAS points."],
        ["Through hours 48 and 72","Capture every scheduled and rescue dose, reasons for discontinuation, serial pain and adverse events. Record relevant baseline GI, renal and cardiovascular risks."]],[.32,.68])
    size=t["design_sample_size"].query("power==.9").set_index(["sd_source","sd_time_weighted_vas","difference_or_margin_vas"]).n_per_arm
    implied=t["design_sample_size"].query("sd_source=='published_dispersions'").sd_time_weighted_vas.iloc[0]
    size_note=(f" With a between-patient SD of 2.0 for time-weighted pain, 90% power needs {size.loc[('planning_scenario',2.,.5)]} analyzable patients per arm"
               f" for a 0.5-point difference or margin and {size.loc[('planning_scenario',2.,1.)]} for 1.0 point. The published dispersions imply an SD of {implied:.2f}"
               f" and {size.loc[('published_dispersions',implied,.5)]} per arm, which is likely optimistic.")
    b.sub("Comparative question and estimand")
    b.para("A prospective blinded parallel comparison can test 325/100 mg every 12 h against immediate-release paracetamol 650 mg every 8 h with matching placebo administrations. Standardize rescue and retain all randomized patients. Evaluate 0–24 h time-weighted pain under the assigned regimen with rescue available. Collect post-rescue pain, time to rescue, agent and amount; assess a rescue-penalized sensitivity estimand. Prespecify the target between-arm difference with clinicians and patients."+size_note)
    b.sub("Component contribution and phenotype")
    b.para("A 2 × 2 factorial using fixed, matched component doses plus the 650 mg benchmark can estimate a prespecified interaction. The factorial cells are placebo, paracetamol 325 mg alone, aceclofenac 100 mg alone, and the combination, with matched intervals and prompt rescue if ethically feasible. Test a pretreatment inflammatory marker by treatment interaction as a continuous variable. Any threshold and dose-selection rule require an independent cohort.")
    b.sub("Duration and validation")
    b.para("If 24-hour control is adequate, a second randomization can compare stopping versus continuing aceclofenac while holding paracetamol and rescue rules constant. Prespecify eligibility at the second randomization. Reserve one site or a later cohort for evaluation of pain trajectories and rescue calibration. Kidney, gastrointestinal and cardiovascular outcomes need adequate follow-up and a suitable comparison group.")
    b.para("All data in this report are published aggregates. The model predicts several different regimens that human studies have yet to compare in this setting. The 300 mg/day counterfactual is outside the reviewed aceclofenac dose. [12, 13]",8.3,color=MUTED)

    b.page("Sources","Evidence and reproducibility")
    b.para("The evidence searches on 7 and 8 December 2026 were targeted. The project includes the extraction tables, a source ledger with study roles and exact locations, runnable Python, all simulated profiles, competing model results and numerical checks. The studies below are linked to the corresponding paper, registry or product information.",8.9,10)
    refs=[
        ("1","Solete &amp; Ramesh (2021). Single-dose endodontic pain trial. Bioinformation.","https://doi.org/10.6026/97320630017313"),
        ("2","Kang &amp; Kim (2008). Aceclofenac and three plasma metabolites. J Pharm Biomed Anal.","https://doi.org/10.1016/j.jpba.2007.11.009"),
        ("3","Hinz et al. (2003). Aceclofenac metabolism and COX inhibition. Clin Pharmacol Ther.","https://doi.org/10.1016/S0009-9236(03)00167-X"),
        ("4","Shinoda et al. (2007). Paracetamol PK/PD in chronic pain. Biol Pharm Bull.","https://doi.org/10.1248/bpb.30.157"),
        ("5","Qi et al. (2012). Dental pain after surgery. ClinicalTrials.gov NCT01115673, posted results.","https://clinicaltrials.gov/study/NCT01115673?tab=results"),
        ("6","Yue et al. (2013). Two dental extraction trials. Study II and sponsor report A4000685.","https://pubmed.ncbi.nlm.nih.gov/23972577/"),
        ("7","Lyngstad et al. (2021). Single-dose postoperative pain study. Eur J Clin Pharmacol.","https://doi.org/10.1007/s00228-021-03231-9"),
        ("8","Patil et al. (2024). SAFE-2 acute-pain randomized study. Cureus.","https://doi.org/10.7759/cureus.58859"),
        ("9","Seymour et al. (1998). Aceclofenac after third-molar surgery. Br J Oral Maxillofac Surg.","https://doi.org/10.1016/S0266-4356(98)90650-7"),
        ("10","Sundaramurthy et al. (2023). Immediate- and controlled-release aceclofenac before instrumentation. Eur Endod J.","https://doi.org/10.14744/eej.2022.40469"),
        ("11","Pareek et al. (2009). Combination versus aceclofenac in osteoarthritis flare. Expert Opin Pharmacother.","https://doi.org/10.1517/14656560902781931"),
        ("12","Abbott (2024). Maxofen New Indian prescribing information, sections 2 and 4.2.","https://www.abbottsmartpack.in/wp-content/uploads/2024/09/Maxofen-New_PI.pdf"),
        ("13","Almirall. Preservex 100 mg UK summary of product characteristics, section 4.2.","https://www.medicines.org.uk/emc/product/6578/smpc"),
        ("14","Olsen et al. (2017). Minimum clinically important difference in acute pain. BMC Medicine.","https://doi.org/10.1186/s12916-016-0775-3"),
        ("15","Scott et al. (2021). Paracetamol versus combination analgesia for acute musculoskeletal injury. Emerg Med Australas.","https://doi.org/10.1111/1742-6723.13596"),
        ("16","Ishizaki et al. (1979). Pharmacokinetics of piroxicam in man. J Pharmacokinet Biopharm.","https://doi.org/10.1007/BF01062535"),
        ("17","Hobbs (1983). Pharmacokinetics of piroxicam in man. Eur J Rheumatol Inflamm.","https://pubmed.ncbi.nlm.nih.gov/6861813/"),
        ("18","Verbeeck et al. (1986). Clinical pharmacokinetics of piroxicam. J Rheumatol.","https://pubmed.ncbi.nlm.nih.gov/3490574/"),
        ("19","Hinz et al. (2008). Paracetamol and cyclooxygenase inhibition in man. FASEB J.","https://doi.org/10.1096/fj.07-8506com"),
        ("20","Forrest et al. (1982). Clinical pharmacokinetics of paracetamol. Clin Pharmacokinet.","https://doi.org/10.2165/00003088-198207020-00001"),
        ("21","Fowler et al. (1983). Diclofenac in plasma and synovial fluid. Eur J Clin Pharmacol.","https://doi.org/10.1007/BF01037953"),
        ("22","Lee et al. (2007). Paracetamol and prostaglandin E₂ at a dental surgical site. Pain.","https://doi.org/10.1016/j.pain.2006.10.020"),
        ("23","Díaz-Muñoz et al. (2012). Prostaglandin E₂ feedback on cyclooxygenase-2. Biochem J.","https://doi.org/10.1042/BJ20111052"),
        ("24","Warner et al. (1999). Whole-blood potencies of nonsteroid drugs. Proc Natl Acad Sci U S A.","https://doi.org/10.1073/pnas.96.13.7563"),
        ("25","Khan et al. (2002). Celecoxib and ibuprofen at a dental surgical site. Clin Pharmacol Ther.","https://doi.org/10.1067/mcp.2002.125560"),
        ("26","FDA prescribing information for celecoxib capsules and for ibuprofen tablets.","https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid=2d6675e4-5859-4be2-8037-a20ce9f707aa"),
        ("27","Källström et al. (1988). Bioavailability of three preparations of ibuprofen 600 mg. J Int Med Res.","https://doi.org/10.1177/030006058801600105")]
    for num,desc,url in refs:
        b.para(f'<b>[{num}]</b>  <link href="{url}" color="{TEAL}">{desc}</link>',8.2,4)
    b.sub("Reproduce the analysis")
    b.para(f"Run <b>python run_analysis.py</b> from the project directory. Inputs and outputs use relative paths. The default integration step is 0.05 h. All {len(s['checks'])} numerical checks passed, including the half-step comparison and the four original parity values. Each run records input hashes, software versions and the seed for the arm-mean sampling analysis.",8.5,5)
    b.para("A positive VAS advantage always means lower modeled or observed pain with the combination. Zero marks parity. A blank threshold indicates that a goal cannot be reached in the specified scenario.",8.1,color=MUTED)
    b.finish()
