"""Numerical rows for the ten manuscript and supplement tables."""
from pathlib import Path
import pandas as pd
from .paths import PUBLISHED

CODES=dict(zip(["GRID_H2","GRID_PV_H2","OFFGRID_PV_BESS_H2","OFFGRID_PV_WT_BESS_H2","OFFGRID_PV_BESS_DG_H2","OFFGRID_PV_WT_BESS_DG_H2"],["$G_1$","$G_2$","$O_1$","$O_2$","$O_3$","$O_4$"]))
NAMES=dict(zip(CODES,["Grid","Grid+PV","PV+BESS","PV+WT+BESS","PV+BESS+DG","PV+WT+BESS+DG"]))
def fmt(x,n=2):return "--" if pd.isna(x) else f"{x:.{n}f}"
def code(x):return "--" if pd.isna(x) else CODES[x]
def row(*cells):return " & ".join(map(str,cells))+r" \\"
def chg(x):return r"\chg{"+str(x)+"}"
def rows(data):
    rd=lambda n:pd.read_csv(Path(data)/(n+".csv"))
    b=rd("baseline_architecture_summary").set_index("architecture").loc[list(CODES)].reset_index()
    h=rd("hbed_summary");a=rd("all_scenarios_summary")
    hh=h[h.gecc_usd_per_km.eq(25000)].set_index("condition")
    base=hh.loc["BASE"]
    result={}
    out=[]; sizes=[]
    for r in b.itertuples():
        name=NAMES[r.architecture]+" ("+CODES[r.architecture]+")"
        if r.architecture in (base.grid_architecture,base.offgrid_architecture):name=r"\textbf{"+name+"}"
        out.append(row(name,*[chg(x) for x in [fmt(r.real_annual_cost_usd/1000,1),fmt(r.lcoh_usd_per_kg),fmt(r.co2_kg/1000,1),str(int(r.loss_of_hydrogen_supply_hours)),"%.3f"%(r.unmet_h2_fraction*100),"Yes" if r.feasible else "No"]]))
        sizes.append(row(code(r.architecture),*[fmt(getattr(r,f),1) for f in ("tank_kg","electrolyzer_kw","pv_kwp","wind_kw","batt_kwh","diesel_kw")]))
    result["baseline"]=out;result["sizes"]=sizes
    result["hbed"]=[row(int(r.gecc_usd_per_km/1000),fmt(r.slope_usd_per_km_year,1),fmt(r.hbed_km),"--" if pd.isna(r.hbed_km) else ("Linear extrapolation" if r.hbed_km>100 else "Within 0--100 km")) for r in h[h.group.eq("baseline")].sort_values("gecc_usd_per_km").itertuples()]
    cons=[("BASE",r"Baseline (10 h; 1\%)"),("ECONOMIC_ONLY","LOHS unconstrained"),("LOHS_5H",r"LOHS $\leq$ 5 h"),("LOHS_25H",r"LOHS $\leq$ 25 h"),("LOHS_50H",r"LOHS $\leq$ 50 h"),("UNMET_0.01PCT",r"Unmet $\leq$ 0.01\%"),("UNMET_0.1PCT",r"Unmet $\leq$ 0.1\%")]+[(f"CO2CAP_{i}",f"CO$_2$ ceiling {i}") for i in (0,5,10,20)]
    result["constraints"]=[row(label,code(hh.loc[c].grid_architecture),code(hh.loc[c].offgrid_architecture),fmt(hh.loc[c].grid_cost_zero_usd/1000,1),fmt(hh.loc[c].offgrid_cost_usd/1000,1),fmt(hh.loc[c].hbed_km)) for c,label in cons]
    result["outages"]=[]
    for hour in (5,10,25,50):
        for pattern in ("DISPERSED","BLOCK"):
            c=f"OUTAGE_{hour}H_{pattern}";r=a[(a.condition==c)&(a.architecture=="GRID_PV_H2")].iloc[0];q=hh.loc[c]
            result["outages"].append(row(hour,pattern.title(),int(r.loss_of_hydrogen_supply_hours),fmt(r.unmet_h2_fraction*100,3),fmt(q.hbed_km),"Yes" if q.grid_feasible_count>0 else "No"))
    result["pressure"]=[]
    for pressure in (350,700):
        for efficiency in (50,70):
            c=f"REFUEL_{pressure}BAR_ETA{efficiency}";r=a[(a.condition==c)&(a.architecture=="GRID_PV_H2")].iloc[0];q=hh.loc[c]
            result["pressure"].append(row(f"{pressure} / {int(r.case_storage_pressure_bar)} / {efficiency}",fmt(r.case_compression_kwh_per_kg,3),fmt(r.case_aux_kwh_per_kg,1),fmt(r.lcoh_usd_per_kg),fmt(a[(a.condition==c)&(a.architecture=="OFFGRID_PV_WT_BESS_DG_H2")].iloc[0].lcoh_usd_per_kg),fmt(q.hbed_km)))
    conn=[("FIXED_50K",r"Fixed 50 k\$"),("FIXED_100K",r"Fixed 100 k\$"),("FIXED_250K",r"Fixed 250 k\$"),("TRANSFORMER_100",r"Transformer 100 \$/kVA"),("TRANSFORMER_250",r"Transformer 250 \$/kVA"),("LOSS_2PCT",r"Import loss 2\%"),("LOSS_5PCT",r"Import loss 5\%"),("LOSS_10PCT",r"Import loss 10\%"),("CONNECTION_COMBINED","Combined")]
    result["connection"]=[row(label,fmt(hh.loc[c].grid_cost_zero_usd/1000,1),fmt(hh.loc[c].hbed_km),fmt(hh.loc[c].hbed_km-base.hbed_km)) for c,label in conn]
    q=rd("distance_loss_hbed_brackets")
    result["loss_brackets"]=[]
    for loss,group in q.groupby("loss_per_km",sort=True):
        vals=["--" if pd.isna(r.lower_km) or pd.isna(r.upper_km) else f"{int(r.lower_km)}--{int(r.upper_km)}" for r in group.sort_values("gecc_usd_per_km").itertuples()]
        result["loss_brackets"].append(row(fmt(loss*100),*vals))
    q=rd("matched_budget_benchmark_summary")
    result["benchmark"]=[row(code(r.architecture),r.algorithm.upper(),r.population,fmt(r.min/1000),fmt(r.mean/1000),fmt(r.std/1000),fmt(r.mean_runtime_s)) for r in q.itertuples()]
    ia=rd("independent_seed_hbed_summary").set_index("gecc_usd_per_km");wa=rd("warm_seed_hbed_summary").set_index("gecc_usd_per_km")
    result["seeds"]=[]
    for gecc in sorted(ia.index):
        x,y=ia.loc[gecc],wa.loc[gecc]
        result["seeds"].append(row(int(gecc/1000),fmt(x.min_km)+"--"+fmt(x.max_km),fmt(x.std_km,3),fmt(y["min"],3)+"--"+fmt(y["max"],3),fmt(y["std"],3)))
    return result

def export(data,dest,check=False,fresh=False):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    r=rows(data)
    for name,lines in r.items():
        template=(PUBLISHED/"tables"/(name+".tex")).read_text(encoding="utf-8")
        pre,rest=template.split("\\midrule\n",1);old,post=rest.split("\\bottomrule",1)
        new="\n".join(lines)+"\n"
        if check and old!=new:
            import difflib
            raise AssertionError(f"{name} archive rows do not match:\n"+"".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True))))
        content=pre+"\\midrule\n"+new+"\\bottomrule"+post
        if fresh:
            # Keep no archival claims about feasibility or selected design in a
            # newly computed table. A fresh report is not the published paper.
            content=content.replace("All six selected baseline candidates satisfy the stated feasibility limits. ","")
            content=content.replace("All listed candidates are feasible under the common baseline constraints; $O_1$ requires substantially more battery capacity than the other architectures.","Feasibility and capacities correspond to the new run; see the baseline result table.")
            content=content.replace("All trials found feasible candidates under the common two-design initialization policy.","Check feasibility_rate in the new benchmark summary before interpreting means.")
        (dest/(name+".tex")).write_text(content,encoding="utf-8")
    return len(r)
