#!/usr/bin/env python3
"""Reviewer revision v6. Default: full six-architecture baseline only.
Use --list to inspect the plan, --groups all for all reviewer analyses.
No deletion of v5 outputs; completed cases are reused, interrupted generations resume.
"""
from dataclasses import asdict,dataclass,replace
from pathlib import Path
import argparse,hashlib,json,math,os,sys,shutil,time
from collections import Counter
import numpy as np
import pandas as pd
from h2_model_v6 import (ARCHITECTURES,GRID,OFFGRID,Case,X_NAMES,ACCELERATION,load_profiles,
                         scenario_profiles,evaluate,bounds,crf)
from h2_optimize_v6 import Optimizer,optimize,atomic_json
from h2_scenarios_v6 import (conditions,GECC_VALUES,DISTANCES,EXTRAPOLATION_MAX_KM,
                             BENCHMARK_ARCHITECTURES,BENCHMARK_SEEDS,BENCHMARK_POPULATIONS,
                             BENCHMARK_EVALUATIONS)
ROOT=Path(__file__).resolve().parent
VERSION="6.1.0"
# Easy Spyder configuration. CLI arguments override these defaults.
DEFAULT_GROUPS="baseline"  # use comma separated groups (e.g. "baseline,reliability,outage")
DEFAULT_POPULATION=40
DEFAULT_ITERATIONS=200
DEFAULT_SEED=42
DEFAULT_PROFILE=ROOT/"inputs"/"profiles.csv"
DEFAULT_OUTPUT=ROOT/"outputs_v6_1"
SOURCE_FILES=("h2_model_v6.py","h2_optimize_v6.py","h2_scenarios_v6.py","hydrogen_grid_extension_v6.py","h2_dispatch_native.c")

def safe(o):
    if isinstance(o,dict): return {str(k):safe(v) for k,v in o.items()}
    if isinstance(o,(tuple,list)): return [safe(v) for v in o]
    if isinstance(o,np.generic): return safe(o.item())
    if isinstance(o,float) and not math.isfinite(o): return None
    return o

def digest(obj):
    return hashlib.sha256(json.dumps(safe(obj),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic_csv(path,df):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    df.to_csv(tmp,index=False)
    os.replace(tmp,path)

@dataclass(frozen=True)
class Job:
    case:Case
    opt:Optimizer
    price:float|None=None
    outage_hours:int=0
    outage_structure:str="dispersed"
    outage_seed:int=42

def plan(base_opt,context,quick):
    all_conditions=conditions()
    lookup={}; rows=[]
    def register(job,group,name,description="",benchmark=False,distance_km=None,loss_per_km=None):
        payload={"context":context,"case":asdict(job.case),"optimizer":asdict(job.opt),
                 "price":job.price,"outage_hours":job.outage_hours,
                 "outage_structure":job.outage_structure,"outage_seed":job.outage_seed}
        jid=digest(payload)[:24]
        lookup[jid]=(job,payload)
        rows.append(dict(group=group,condition=name,architecture=job.case.architecture,case_id=jid,
                         benchmark=benchmark,description=description,flat_price=job.price,distance_km=distance_km,loss_per_km=loss_per_km,
                         outage_hours=job.outage_hours,outage_structure=job.outage_structure,
                         algorithm=job.opt.algorithm,population=job.opt.population,iterations=job.opt.iterations,seed=job.opt.seed,
                         evaluations=job.opt.population*(job.opt.iterations+1)))
    for cond in all_conditions:
        for arch in ARCHITECTURES:
            overrides=dict(cond.overrides)
            if arch in OFFGRID:
                for k in ("connection_fixed_usd","transformer_usd_per_kva","grid_loss_fraction"): overrides.pop(k,None)
            if not arch.endswith("DG_H2"):
                overrides.pop("diesel_price",None)
            # Cost assumptions with no enabled asset cannot change design; deduplicate.
            cfg=ARCHITECTURES[arch]
            for flag,key in [(cfg[0],"pv_cost_mult"),(cfg[1],"wind_cost_mult"),(cfg[2],"bess_cost_mult")]:
                if not flag: overrides.pop(key,None)
            if arch!="GRID_PV_H2": overrides.pop("pv_island_capable",None)
            opt=replace(base_opt,seed=cond.optimizer_seed) if cond.optimizer_seed is not None else base_opt
            job=Job(Case(arch,**overrides),opt,cond.price if arch in GRID else None,
                    cond.outage_hours if arch in GRID else 0,
                    cond.outage_structure if arch in GRID and cond.outage_hours else "dispersed",
                    cond.outage_seed if arch in GRID and cond.outage_hours else 42)
            register(job,cond.group,cond.name,cond.description,distance_km=cond.distance_km,loss_per_km=cond.loss_per_km)
    # True equal-budget population test and algorithm comparison; same seed and initialization policy.
    for arch in BENCHMARK_ARCHITECTURES:
        for seed in BENCHMARK_SEEDS:
            for pop in BENCHMARK_POPULATIONS:
                p=4 if quick else pop; it=2 if quick else BENCHMARK_EVALUATIONS//pop-1
                opt=replace(base_opt,algorithm="pso",population=p,iterations=it,seed=seed)
                register(Job(Case(arch),opt),"pso",f"PSO_POP{pop}_SEED{seed}",
                         "Equal 7920 evaluations per full-run benchmark; quick mode is not scientific evidence",True)
            opt=replace(base_opt,algorithm="de",population=4 if quick else 40,
                        iterations=2 if quick else BENCHMARK_EVALUATIONS//40-1,seed=seed)
            register(Job(Case(arch),opt),"pso",f"DE_POP40_SEED{seed}","DE/rand/1/bin matched budget",True)
        for it in (100,200,300):
            opt=replace(base_opt,algorithm="pso",population=4 if quick else 40,iterations=2 if quick else it,seed=42)
            register(Job(Case(arch),opt),"pso_iterations",f"PSO_ITER{it}","Iteration budget sensitivity",True)
    return lookup,pd.DataFrame(rows)

def read_completed(out,jid,verify=False):
    p=out/"cases"/jid/"result.json"
    if p.exists():
        j=json.loads(p.read_text(encoding="utf-8"))
        if j.get("case_id")!=jid or not j.get("completed"): raise RuntimeError(f"Invalid completed result: {p}")
        required=("hourly_timeseries.csv","summary.csv","decision_vector.csv","convergence.csv","capex_eac_breakdown.csv","case_parameters.json","monthly_balance.csv","physical_audit.json")
        if not all((p.parent/f).is_file() for f in required):
            raise RuntimeError(f"Incomplete committed result: {p.parent}")
        if verify:
            hashes=j.get("artifact_hashes",{})
            if set(hashes)!=set(required) or any(sha(p.parent/f)!=hashes[f] for f in required):
                raise RuntimeError(f"Committed artifact hash failed: {p.parent}; retain for investigation, use a new output directory")
            payload=json.loads((p.parent/"case_parameters.json").read_text(encoding="utf-8"))
            if digest(payload)!=j.get("signature") or digest(payload)[:24]!=jid:
                raise RuntimeError(f"Committed case signature failed: {p.parent}")
            csv_metrics=pd.read_csv(p.parent/"summary.csv").iloc[0]
            for k,v in j["metrics"].items():
                if isinstance(v,(int,float)) and not isinstance(v,bool):
                    if k not in csv_metrics or not np.isclose(csv_metrics[k],v,rtol=1e-12,atol=1e-9):
                        raise RuntimeError(f"Committed metric mismatch: {jid}: {k}")
        return j
    return None

def write_case(out,jid,job,payload,base,warm,show=True):
    existing=read_completed(out,jid,verify=True)
    if existing: return existing
    data=scenario_profiles(base,job.price,job.outage_hours,job.outage_structure,job.outage_seed)
    ck=out/"checkpoints"/f"{jid}.npz"
    sig=digest(payload)
    x,hist,elapsed=optimize(job.case,data,job.opt,ck,sig,warm,show)
    score,m,hourly,comp=evaluate(job.case,data,x,record=True)
    if not np.isfinite(m["real_annual_cost_usd"]): raise RuntimeError("Nonfinite cost")
    # Independent audit of final hourly trace (constraints not simply trusted from optimizer).
    audit=validate_trace(job.case,m,hourly)
    if not audit["physical_pass"]:
        raise RuntimeError(f"Physical audit failure for {jid}: {audit}")
    if m["feasible"] and not audit["cyclic_pass"]:
        raise RuntimeError("Feasible result failed cyclic audit")
    final=out/"cases"/jid
    staging=out/"staging"/jid
    staging.mkdir(parents=True,exist_ok=True)
    conv=pd.DataFrame(hist,columns=["generation","evaluations","best_feasible","best_violation","best_real_cost_usd","population_best_feasible_fraction"])
    lb,ub=bounds(job.case,data)
    m.update(case_id=jid,architecture=job.case.architecture,algorithm=job.opt.algorithm,
             seed=job.opt.seed,population=job.opt.population,iterations=job.opt.iterations,
             objective_evaluations=int(hist[-1,1]),runtime_seconds=elapsed,physical_audit_pass=True,
             outage_hours=job.outage_hours,flat_price=job.price,optimizer_warm_start=job.opt.warm_start)
    atomic_csv(staging/"summary.csv",pd.DataFrame([m]))
    atomic_csv(staging/"decision_vector.csv",pd.DataFrame([{"variable":n,"value":m[n],"lower":l,"upper":u} for n,l,u in zip(X_NAMES,lb,ub)]))
    atomic_csv(staging/"hourly_timeseries.csv",hourly)
    atomic_csv(staging/"convergence.csv",conv)
    atomic_csv(staging/"capex_eac_breakdown.csv",pd.DataFrame(comp))
    month=np.repeat(np.arange(1,13),np.array([31,28,31,30,31,30,31,31,30,31,30,31])*24)
    sum_cols=["h2_demand_kg","h2_supplied_kg","h2_unmet_kg","h2_produced_kg","pv_gen_kwh","wind_gen_kwh",
              "grid_import_kwh","grid_loss_kwh","diesel_gen_kwh","diesel_dump_kwh","elz_kwh","aux_kwh",
              "batt_charge_ac_kwh","batt_discharge_ac_kwh","renewable_curtail_kwh","compression_kwh","pv_outage_blocked_kwh","pv_potential_kwh"]
    monthly=hourly.assign(month=month).groupby("month")[sum_cols].sum().reset_index()
    atomic_csv(staging/"monthly_balance.csv",monthly)
    atomic_json(staging/"case_parameters.json",safe(payload))
    atomic_json(staging/"physical_audit.json",safe(audit))
    result=dict(completed=True,case_id=jid,signature=sig,metrics=safe(m),case=safe(asdict(job.case)),audit=safe(audit))
    result["artifact_hashes"]={p.name:sha(p) for p in staging.iterdir() if p.is_file() and p.name in ("hourly_timeseries.csv","summary.csv","decision_vector.csv","convergence.csv","capex_eac_breakdown.csv","case_parameters.json","monthly_balance.csv","physical_audit.json")}
    atomic_json(staging/"result.json",result) # commit marker inside staging, rename directory atomically
    final.parent.mkdir(parents=True,exist_ok=True)
    if final.exists(): raise RuntimeError("Committed path already exists; do not overwrite")
    os.replace(staging,final)
    # Keep optimizer checkpoint until case is safely committed; then remove redundant checkpoint.
    ck.unlink(missing_ok=True)
    return result

def validate_trace(c,m,h):
    # Trace provides independent re-computation, not only kernel's reported residuals.
    elz=h.elz_kwh.to_numpy(); dg=h.diesel_gen_kwh.to_numpy()
    charge=h.batt_charge_ac_kwh.to_numpy(); dis=h.batt_discharge_ac_kwh.to_numpy()
    ac=(h.pv_gen_kwh+h.wind_gen_kwh+h.grid_bus_kwh+h.diesel_gen_kwh+h.batt_discharge_ac_kwh
         -h.elz_kwh-h.compression_kwh-h.aux_kwh-h.batt_charge_ac_kwh-h.renewable_curtail_kwh-h.diesel_dump_kwh)
    bm=h.batt_soc_kwh-h.batt_start_kwh-c.eta_charge*h.batt_charge_ac_kwh+h.batt_discharge_ac_kwh/c.eta_discharge
    hm=h.tank_soc_kg-h.tank_start_kg-h.h2_produced_kg+h.h2_supplied_kg
    checks={
        "finite_hourly":bool(np.isfinite(h.to_numpy()).all()),
        "nonnegative_hourly":bool((h.drop(columns=["ac_balance_error_kwh","battery_balance_error_kwh","hydrogen_balance_error_kg"])>=-1e-7).all().all()),
        "compression_electricity":bool(np.allclose(h.h2_produced_kg*c.compression_kwh_per_kg,h.compression_kwh,rtol=0,atol=1e-7)),
        "pv_potential_balance":bool(np.allclose(h.pv_gen_kwh+h.pv_outage_blocked_kwh,h.pv_potential_kwh,rtol=0,atol=1e-7)),
        "grid_following_pv":bool(np.all(h.loc[h.grid_available==0,"pv_gen_kwh"]<=1e-7)) if c.architecture in GRID and not c.pv_island_capable else True,
        "ac_balance":float(np.max(np.abs(ac)))<=1e-6,
        "battery_balance":float(np.max(np.abs(bm)))<=1e-6,
        "h2_balance":float(np.max(np.abs(hm)))<=1e-6,
        "h2_service_balance":bool(np.allclose(h.h2_demand_kg,h.h2_unmet_kg+h.h2_supplied_kg,rtol=0,atol=1e-7)),
        "h2_electricity":bool(np.allclose(h.h2_produced_kg*c.sec,h.elz_kwh,rtol=0,atol=1e-7)),
        "aux_electricity":bool(np.allclose(h.h2_supplied_kg*c.aux_kwh_per_kg,h.aux_kwh,rtol=0,atol=1e-7)),
        "storage_state_continuity":bool(np.allclose(h.tank_start_kg.iloc[1:],h.tank_soc_kg.iloc[:-1],rtol=0,atol=1e-7) and np.allclose(h.batt_start_kwh.iloc[1:],h.batt_soc_kwh.iloc[:-1],rtol=0,atol=1e-7)),
        "elz_capacity":bool(np.all(elz<=m["electrolyzer_kw"]+1e-7)),
        "elz_min_load":bool(np.all((elz<=1e-8)|(elz>=m["electrolyzer_kw"]*c.min_elz_load-1e-7))),
        "dg_capacity":bool(np.all(dg<=m["diesel_kw"]+1e-7)),
        "dg_min_load":bool(np.all((dg<=1e-8)|(dg>=m["diesel_kw"]*c.min_dg_load-1e-7))),
        "grid_limit_and_outage":bool(np.all(h.grid_bus_kwh<=h.grid_available*c.grid_power_limit_kw+1e-7)),
        "grid_loss":bool(np.allclose(h.grid_import_kwh*(1-c.grid_loss_fraction),h.grid_bus_kwh,rtol=0,atol=1e-7)),
        "battery_rate":bool(np.all(charge<=m["batt_kwh"]*c.c_rate+1e-7) and np.all(dis<=m["batt_kwh"]*c.c_rate+1e-7)),
        "no_simultaneous_battery":bool(np.all((charge<=1e-8)|(dis<=1e-8))),
        "tank_bounds":bool(np.all(h.tank_soc_kg>=-1e-7) and np.all(h.tank_soc_kg<=m["tank_kg"]+1e-7)),
        "battery_bounds":bool(np.all(h.batt_soc_kwh>=m["batt_kwh"]*c.soc_min-1e-7) and np.all(h.batt_soc_kwh<=m["batt_kwh"]*c.soc_max+1e-7)),
        "daily_production_limit":bool(np.all(h.h2_produced_kg.to_numpy().reshape(-1,24).sum(axis=1)<=m["prod_kg_day"]+1e-7)),
        "lohs_consistent":int((h.h2_unmet_kg>1e-6).sum())==m["loss_of_hydrogen_supply_hours"],
    }
    pairs={"h2_demand_kg":"annual_h2_kg","h2_supplied_kg":"annual_h2_served_kg","h2_unmet_kg":"annual_unmet_h2_kg",
           "h2_produced_kg":"annual_h2_produced_kg","pv_gen_kwh":"pv_gen_kwh","wind_gen_kwh":"wind_gen_kwh",
           "grid_import_kwh":"grid_import_kwh","diesel_gen_kwh":"diesel_kwh","compression_kwh":"compression_kwh",
           "pv_outage_blocked_kwh":"pv_outage_blocked_kwh","pv_potential_kwh":"pv_potential_kwh",
           "elz_kwh":"elz_kwh","aux_kwh":"aux_kwh","grid_loss_kwh":"grid_loss_kwh",
           "renewable_curtail_kwh":"renewable_curtail_kwh","batt_charge_ac_kwh":"battery_charge_ac_kwh",
           "batt_discharge_ac_kwh":"battery_discharge_ac_kwh"}
    checks["annual_trace_reconciliation"]=bool(all(np.isclose(h[a].sum(),m[b],rtol=1e-10,atol=1e-6) for a,b in pairs.items()))
    checks["electricity_cost_reconciliation"]=bool(np.isclose((h.grid_import_kwh*h.grid_price_usd_per_kwh).sum(),m["annual_grid_electricity_cost_usd"],rtol=1e-10,atol=1e-6))
    checks["co2_reconciliation"]=bool(np.isclose(h.grid_import_kwh.sum()*c.grid_ef+h.diesel_gen_kwh.sum()*c.diesel_fuel_l_per_kwh*c.diesel_ef,m["co2_kg"],rtol=1e-10,atol=1e-6))
    checks["cost_reconciliation"]=bool(np.isclose(sum(m[k] for k in ("annualized_capex_usd","annual_oandm_usd","annual_energy_cost_usd","annual_fixed_connection_usd")),m["real_annual_cost_usd"],rtol=1e-10,atol=1e-6))
    cyclic=abs(h.tank_soc_kg.iloc[-1]-h.tank_start_kg.iloc[0])<=m["cyclic_h2_tolerance_kg"] and abs(h.batt_soc_kwh.iloc[-1]-h.batt_start_kwh.iloc[0])<=m["cyclic_batt_tolerance_kwh"]
    return dict(physical_pass=bool(all(checks.values())),cyclic_pass=bool(cyclic),checks=checks,
                max_ac_residual=float(np.max(np.abs(ac))),max_battery_residual=float(np.max(np.abs(bm))),
                max_h2_residual=float(np.max(np.abs(hm))))

def hbed_rows(condition_rows,condition_list):
    """Cost envelope among all completed feasible architectures. No misleading threshold if incomplete."""
    summaries=[]; curves=[]; selections=[]
    for cond in condition_list:
        if cond.group=="distance_loss": continue # non-linear reoptimized points are handled separately
        rows=condition_rows[(condition_rows.group==cond.group)&(condition_rows.condition==cond.name)]
        if len(rows)!=len(ARCHITECTURES) or not rows.completed.all():
            selections.append(dict(group=cond.group,condition=cond.name,status="incomplete",complete_cases=int(rows.completed.sum())))
            continue
        feasible=rows[rows.feasible==True]  # explicitly only feasible designs
        g=feasible[feasible.architecture.isin(GRID)]
        o=feasible[feasible.architecture.isin(OFFGRID)]
        ga=g.sort_values("real_annual_cost_usd").iloc[0] if not g.empty else None
        oa=o.sort_values("real_annual_cost_usd").iloc[0] if not o.empty else None
        status="ok" if ga is not None and oa is not None else ("no_feasible_grid_found" if ga is None and oa is not None else "no_feasible_offgrid_found" if oa is None and ga is not None else "no_feasible_design_found")
        sel=dict(group=cond.group,condition=cond.name,status=status,complete_cases=len(rows),
                 grid_feasible_count=len(g),offgrid_feasible_count=len(o),grid_architecture=None if ga is None else ga.architecture,
                 offgrid_architecture=None if oa is None else oa.architecture,
                 grid_cost_zero_usd=None if ga is None else ga.real_annual_cost_usd,
                 offgrid_cost_usd=None if oa is None else oa.real_annual_cost_usd)
        selections.append(sel)
        for gecc in GECC_VALUES:
            if status!="ok":
                summaries.append(dict(**sel,gecc_usd_per_km=gecc,hbed_km=None,threshold_status=status))
                continue
            r=float(cond.overrides.get("discount_rate",.06))
            slope=gecc*crf(r,20)+200.
            gap=float(oa.real_annual_cost_usd-ga.real_annual_cost_usd)
            raw=gap/slope
            bed=max(0.,raw)
            label="offgrid_equal_or_cheaper_at_zero" if raw<=0 else ("crossing_in_0_100" if bed<=100 else "linear_extrapolation_100_300" if bed<=EXTRAPOLATION_MAX_KM else "linear_extrapolation_beyond_300")
            summaries.append(dict(**sel,gecc_usd_per_km=gecc,slope_usd_per_km_year=slope,raw_crossing_km=raw,hbed_km=bed,threshold_status=label,
                                  grid_lcoh_zero=ga.lcoh_usd_per_kg,offgrid_lcoh=oa.lcoh_usd_per_kg,
                                  grid_co2_intensity=ga.co2_kg_per_kg_h2,offgrid_co2_intensity=oa.co2_kg_per_kg_h2,
                                  grid_lohs=ga.loss_of_hydrogen_supply_hours,offgrid_lohs=oa.loss_of_hydrogen_supply_hours))
            for d in DISTANCES:
                cg=float(ga.real_annual_cost_usd+d*slope);co=float(oa.real_annual_cost_usd)
                curves.append(dict(group=cond.group,condition=cond.name,gecc_usd_per_km=gecc,distance_km=d,
                                   grid_architecture=ga.architecture,offgrid_architecture=oa.architecture,
                                   grid_annual_cost_usd=cg,offgrid_annual_cost_usd=co,cost_gap_grid_minus_offgrid=cg-co,
                                   preferred="grid" if cg<co else "offgrid" if co<cg else "tie"))
    return pd.DataFrame(selections),pd.DataFrame(summaries),pd.DataFrame(curves)

def distance_loss_rows(df,condition_list):
    curves=[]; brackets=[]
    rates=sorted({c.loss_per_km for c in condition_list if c.group=="distance_loss"})
    for rate in rates:
        cs=sorted([c for c in condition_list if c.group=="distance_loss" and c.loss_per_km==rate],key=lambda c:c.distance_km)
        points=[]
        for c in cs:
            r=df[(df.group==c.group)&(df.condition==c.name)]
            if len(r)!=len(ARCHITECTURES) or not r.completed.all():
                points.append((c,None,None,"incomplete"));continue
            f=r[r.feasible==True]
            g=f[f.architecture.isin(GRID)].sort_values("real_annual_cost_usd")
            o=f[f.architecture.isin(OFFGRID)].sort_values("real_annual_cost_usd")
            points.append((c,None if g.empty else g.iloc[0],None if o.empty else o.iloc[0],"no_feasible_comparison" if g.empty or o.empty else "ok"))
        for gecc in GECC_VALUES:
            q=[]
            for c,g,o,status in points:
                row=dict(loss_per_km=rate,gecc_usd_per_km=gecc,distance_km=c.distance_km,status=status)
                if status=="ok":
                    cg=float(g.real_annual_cost_usd+c.distance_km*(gecc*crf(.06,20)+200.))
                    co=float(o.real_annual_cost_usd)
                    row.update(grid_architecture=g.architecture,offgrid_architecture=o.architecture,grid_annual_cost_usd=cg,
                               offgrid_annual_cost_usd=co,cost_gap_grid_minus_offgrid=cg-co)
                curves.append(row);q.append(row)
            ans=dict(loss_per_km=rate,gecc_usd_per_km=gecc,completed_points=sum(z["status"]!="incomplete" for z in q),
                     feasible_comparison_points=sum(z["status"]=="ok" for z in q),sampled_points=len(q),lower_km=None,upper_km=None,sign_changes=None)
            if any(z["status"]!="ok" for z in q):
                ans["status"]="incomplete_or_no_feasible_comparison"
            else:
                gaps=[z["cost_gap_grid_minus_offgrid"] for z in q]
                changes=[i for i in range(1,len(q)) if (gaps[i]>=0)!=(gaps[i-1]>=0)]
                ans["sign_changes"]=len(changes)
                if gaps[0]>=0: ans.update(status="offgrid_equal_or_cheaper_at_zero",lower_km=0,upper_km=0)
                elif changes:
                    i=changes[0];ans.update(status="sampled_crossing_bracket",lower_km=q[i-1]["distance_km"],upper_km=q[i]["distance_km"])
                else: ans["status"]="no_crossing_in_sampled_range"
            brackets.append(ans)
    return pd.DataFrame(curves),pd.DataFrame(brackets)

def aggregate(out,index,lookup):
    rows=[]; cache={}
    for r in index.to_dict("records"):
        jid=r["case_id"]
        if jid not in cache: cache[jid]=read_completed(out,jid)
        result=cache[jid]
        r["completed"]=result is not None
        if result:
            r.update(result["metrics"])
            for k,v in result["case"].items():
                if k!="architecture":r["case_"+k]=v
        rows.append(r)
    df=pd.DataFrame(rows)
    atomic_csv(out/"scenario_status.csv",df)
    complete=df[df.completed].copy()
    atomic_csv(out/"all_scenarios_summary.csv",complete)
    b=complete[(complete.group=="baseline")]
    if len(b): atomic_csv(out/"baseline_architecture_summary.csv",b)
    # Produce all condition groups, including incomplete placeholders.
    sel,bed,curves=hbed_rows(df,conditions())
    atomic_csv(out/"architecture_selection.csv",sel)
    atomic_csv(out/"hbed_summary.csv",bed)
    atomic_csv(out/"hbed_cost_curves.csv",curves)
    dcurves,dbrackets=distance_loss_rows(df,conditions())
    atomic_csv(out/"distance_loss_cost_curves.csv",dcurves)
    atomic_csv(out/"distance_loss_hbed_brackets.csv",dbrackets)
    if len(bed):
        seeds=bed[bed.group.isin(["baseline","paired_seed"])]
        if len(seeds):
            stat=[]
            for gecc,z in seeds.groupby("gecc_usd_per_km"):
                x=z.hbed_km.dropna()
                stat.append(dict(gecc_usd_per_km=gecc,completed_seed_conditions=len(z),feasible_seed_conditions=len(x),
                                 min_km=x.min(),mean_km=x.mean(),max_km=x.max(),std_km=x.std(ddof=1)))
            atomic_csv(out/"paired_seed_hbed_summary.csv",pd.DataFrame(stat))
    if len(complete):
        bench=complete[complete.benchmark]
        atomic_csv(out/"optimizer_benchmark_runs.csv",bench)
        if len(bench):
            grouped=bench[bench.group=="pso"].groupby(["architecture","algorithm","population","objective_evaluations"],dropna=False)
            if len(grouped):
                summary=grouped.agg(runs=("case_id","nunique"),feasibility_rate=("feasible","mean"),
                                    mean_runtime_s=("runtime_seconds","mean"),median_violation=("constraint_violation","median")).reset_index()
                # Exclude infeasible designs from cost statistics.
                fc=bench[(bench.group=="pso")&(bench.feasible==True)]
                if len(fc):
                    stats=fc.groupby(["architecture","algorithm","population","objective_evaluations"]).real_annual_cost_usd.agg(["min","mean","std"]).reset_index()
                    summary=summary.merge(stats,how="left")
                atomic_csv(out/"optimizer_benchmark_summary.csv",summary)
    # Price threshold is bracketed by reoptimized sampled price scenarios; do not interpolate a false precision.
    if len(sel) and "grid_cost_zero_usd" in sel:
        p=sel[(sel.group=="price")&(sel.status=="ok")].copy()
        if len(p):
            p["price"]=p.condition.str.split("_").str[-1].astype(float)
            p=p.sort_values("price");p["gap_off_minus_grid"]=p.offgrid_cost_usd-p.grid_cost_zero_usd
            transitions=[]
            for i in range(1,len(p)):
                a,z=p.iloc[i-1],p.iloc[i]
                if a.gap_off_minus_grid>0 and z.gap_off_minus_grid<=0:
                    transitions.append(dict(lower_price=a.price,upper_price=z.price,status="sampled sign-change bracket; not exact price root"))
            atomic_csv(out/"critical_price_brackets.csv",pd.DataFrame(transitions,columns=["lower_price","upper_price","status"]))
    return df

def make_plots(out):
    # Rebuild from committed tables, never manually enter figures.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder=out/"figures";folder.mkdir(exist_ok=True)
    bpath=out/"baseline_architecture_summary.csv"
    if bpath.exists():
        b=pd.read_csv(bpath)
        if len(b)==6:
            short=["Grid","Grid+PV","PV+BESS","PV+WT+BESS","PV+BESS+DG","PV+WT+BESS+DG"]
            b=b.set_index("architecture").loc[list(ARCHITECTURES)]
            colors=["#4478a0" if q else "#aaa" for q in b.feasible]
            fig,ax=plt.subplots(figsize=(8,4.2));ax.barh(short,b.lcoh_usd_per_kg,color=colors)
            ax.invert_yaxis();ax.set_xlabel("LCOH (USD/kg H₂)");ax.set_title("Baseline designs (grey: infeasible)")
            fig.tight_layout();fig.savefig(folder/"baseline_lcoh.png",dpi=220);plt.close(fig)
            fig,ax=plt.subplots(figsize=(8,4.2));ax.barh(short,b.loss_of_hydrogen_supply_hours,color=colors)
            ax.axvline(10,color="#333",linestyle="--",label="10 h limit");ax.invert_yaxis();ax.set_xlabel("LOHS (h/year)");ax.legend()
            fig.tight_layout();fig.savefig(folder/"baseline_lohs.png",dpi=220);plt.close(fig)
    p=out/"hbed_cost_curves.csv"
    if p.exists() and p.stat().st_size>1:
        d=pd.read_csv(p)
        if len(d) and "condition" in d:
            d=d[d.condition=="BASE"]
            if len(d):
                fig,ax=plt.subplots(figsize=(7,4.5))
                for g,q in d.groupby("gecc_usd_per_km"):
                    ax.plot(q.distance_km,q.grid_annual_cost_usd/1000,marker="o",label=f"Grid {g/1000:g} kUSD/km")
                ax.axhline(d.offgrid_annual_cost_usd.iloc[0]/1000,color="#222",linestyle="--",label="Off-grid")
                ax.set(xlabel="Grid extension distance (km)",ylabel="Annual real cost (kUSD/year)");ax.legend(fontsize=8)
                fig.tight_layout();fig.savefig(folder/"baseline_hbed.png",dpi=220);plt.close(fig)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups",default=DEFAULT_GROUPS,help="Comma-separated analysis groups or all; baseline always included")
    p.add_argument("--list",action="store_true",help="Show groups/case counts without running")
    p.add_argument("--quick",action="store_true",help="4 particles, 2 iterations, separate smoke output; never publication results")
    p.add_argument("--population",type=int,default=DEFAULT_POPULATION);p.add_argument("--iterations",type=int,default=DEFAULT_ITERATIONS)
    p.add_argument("--seed",type=int,default=DEFAULT_SEED);p.add_argument("--cold-start",action="store_true")
    p.add_argument("--profiles",type=Path,default=DEFAULT_PROFILE);p.add_argument("--out",type=Path)
    p.add_argument("--max-cases",type=int,help="Limit newly optimized cases this invocation; previous cases preserved")
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args(argv)
    if a.max_cases is not None and a.max_cases<0: p.error("--max-cases must be nonnegative")
    out=(a.out or (ROOT/"outputs_v6_1_smoke" if a.quick else DEFAULT_OUTPUT)).resolve()
    if out in (ROOT,ROOT/"legacy",ROOT/"inputs") or ROOT/"legacy" in out.parents or ROOT/"inputs" in out.parents:
        p.error("Select a dedicated output directory, not sources/inputs")
    base=load_profiles(a.profiles)
    opt=Optimizer(population=4 if a.quick else a.population,iterations=2 if a.quick else a.iterations,seed=a.seed,warm_start=not a.cold_start)
    context=dict(version=VERSION,quick=a.quick,profiles_sha256=sha(a.profiles),
                 source_sha256={f:sha(ROOT/f) for f in SOURCE_FILES},warm_start_sha256=sha(ROOT/"legacy"/"system_architecture_summary_v5.csv"),
                 engine=ACCELERATION,base_optimizer=asdict(opt))
    lookup,index=plan(opt,context,a.quick)
    groups=set(index.group)
    chosen=groups if a.groups=="all" else set(a.groups.split(","))|{"baseline"}
    if chosen-groups:p.error(f"Unknown groups {chosen-groups}; use --list")
    subset=index[index.group.isin(chosen)]
    ordered=list(dict.fromkeys(subset.case_id))
    print(f"v{VERSION} | engine={ACCELERATION} | {'SMOKE ONLY' if a.quick else 'research run'} | {len(ordered)} unique cases selected; plan={len(lookup)} unique cases",flush=True)
    for g,q in index.groupby("group",sort=False):
        print(f"  {g:20s} {len(q):4d} mappings / {q.case_id.nunique():4d} unique within group"+(" [selected]" if g in chosen else ""))
    if a.list: return
    if ACCELERATION=="python" and not a.quick:
        print("WARNING: pure Python full run is slow. Install numba or run build_native.py for acceleration before starting a new output directory.",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/"run_manifest.json"
    if manifest.exists():
        old=json.loads(manifest.read_text(encoding="utf-8"))
        if old["context"]!=safe(context):
            raise SystemExit("Output manifest differs (code, engine, inputs or optimizer changed). Use a NEW --out directory; no previous results modified.")
    else:
        if any(out.iterdir()):
            raise SystemExit("Non-empty output directory has no v6 manifest. Choose a new directory.")
        atomic_json(manifest,dict(context=safe(context),profile_path=str(a.profiles.resolve()),
                                  groups=list(index.group.unique()),description="Assumed scenario profiles, not field-calibrated estimates"))
    for jid in lookup:
        read_completed(out,jid,verify=True)
    atomic_csv(out/"scenario_index.csv",index)
    old=pd.read_csv(ROOT/"legacy"/"system_architecture_summary_v5.csv").set_index("architecture")
    new=0; total=len(ordered)
    for j,jid in enumerate(ordered,1):
        job,payload=lookup[jid]
        if read_completed(out,jid):
            print(f"[{j}/{total}] Cached {job.case.architecture} ({jid})",flush=True);continue
        if a.max_cases is not None and new>=a.max_cases:break
        mapping=subset[subset.case_id==jid].iloc[0]
        print(f"[{j}/{total}] {mapping.group}/{mapping.condition} | {job.case.architecture} | {job.opt.algorithm} seed={job.opt.seed} ({jid})",flush=True)
        x=old.loc[job.case.architecture,list(X_NAMES)].to_numpy(dtype=float)
        result=write_case(out,jid,job,payload,base,x)
        m=result["metrics"]
        print(f"    Committed: feasible={m['feasible']} | LCOH={m['lcoh_usd_per_kg']} | LOHS={m['loss_of_hydrogen_supply_hours']} h | cyclic={m['cyclic_converged']}",flush=True)
        new+=1;aggregate(out,index,lookup)
    a_status=aggregate(out,index,lookup)
    if not a.no_plots:make_plots(out)
    done=a_status[a_status.case_id.isin(ordered)&a_status.completed].case_id.nunique()
    print(f"Completed selected distinct cases: {done}/{total}; new={new}. Outputs: {out}",flush=True)
    if a.quick: print("SMOKE ONLY: optimization budgets too small for publication; do not use these values as findings.")
if __name__=="__main__":main()
