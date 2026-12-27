#!/usr/bin/env python3
"""v6.2 final refinement. No v6.1 output is modified. Run this file in Spyder."""
from pathlib import Path
from dataclasses import asdict
import argparse, hashlib, json, math, os, time, shutil
import numpy as np
import pandas as pd
from h2_model_v6 import (ARCHITECTURES,GRID,OFFGRID,X_NAMES,ACCELERATION,load_profiles,
                         scenario_profiles,bounds,evaluate,crf)
from h2_optimize_v6 import Optimizer
from h2_plan_v62 import safe,digest,all_conditions,build_plan,reconstruct
from h2_refine_v62 import atomic_json,atomic_csv,atomic_replace,retry,read_json,optimize_seeded
from hydrogen_grid_extension_v6 import validate_trace,hbed_rows,distance_loss_rows,make_plots
ROOT=Path(__file__).resolve().parent
REF=ROOT/"reference_v6_1"
VERSION="6.2.0-MERRA2-2025"
DEFAULT_POPULATION=40
DEFAULT_ITERATIONS=300
DEFAULT_OUTPUT=ROOT/"outputs_v6_2_merra2_2025"
DEFAULT_PROFILE=ROOT/"inputs"/"profiles.csv"
SOURCE_FILES=("h2_model_v6.py","h2_dispatch_native.c","h2_scenarios_v6.py","h2_optimize_v6.py",
              "hydrogen_grid_extension_v6.py","h2_refine_v62.py","h2_plan_v62.py","hydrogen_grid_extension_v6_2.py","run_merra2_2025.py","prepare_merra2_inputs.py")
CONV_COLS=["generation","evaluations","best_feasible","best_violation","best_real_cost_usd","population_best_feasible_fraction"]
REQUIRED=("hourly_timeseries.csv","summary.csv","decision_vector.csv","capex_eac_breakdown.csv",
          "monthly_balance.csv","physical_audit.json","case_parameters.json")

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def setup_data(payload,base):
    c=reconstruct(payload)
    d=scenario_profiles(base,payload["price"],payload["outage_hours"],payload["outage_structure"],payload["outage_seed"])
    return c,d,bounds(c,d),float(d[:,0].max())

def initial_pool(quick=False):
    provenance=read_json(REF/"provenance.json")
    if sha(REF/"candidate_library.csv")!=provenance["candidate_library_sha256"]:raise RuntimeError("Candidate library hash mismatch")
    t=pd.read_csv(REF/"candidate_library.csv",float_precision="round_trip")
    if provenance.get("quick")!=quick or len(t)!=provenance["candidates"] or (not quick and len(t)!=384) or t.case_id.nunique()!=len(t) or set(t.architecture)!=set(ARCHITECTURES):
        raise RuntimeError("Invalid v6.1 candidate library")
    if not np.isfinite(t[list(X_NAMES)].to_numpy()).all():raise RuntimeError("Invalid candidate vectors")
    return [dict(architecture=r.architecture,origin="v6.1:"+r.case_id,
                 x=[float(getattr(r,n)) for n in X_NAMES]) for r in t.itertuples(index=False)]

def pool_by_arch(pool):
    # Preserve initial provenance for exact duplicates, deterministic order.
    result={a:[] for a in ARCHITECTURES};seen=set()
    for p in pool:
        k=(p["architecture"],tuple(p["x"]))
        if k not in seen:result[p["architecture"]].append(p);seen.add(k)
    return result

def rank_candidates(payload,base,by_arch,top=8):
    c,d,(lb,ub),peak=setup_data(payload,base)
    ranked=[]
    for p in by_arch[c.architecture]:
        x=np.array(p["x"],float)
        # Do not silently clip designs that violate target bounds.
        if ((x<lb-1e-7)|(x>ub+1e-7)).any():continue
        v,m,_,_=evaluate(c,d,x,design_bounds=(lb,ub),peak_demand=peak)
        ranked.append(dict(origin=p["origin"],x=list(map(float,x)),score=list(map(float,v)),
                           feasible=bool(m["feasible"]),cost=float(m["real_annual_cost_usd"])))
    if not ranked:raise RuntimeError("No in-bounds candidate for "+c.architecture)
    ranked.sort(key=lambda p:(tuple(p["score"]),p["origin"]))
    return ranked[:top],len(ranked)

def verified_json(path,key):
    if not path.exists():return None
    r=read_json(path)
    if r.get("signature")!=key:raise RuntimeError("Cache signature mismatch: "+str(path))
    return r

def screen_target(out,tid,payload,base,by_arch,signature):
    p=out/"screen"/f"{tid}.json";key=digest(dict(signature=signature,target=payload,phase="initial_screen"))
    r=verified_json(p,key)
    if r is not None:return r
    ranked,n=rank_candidates(payload,base,by_arch)
    r=dict(signature=key,target_id=tid,candidates_evaluated=n,top=ranked)
    atomic_json(p,safe(r))
    return r

def read_run(out,rid,run_signature):
    folder=out/"refinement_runs"/rid; p=folder/"result.json"
    r=verified_json(p,run_signature)
    if r is not None:
        if sha(folder/"convergence.csv")!=r["convergence_sha256"]:raise RuntimeError("Refinement history hash failed")
        if r["run_id"]!=rid or not r.get("completed"):raise RuntimeError("Invalid run marker")
    return r

def refine(out,run,payload,base,screen,context_sig,show=True):
    rid=run["run_id"];key=digest(dict(context=context_sig,run=run,screen=screen))
    existing=read_run(out,rid,key)
    if existing is not None:return existing
    c,d,bd,peak=setup_data(payload,base)
    opt=Optimizer(**run["optimizer"])
    ck=out/"checkpoints"/f"{rid}.npz"
    seeds=[p["x"] for p in screen["top"]]
    x,h,elapsed=optimize_seeded(c,d,opt,ck,key,seeds,show)
    score,m,_,_=evaluate(c,d,x,design_bounds=bd,peak_demand=peak)
    incumbent=screen["top"][0]
    # Initial incumbent must be retained within numerical tolerance.
    if tuple(score)>tuple(incumbent["score"]) and not np.allclose(score,incumbent["score"],rtol=1e-12,atol=1e-8):
        raise RuntimeError("Refinement failed incumbent retention")
    folder=out/"refinement_runs"/rid;folder.mkdir(parents=True,exist_ok=True)
    atomic_csv(folder/"convergence.csv",pd.DataFrame(h,columns=CONV_COLS))
    result=dict(completed=True,signature=key,run_id=rid,target_id=run["target_id"],group=run["group"],
                condition=run["condition"],architecture=run["architecture"],optimizer=run["optimizer"],
                score=list(map(float,score)),x=list(map(float,x)),metrics=safe(m),
                start_candidate=incumbent["origin"],start_score=incumbent["score"],
                objective_evaluations=int(h[-1,1]),runtime_seconds=elapsed,
                convergence_sha256=sha(folder/"convergence.csv"))
    atomic_json(folder/"result.json",safe(result)) # marker written only after convergence file
    if ck.exists():
        try:retry(lambda:ck.unlink(missing_ok=True),str(ck))
        except PermissionError:print("    Redundant checkpoint retained; completed refinement is safe.",flush=True)
    return result

def final_record(out,tid,payload,base,all_by_arch,final_sig,screen):
    folder=out/"cases"/tid;p=folder/"result.json"
    key=digest(dict(final_pool=final_sig,target=payload))
    q=verified_json(p,key)
    if q is not None:
        if q["target_id"]!=tid or not q.get("completed") or set(q["hashes"])!=set(REQUIRED):raise RuntimeError("Invalid final commit")
        if any(sha(folder/f)!=q["hashes"][f] for f in REQUIRED):raise RuntimeError("Final artifact hash mismatch")
        return q
    best,n=rank_candidates(payload,base,all_by_arch,top=1);chosen=best[0]
    c,d,bd,peak=setup_data(payload,base)
    score,m,h,comp=evaluate(c,d,np.array(chosen["x"]),record=True,design_bounds=bd,peak_demand=peak)
    if tuple(score)>tuple(screen["top"][0]["score"]) and not np.allclose(score,screen["top"][0]["score"],rtol=1e-12,atol=1e-8):
        raise RuntimeError("Final pool lost initial incumbent")
    a=validate_trace(c,m,h)
    if not a["physical_pass"] or (m["feasible"] and not a["cyclic_pass"]):raise RuntimeError(f"Physical audit failure {tid}: {a}")
    m.update(target_id=tid,case_id=tid,architecture=c.architecture,selection_method="common_candidate_pool",
             selected_origin=chosen["origin"],candidate_evaluations=n,physical_audit_pass=True,
             outage_hours=payload["outage_hours"],flat_price=payload["price"])
    stage=out/"staging"/tid;stage.mkdir(parents=True,exist_ok=True)
    atomic_csv(stage/"summary.csv",pd.DataFrame([m]))
    atomic_csv(stage/"decision_vector.csv",pd.DataFrame([dict(variable=name,value=m[name],lower=l,upper=u)
                  for name,l,u in zip(X_NAMES,*bd)]))
    atomic_csv(stage/"hourly_timeseries.csv",h)
    atomic_csv(stage/"capex_eac_breakdown.csv",pd.DataFrame(comp))
    months=np.repeat(np.arange(1,13),np.array([31,28,31,30,31,30,31,31,30,31,30,31])*24)
    cols=["h2_demand_kg","h2_supplied_kg","h2_unmet_kg","h2_produced_kg","pv_gen_kwh","wind_gen_kwh","grid_import_kwh",
          "grid_loss_kwh","diesel_gen_kwh","diesel_dump_kwh","elz_kwh","aux_kwh","compression_kwh","pv_outage_blocked_kwh",
          "pv_potential_kwh","batt_charge_ac_kwh","batt_discharge_ac_kwh","renewable_curtail_kwh"]
    atomic_csv(stage/"monthly_balance.csv",h.assign(month=months).groupby("month")[cols].sum().reset_index())
    atomic_json(stage/"physical_audit.json",safe(a));atomic_json(stage/"case_parameters.json",payload)
    q=dict(signature=key,target_id=tid,completed=True,case=payload["case"],metrics=safe(m),audit=safe(a),
           source=chosen["origin"],score=list(map(float,score)),initial_score=screen["top"][0]["score"],
           initial_origin=screen["top"][0]["origin"],hashes={f:sha(stage/f) for f in REQUIRED})
    atomic_json(stage/"result.json",q)
    folder.parent.mkdir(parents=True,exist_ok=True)
    if folder.exists():raise RuntimeError("Unexpected committed directory")
    atomic_replace(stage,folder)
    return q

def write_run_status(out,runs,done):
    rows=[]
    for rid,r in runs.items():
        q=done.get(rid)
        row={k:v for k,v in r.items() if k!="optimizer"};row.update(r["optimizer"]);row["completed"]=q is not None
        if q:
            m=q["metrics"]; row.update(feasible=m["feasible"],real_annual_cost_usd=m["real_annual_cost_usd"],
                lcoh_usd_per_kg=m["lcoh_usd_per_kg"],lohs=m["loss_of_hydrogen_supply_hours"],
                emission_intensity=m["co2_kg_per_kg_h2"],objective_evaluations=q["objective_evaluations"],runtime_seconds=q["runtime_seconds"],
                start_candidate=q["start_candidate"],start_cost=q["start_score"][2],start_violation=q["start_score"][1])
        rows.append(row)
    atomic_csv(out/"refinement_status.csv",pd.DataFrame(rows))

def monotonic_checks(df):
    # Compare nested *cost feasibility*, not H-BED (difference of two costs).
    chains=[("LOHS",["LOHS_5H","BASE","LOHS_25H","LOHS_50H","ECONOMIC_ONLY"]),
            ("UNMET",["UNMET_0.01PCT","UNMET_0.1PCT","UNMET_0.5PCT","BASE"]),
            ("EMISSIONS",["CO2CAP_0","CO2CAP_5","CO2CAP_10","CO2CAP_20","CO2CAP_30","BASE"]),
            ("CF_MAX",["BASE","CF_MAX90","CF_MAX100"]),
            ("CURTAIL",["BASE","CURTAIL_65PCT","CURTAIL_75PCT","NO_CURTAIL_CAP"])]
    rows=[]
    for name,chain in chains:
        for arch in ARCHITECTURES:
            if name=="CURTAIL" and arch in GRID:continue
            q=df[df.architecture==arch].set_index("condition")
            for tight,relax in zip(chain,chain[1:]):
                a,b=q.loc[tight],q.loc[relax]
                ok=not bool(a.feasible) or (bool(b.feasible) and b.real_annual_cost_usd<=a.real_annual_cost_usd+1e-5)
                rows.append(dict(chain=name,architecture=arch,tighter=tight,relaxed=relax,
                                 tighter_feasible=bool(a.feasible),relaxed_feasible=bool(b.feasible),
                                 tighter_cost=a.real_annual_cost_usd,relaxed_cost=b.real_annual_cost_usd,
                                 pass_check=bool(ok)))
    return pd.DataFrame(rows)

def export_tables(out,mapping,targets,final,done,quick):
    previous=pd.read_csv(REF/"scenario_status.csv",float_precision="round_trip")
    old=previous[~previous.benchmark].set_index(["group","condition","architecture"])
    rows=[]
    for item in mapping:
        tid=item["target_id"];q=final[tid];r=dict(item);r.update(q["metrics"]);r["completed"]=True
        r["mode"]="SMOKE_ONLY" if quick else "RESEARCH"
        for k,v in q["case"].items():
            if k!="architecture":r["case_"+k]=v
        k=(r["group"],r["condition"],r["architecture"])
        if k in old.index:
            o=old.loc[k]
            r.update(v61_case_id=o.case_id,v61_feasible=bool(o.feasible),v61_cost_usd=o.real_annual_cost_usd,
                     v61_lcoh_usd_per_kg=o.lcoh_usd_per_kg,v61_lohs=o.loss_of_hydrogen_supply_hours)
            # Numerical tolerance accounts for last-bit variation between compiled engines.
            if bool(o.feasible) and (not r["feasible"] or r["real_annual_cost_usd"]>o.real_annual_cost_usd+1e-4):
                raise RuntimeError("Lost v6.1 feasible incumbent: "+str(k))
        rows.append(r)
    df=pd.DataFrame(rows)
    atomic_csv(out/"scenario_status.csv",df);atomic_csv(out/"all_scenarios_summary.csv",df)
    b=df[df.group=="baseline"];atomic_csv(out/"baseline_architecture_summary.csv",b)
    mono=monotonic_checks(df);atomic_csv(out/"nested_constraint_checks.csv",mono)
    if not mono.pass_check.all():raise RuntimeError("Nested feasibility/cost monotonicity check failed; see nested_constraint_checks.csv")
    sel,bed,curves=hbed_rows(df,all_conditions())
    for t in (sel,bed,curves):t["mode"]="SMOKE_ONLY" if quick else "RESEARCH"
    atomic_csv(out/"architecture_selection.csv",sel);atomic_csv(out/"hbed_summary.csv",bed);atomic_csv(out/"hbed_cost_curves.csv",curves)
    dc,db=distance_loss_rows(df,all_conditions())
    atomic_csv(out/"distance_loss_cost_curves.csv",dc);atomic_csv(out/"distance_loss_hbed_brackets.csv",db)
    price=sel[sel.group=="price"].copy()
    lookup={c.name:c.price for c in all_conditions() if c.group=="price"}
    price["price_usd_per_kwh"]=price.condition.map(lookup)
    price=price.sort_values("price_usd_per_kwh");price["gap_grid_minus_offgrid"]=price.grid_cost_zero_usd-price.offgrid_cost_usd
    atomic_csv(out/"electricity_price_comparison.csv",price)
    brackets=[]
    for a,z in zip(price.to_dict("records"),price.to_dict("records")[1:]):
        if a["status"]==z["status"]=="ok" and a["gap_grid_minus_offgrid"]<0<=z["gap_grid_minus_offgrid"]:
            brackets.append(dict(lower_price=a["price_usd_per_kwh"],upper_price=z["price_usd_per_kwh"],status="sampled sign-change; not exact root"))
    atomic_csv(out/"critical_price_brackets.csv",pd.DataFrame(brackets,columns=["lower_price","upper_price","status"]))
    delta=bed.copy()
    for k,g in [("baseline","baseline"),("economic","economic")]:
        ref=bed[bed.group==g][["gecc_usd_per_km","hbed_km"]].rename(columns={"hbed_km":k+"_hbed_km"})
        delta=delta.merge(ref,on="gecc_usd_per_km",how="left",validate="many_to_one")
        delta["delta_vs_"+k+"_km"]=delta.hbed_km-delta[k+"_hbed_km"]
    atomic_csv(out/"reviewer_hbed_deltas.csv",delta)
    # New warm-start seed variability is separate from original v6.1 matched-budget benchmark.
    r=[]
    for seed in range(42,47):
        ss=[q for q in done.values() if q["group"]=="baseline" and q["optimizer"]["algorithm"]=="pso" and q["optimizer"]["seed"]==seed]
        g=[q for q in ss if q["architecture"] in GRID and q["metrics"]["feasible"]];o=[q for q in ss if q["architecture"] in OFFGRID and q["metrics"]["feasible"]]
        for gecc in (8000,15000,25000,40000):
            a=min(g,key=lambda q:q["metrics"]["real_annual_cost_usd"]) if g else None
            z=min(o,key=lambda q:q["metrics"]["real_annual_cost_usd"]) if o else None
            r.append(dict(seed=seed,gecc_usd_per_km=gecc,completed_architectures=len(ss),
                          grid_architecture=a["architecture"] if a else None,offgrid_architecture=z["architecture"] if z else None,
                          hbed_km=max(0,(z["metrics"]["real_annual_cost_usd"]-a["metrics"]["real_annual_cost_usd"])/(gecc*crf(.06,20)+200.)) if a and z and len(ss)==6 else None))
    seeds=pd.DataFrame(r);atomic_csv(out/"warm_seed_hbed.csv",seeds)
    seed_stats=seeds.groupby("gecc_usd_per_km").hbed_km.agg(["count","min","mean","max","std"]).reset_index()
    atomic_csv(out/"warm_seed_hbed_summary.csv",seed_stats)
    for name in ("optimizer_benchmark_summary.csv","optimizer_benchmark_runs.csv","paired_seed_hbed_summary.csv"):
        atomic_csv(out/("v61_original_"+name),pd.read_csv(REF/name))
    return df,mono

def publication_plots(out):
    make_plots(out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder=out/"figures";folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    p=pd.read_csv(out/"electricity_price_comparison.csv").sort_values("price_usd_per_kwh")
    q=p[p.status=="ok"]
    fig,ax=plt.subplots(figsize=(6.8,4))
    ax.plot(q.price_usd_per_kwh,q.grid_cost_zero_usd/1000,"o-",label="Grid envelope",color="#1c528c")
    ax.plot(q.price_usd_per_kwh,q.offgrid_cost_usd/1000,"s-",label="Off-grid envelope",color="#a75426")
    ax.set(xlabel="Grid electricity price (USD/kWh)",ylabel="Annual cost (kUSD/year)");ax.legend();fig.tight_layout()
    for ext in ("png","pdf"):fig.savefig(folder/f"price_cost_envelope.{ext}",dpi=300)
    plt.close(fig)
    h=pd.read_csv(out/"hbed_summary.csv")
    q=h[(h.group=="price")&(h.status=="ok")].copy();q["price"]=q.condition.str.split("_").str[-1].astype(float)
    fig,ax=plt.subplots(figsize=(6.8,4))
    for gecc,z in q.groupby("gecc_usd_per_km"):
        z=z.sort_values("price");ax.plot(z.price,z.hbed_km,"o-",label=f"{gecc/1000:g} kUSD/km")
    ax.set(xlabel="Grid electricity price (USD/kWh)",ylabel="H-BED (km)");ax.legend();fig.tight_layout()
    for ext in ("png","pdf"):fig.savefig(folder/f"price_hbed.{ext}",dpi=300)
    plt.close(fig)

def main(argv=None):
    global REF
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list",action="store_true");p.add_argument("--quick",action="store_true",help="4 x 2 smoke only; separate outputs")
    p.add_argument("--population",type=int,default=DEFAULT_POPULATION);p.add_argument("--iterations",type=int,default=DEFAULT_ITERATIONS)
    p.add_argument("--out",type=Path);p.add_argument("--max-runs",type=int,help="Stop safely after N newly completed refinement runs")
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args(argv)
    if a.population<4 or a.iterations<1 or (a.max_runs is not None and a.max_runs<0):p.error("Invalid settings")
    targets,mapping,runs=build_plan(a.quick,a.population,a.iterations)
    print(f"v{VERSION} | engine={ACCELERATION} | {'SMOKE ONLY' if a.quick else 'RESEARCH'} | {len(targets)} physical cases; {len(mapping)} mappings; {len(runs)} refinement runs",flush=True)
    for g,n in pd.DataFrame(runs.values()).groupby("group").size().items():print(f"  refinement {g:20s} {n:4d}")
    if a.list:return
    REF=ROOT/("reference_v6_1_smoke" if a.quick else "reference_v6_1")
    if not (REF/"provenance.json").is_file():raise SystemExit("Fresh MERRA-2 reference missing. Run run_merra2_2025.py first.")
    out=(a.out or (ROOT/"outputs_v6_2_merra2_2025_smoke" if a.quick else DEFAULT_OUTPUT)).resolve()
    if out==ROOT or ROOT in out.parents and out.parts[len(ROOT.parts)] in ("inputs","legacy","reference_v6_1","reference_v6_1_smoke","historical_previous_profile","validation"):
        p.error("Choose a dedicated new output directory")
    # Explicitly prevent writing anywhere in v6.1 results.
    if any(x.lower().startswith("outputs_v6_1") for x in out.parts):p.error("v6.1 is read-only; choose a distinct v6.2 folder")
    base=load_profiles(DEFAULT_PROFILE);pool=initial_pool(a.quick);by=pool_by_arch(pool)
    original_manifest=read_json(REF/"run_manifest.json")
    if sha(DEFAULT_PROFILE)!=original_manifest["context"]["profiles_sha256"]:raise RuntimeError("Profile differs from v6.1")
    for f in ("h2_model_v6.py","h2_dispatch_native.c","h2_scenarios_v6.py"):
        if sha(ROOT/f)!=original_manifest["context"]["source_sha256"][f]:raise RuntimeError("Unchanged physical model/source hash mismatch: "+f)
    context=safe(dict(version=VERSION,quick=a.quick,engine=ACCELERATION,population=4 if a.quick else a.population,
                 iterations=2 if a.quick else a.iterations,source_sha256={f:sha(ROOT/f) for f in SOURCE_FILES},
                 profile_sha256=sha(DEFAULT_PROFILE),reference_sha256={f.name:sha(f) for f in REF.iterdir() if f.is_file()},
                 targets_sha256=digest(targets),mapping_sha256=digest(mapping),runs_sha256=digest(runs)))
    ctx=digest(context);out.mkdir(parents=True,exist_ok=True);mp=out/"run_manifest.json"
    if mp.exists():
        if read_json(mp).get("context")!=context:raise SystemExit("Manifest changed; use new dedicated output directory. Existing results preserved.")
    else:
        if any(out.iterdir()):raise SystemExit("Output folder not empty and missing v6.2 manifest.")
        atomic_json(mp,dict(context=context,description="MERRA-2 2025 candidate-seeded refinement; new v6.1 reference on identical new inputs"))
    atomic_csv(out/"scenario_index.csv",pd.DataFrame(mapping))
    screens={}
    for i,(tid,payload) in enumerate(targets.items(),1):
        screens[tid]=screen_target(out,tid,payload,base,by,ctx)
        if i%30==0 or i==len(targets):print(f"  [SCREEN {i}/{len(targets)}] initial candidate screening",flush=True)
    done={}
    # All completed runs are verified before adding a new one.
    for rid,r in runs.items():
        key=digest(dict(context=ctx,run=r,screen=screens[r["target_id"]]))
        q=read_run(out,rid,key)
        if q:done[rid]=q
    write_run_status(out,runs,done)
    new=0
    for i,(rid,r) in enumerate(runs.items(),1):
        if rid in done:continue
        if a.max_runs is not None and new>=a.max_runs:
            print(f"Stopped by --max-runs: {len(done)}/{len(runs)}; rerun same command to resume.",flush=True);return
        tid=r["target_id"]
        print(f"[REFINE {i}/{len(runs)}] {r['condition']} | {r['architecture']} | {r['optimizer']['algorithm']} seed {r['optimizer']['seed']}",flush=True)
        q=refine(out,r,targets[tid],base,screens[tid],ctx);done[rid]=q;new+=1
        print(f"    Committed | feasible={q['metrics']['feasible']} | annual cost={q['metrics']['real_annual_cost_usd']:,.2f}",flush=True)
        write_run_status(out,runs,done)
    final_pool=pool+[dict(architecture=q["architecture"],origin="v6.2:"+rid,x=q["x"]) for rid,q in sorted(done.items())]
    by_final=pool_by_arch(final_pool);final_sig=digest(dict(context=ctx,pool=final_pool))
    atomic_csv(out/"complete_candidate_library.csv",pd.DataFrame([dict(origin=z["origin"],architecture=z["architecture"],**dict(zip(X_NAMES,z["x"]))) for z in final_pool]))
    final={}
    for i,(tid,payload) in enumerate(targets.items(),1):
        final[tid]=final_record(out,tid,payload,base,by_final,final_sig,screens[tid])
        if i%10==0 or i==len(targets):print(f"  [FINAL {i}/{len(targets)}] common-pool selected designs + audited hourly records",flush=True)
    df,mono=export_tables(out,mapping,targets,final,done,a.quick)
    if not a.no_plots:publication_plots(out)
    atomic_json(out/"completion_status.json",safe(dict(completed=True,mode="SMOKE_ONLY" if a.quick else "RESEARCH",
               initial_candidates=len(pool),refinement_runs=len(done),target_cases=len(final),mappings=len(df),
               final_pool_candidates=len(final_pool),initial_screen_evaluations=sum(q["candidates_evaluated"] for q in screens.values()),
               refinement_evaluations=sum(q["objective_evaluations"] for q in done.values()),
               final_screen_evaluations=sum(q["metrics"]["candidate_evaluations"] for q in final.values()),
               physical_audits_passed=sum(q["audit"]["physical_pass"] for q in final.values()),nested_checks_passed=int(mono.pass_check.sum()))))
    print(f"COMPLETE | {len(done)} refinements, {len(final)} verified cases | {out}",flush=True)
    if a.quick:print("SMOKE ONLY; do not use for publication.",flush=True)

if __name__=="__main__":main()
