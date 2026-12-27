#!/usr/bin/env python3
"""One entry point for the upgraded MERRA-2 input: v6.1 all -> new reference -> v6.2."""
from pathlib import Path
import argparse, json, shutil, tempfile
import pandas as pd
import numpy as np
import hydrogen_grid_extension_v6 as v61
import hydrogen_grid_extension_v6_2 as v62
from h2_optimize_v6 import Optimizer
from h2_model_v6 import X_NAMES,ARCHITECTURES
from h2_refine_v62 import atomic_json,atomic_csv

ROOT=Path(__file__).resolve().parent
PROFILE=ROOT/"inputs"/"profiles.csv"
FILES=("baseline_architecture_summary.csv","distance_loss_hbed_brackets.csv","hbed_summary.csv",
       "optimizer_benchmark_runs.csv","optimizer_benchmark_summary.csv","paired_seed_hbed_summary.csv",
       "run_manifest.json","scenario_status.csv")

def validate_input():
    p=json.loads((ROOT/"inputs/provenance.json").read_text(encoding="utf-8"))
    for f,k in (("profiles.csv","profiles_sha256"),("pv_source_merra2_2025.csv","pv_original_sha256"),
                ("wind_source_merra2_2025.csv","wind_original_sha256"),("resource_time_mapping.csv","mapping_sha256")):
        if v62.sha(ROOT/"inputs"/f)!=p[k]:raise RuntimeError("Input hash mismatch: "+f)
    v61.load_profiles(PROFILE)

def validate_reference(ref,quick):
    p=json.loads((ref/"provenance.json").read_text(encoding="utf-8"))
    if p["quick"]!=quick or p["profiles_sha256"]!=v62.sha(PROFILE):raise RuntimeError("Reference/profile or research/smoke mismatch")
    for f,h in p["reference_file_sha256"].items():
        if v62.sha(ref/f)!=h:raise RuntimeError("Fresh reference file hash mismatch: "+f)
    return p

def prepare_reference(out,ref,quick):
    """Only complete, verified fresh v6.1 jobs can seed v6.2."""
    manifest=json.loads((out/"run_manifest.json").read_text(encoding="utf-8"))
    ctx=manifest["context"]
    if ctx["quick"]!=quick or ctx["profiles_sha256"]!=v62.sha(PROFILE):raise RuntimeError("Wrong source run/profile")
    if any(v62.sha(ROOT/f)!=h for f,h in ctx["source_sha256"].items()):raise RuntimeError("Source hash mismatch")
    opt=Optimizer(**ctx["base_optimizer"])
    lookup,index=v61.plan(opt,ctx,quick)
    have=set(p.parent.name for p in (out/"cases").glob("*/result.json")) if (out/"cases").exists() else set()
    missing=set(lookup)-have
    if missing:
        print(f"[REFERENCE] {len(lookup)-len(missing)}/{len(lookup)} v6.1 cases complete. Re-run the same command to resume.",flush=True)
        return False
    status=pd.read_csv(out/"scenario_status.csv",float_precision="round_trip")
    if not status.completed.all() or set(status.case_id)!=set(lookup) or len(status)!=len(index):raise RuntimeError("Incomplete/faulty reference status")
    if ref.exists():
        validate_reference(ref,quick);return True
    rows=[]
    first=index.drop_duplicates("case_id").set_index("case_id")
    for jid in lookup:
        q=v61.read_completed(out,jid,verify=True);m=q["metrics"];r=first.loc[jid]
        if not q["audit"]["physical_pass"] or (m["feasible"] and not q["audit"]["cyclic_pass"]):raise RuntimeError("Reference audit failure: "+jid)
        rows.append(dict(case_id=jid,architecture=m["architecture"],group=r.group,condition=r.condition,
            algorithm=m["algorithm"],seed=m["seed"],population=m["population"],iterations=m["iterations"],
            **{k:m[k] for k in X_NAMES},real_annual_cost_usd=m["real_annual_cost_usd"],feasible=m["feasible"],constraint_violation=m["constraint_violation"]))
    if not quick and len(rows)!=384:raise RuntimeError("Expected 384 research reference designs")
    if set(r["architecture"] for r in rows)!=set(ARCHITECTURES):raise RuntimeError("Missing architecture")
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="reference_build_") as tmp:
        stage=Path(tmp)/"reference";stage.mkdir()
        for name in FILES:shutil.copy2(out/name,stage/name)
        atomic_csv(stage/"candidate_library.csv",pd.DataFrame(rows))
        checks={f.name:v62.sha(f) for f in stage.iterdir() if f.is_file()}
        atomic_json(stage/"provenance.json",dict(quick=quick,profiles_sha256=v62.sha(PROFILE),candidates=len(rows),
            original_mappings=len(index),model_engine=ctx["engine"],candidate_library_sha256=checks["candidate_library.csv"],
            reference_file_sha256=checks,archive_prior_audit=f"{len(rows)}/{len(rows)} fresh cases verified against new MERRA-2 inputs; all case hashes checked"))
        stage.rename(ref)
    print(f"[REFERENCE] {len(rows)} new designs verified and published in {ref.name}",flush=True)
    return True

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick",action="store_true",help="SMOKE only (4x2); never publication results")
    p.add_argument("--list",action="store_true")
    p.add_argument("--baseline-only",action="store_true",help="Run only six v6.1 baseline cases; subsequently resume full plan")
    p.add_argument("--max-v61-cases",type=int)
    p.add_argument("--max-v62-runs",type=int)
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args(argv)
    for n in (a.max_v61_cases,a.max_v62_runs):
        if n is not None and n<0:p.error("Limits must be nonnegative")
    validate_input()
    out=ROOT/("outputs_v6_1_merra2_2025_smoke" if a.quick else "outputs_v6_1_merra2_2025")
    ref=ROOT/("reference_v6_1_smoke" if a.quick else "reference_v6_1")
    out62=ROOT/("outputs_v6_2_merra2_2025_smoke" if a.quick else "outputs_v6_2_merra2_2025")
    opt=Optimizer(population=4 if a.quick else 40,iterations=2 if a.quick else 200)
    jobs,index=v61.plan(opt,{"plan_only":True},a.quick)
    print(f"[PLAN] v6.1 {len(jobs)} distinct cases / {len(index)} mappings; v6.2 refinement follows.",flush=True)
    if a.list:
        v62.main(["--list"]+(["--quick"] if a.quick else []));return
    if a.baseline_only or not ref.exists():
        print("[STAGE 1] New v6.1 analysis; historical design vectors used only as optimizer seeds, no old result reuse.",flush=True)
        args=["--groups","baseline" if a.baseline_only else "all","--profiles",str(PROFILE),"--out",str(out)]
        if a.quick:args+=["--quick"]
        if a.no_plots:args+=["--no-plots"]
        if a.max_v61_cases is not None:args+=["--max-cases",str(a.max_v61_cases)]
        v61.main(args)
        if a.baseline_only:return
        if not prepare_reference(out,ref,a.quick):return
    else:validate_reference(ref,a.quick)
    print("[STAGE 2] New v6.2 refinement + common candidate pool.",flush=True)
    args=["--out",str(out62)]
    if a.quick:args+=["--quick"]
    if a.no_plots:args+=["--no-plots"]
    if a.max_v62_runs is not None:args+=["--max-runs",str(a.max_v62_runs)]
    v62.main(args)
if __name__=="__main__":main()
