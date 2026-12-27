"""Read-only audit of signed source, archived inputs, tables, cases and raw history."""
import json, hashlib, zipfile, tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from .paths import ROOT, PUBLISHED, verify_engine, manifest, sha
from .inputs import reconstruct
from .tables import export

def digest(x):return hashlib.sha256(x).hexdigest()
def check_trace(d,m,residuals):
    assert len(d)==8760 and np.array_equal(d.hour.to_numpy(),np.arange(8760))
    def ck(name,v,tol):
        v=float(np.max(np.abs(v)));assert np.isfinite(v) and v<=tol,(name,v,tol)
        residuals[name]=max(residuals.get(name,0.),v)
    ck("service_hourly",d.h2_demand_kg-d.h2_supplied_kg-d.h2_unmet_kg,1e-7)
    ck("H2_hourly",d.tank_start_kg+d.h2_produced_kg-d.h2_supplied_kg-d.tank_soc_kg,1e-7)
    ck("tank_continuity",d.tank_soc_kg.iloc[:-1].to_numpy()-d.tank_start_kg.iloc[1:].to_numpy(),1e-7)
    ck("battery_continuity",d.batt_soc_kwh.iloc[:-1].to_numpy()-d.batt_start_kwh.iloc[1:].to_numpy(),1e-7)
    ck("AC_hourly",d.pv_gen_kwh+d.wind_gen_kwh+d.grid_bus_kwh+d.diesel_gen_kwh+d.batt_discharge_ac_kwh-d.elz_kwh-d.aux_kwh-d.compression_kwh-d.batt_charge_ac_kwh-d.renewable_curtail_kwh-d.diesel_dump_kwh,1e-7)
    ck("battery_hourly",d.batt_start_kwh+m.case_eta_charge*d.batt_charge_ac_kwh-d.batt_discharge_ac_kwh/m.case_eta_discharge-d.batt_soc_kwh,1e-7)
    ck("demand_totals",d.h2_demand_kg.sum()-m.annual_h2_kg,1e-5)
    ck("served_totals",d.h2_supplied_kg.sum()-m.annual_h2_served_kg,1e-5)
    ck("unmet_totals",d.h2_unmet_kg.sum()-m.annual_unmet_h2_kg,1e-5)
    ck("terminal_h2",d.tank_soc_kg.iloc[-1]-d.tank_start_kg.iloc[0],max(m.cyclic_h2_tolerance_kg,1e-6))
    ck("terminal_batt",d.batt_soc_kwh.iloc[-1]-d.batt_start_kwh.iloc[0],max(m.cyclic_batt_tolerance_kwh,1e-6))
    ck("LOHS",int((d.h2_unmet_kg>1e-6).sum())-m.loss_of_hydrogen_supply_hours,0)
    ck("grid_cost",(d.grid_import_kwh*d.grid_price_usd_per_kwh).sum()-m.annual_grid_electricity_cost_usd,1e-5)
    ck("co2",d.grid_import_kwh.sum()*m.case_grid_ef+d.diesel_gen_kwh.sum()*m.case_diesel_fuel_l_per_kwh*m.case_diesel_ef-m.co2_kg,1e-5)
    ck("LCOH",m.real_annual_cost_usd/m.annual_h2_served_kg-m.lcoh_usd_per_kg,1e-8)

def verify_archive(path,summary):
    count=0;refinements=0;hashes=0;residuals={}
    expected=json.loads((ROOT/"docs/full_archive_manifest.json").read_text())
    path=Path(path)
    assert path.stat().st_size==expected["size_bytes"],"Complete raw archive size differs"
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==expected["sha256"],"Complete raw archive hash differs"
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        prefixes=[x[:-len("run_manifest.json")] for x in names if x.endswith("run_manifest.json") and x.count("/")==1 and x[:-len("run_manifest.json")]+"completion_status.json" in names]
        if len(prefixes)!=1:raise ValueError("Expected one complete research output directory")
        pre=prefixes[0]; assert json.loads(z.read(pre+"run_manifest.json"))["context"]==manifest()
        for f in (PUBLISHED/"data").glob("*"):
            if pre+f.name in names:assert f.read_bytes()==z.read(pre+f.name),f.name
        for raw,alias in [("v61_original_optimizer_benchmark_runs.csv","matched_budget_benchmark_runs.csv"),("v61_original_optimizer_benchmark_summary.csv","matched_budget_benchmark_summary.csv"),("v61_original_paired_seed_hbed_summary.csv","independent_seed_hbed_summary.csv")]:
            assert z.read(pre+raw)==(PUBLISHED/"data"/alias).read_bytes(),alias
        for m in summary.itertuples():
            folder=pre+"cases/"+m.target_id+"/"
            d=json.loads(z.read(folder+"result.json"))
            assert d["completed"] and d["audit"]["physical_pass"] and d["audit"]["cyclic_pass"] and all(d["audit"]["checks"].values())
            assert d["score"]<=d["initial_score"]
            for name,value in d["hashes"].items():
                assert digest(z.read(folder+name))==value,(folder,name)
                hashes+=1
            check_trace(pd.read_csv(z.open(folder+"hourly_timeseries.csv")),m,residuals);count+=1
            if count%100==0:print(f"[AUDIT] {count} complete hourly records",flush=True)
        for n in sorted(x for x in names if "/refinement_runs/" in x and x.endswith("/result.json")):
            d=json.loads(z.read(n));assert d["completed"] and d["objective_evaluations"]==12040 and d["score"]<=d["start_score"]
            assert digest(z.read(n.rsplit("/",1)[0]+"/convergence.csv"))==d["convergence_sha256"]
            refinements+=1
    assert (count,refinements,hashes)==(338,180,2366),(count,refinements,hashes)
    return dict(cases=count,hourly_rows=count*8760,case_file_hashes=hashes,refinement_histories=refinements,maximum_residuals=residuals)

def verify(full_archive=None):
    verify_engine();profile=reconstruct()
    p=PUBLISHED/"data";status=json.loads((p/"completion_status.json").read_text())
    assert status["completed"] and status["mode"]=="RESEARCH"
    assert (status["initial_candidates"],status["refinement_runs"],status["target_cases"],status["mappings"],status["final_pool_candidates"],status["physical_audits_passed"],status["nested_checks_passed"])==(384,180,338,642,564,338,96)
    a=pd.read_csv(p/"all_scenarios_summary.csv");un=a.drop_duplicates("target_id")
    assert len(a)==642 and len(un)==338 and int(un.feasible.sum())==314
    assert un.physical_audit_pass.all() and un.cyclic_converged.all()
    assert pd.read_csv(p/"nested_constraint_checks.csv").pass_check.all()
    assert len(pd.read_csv(p/"complete_candidate_library.csv"))==564
    # Compare all recomputed numerical table rows to the actual submitted LaTeX.
    with tempfile.TemporaryDirectory() as tmp:assert export(p,tmp,check=True)==10
    b=pd.read_csv(p/"baseline_architecture_summary.csv");baseline_residuals={};file_hashes=0
    for m in b.itertuples():
        f=PUBLISHED/"baseline_hourly"/m.architecture;d=json.loads((f/"result.json").read_text())
        for n,h in d["hashes"].items():
            assert sha(f/n)==h,(m.architecture,n);file_hashes+=1
        assert d["audit"]["physical_pass"] and d["audit"]["cyclic_pass"];check_trace(pd.read_csv(f/"hourly_timeseries.csv"),m,baseline_residuals)
    h=pd.read_csv(p/"hbed_summary.csv");base=h[h.group.eq("baseline")]
    assert np.isclose(base[base.gecc_usd_per_km.eq(40000)].hbed_km.iloc[0],47.687336,atol=1e-5)
    assert np.isclose(base[base.gecc_usd_per_km.eq(25000)].hbed_km.iloc[0],73.894943,atol=1e-5)
    q=pd.read_csv(p/"critical_price_brackets.csv");assert list(q[["lower_price","upper_price"]].iloc[0])==[.21,.22]
    result=dict(status="PASS",profile=profile,table_rows_reproduced=10,final_cases=len(un),feasible_cases=int(un.feasible.sum()),diagnostic_cases=int((~un.feasible).sum()),baseline_hourly_rows=len(b)*8760,baseline_file_hashes=file_hashes,baseline_maximum_residuals=baseline_residuals)
    if full_archive:result["full_archive"]=verify_archive(full_archive,un)
    # The original first-stage reference snapshot was not supplied in its entirety.
    result["qualification"]="The complete original first-stage reference byte snapshot is not available; final evidence, exported first-stage tables, source and profile hashes are verified independently."
    print(json.dumps(result,indent=2),flush=True)
    return result
