"""Independent reconstruction of the active profiles from original resource exports."""
import csv, io, json, sys, tempfile, math
from datetime import datetime, timedelta
from pathlib import Path
from .paths import INPUTS, ENGINE, sha, verify_engine

def reconstruct():
    sys.path.insert(0, str(ENGINE))
    # The original parser is part of the byte-exact archived engine.
    from prepare_merra2_inputs import source, COLS, START, N
    pm, pt, pr, pv = source(INPUTS / "pv_source_merra2_2025.csv")
    wm, wt, wr, wind = source(INPUTS / "wind_source_merra2_2025.csv")
    assert pt == wt
    assert (pm["params"]["tilt"],pm["params"]["azim"],pm["params"]["system_loss"]) == ("35","180","0.1")
    assert (wm["params"]["height"],wm["params"]["turbine"]) == ("80","Vestas V90 3000")
    with (INPUTS/"demand_tariff.csv").open(newline="", encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    assert [int(r["hour"]) for r in rows] == list(range(N))
    # The source H2 vector is also independently checked against the reference.
    with (INPUTS/"h2_demand_original.csv").open(newline="", encoding="utf-8-sig") as f:
        original=list(csv.DictReader(f))
    assert len(original)==N
    import importlib.util
    spec=importlib.util.spec_from_file_location("hbed_demand_generator",ENGINE/"validation/reproduce_demand.py")
    generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
    demand=generator.generate_scenario("S2",generator.profiles["S2"])
    max_demand_error=max(abs(float(next(iter(o.values())))-float(v)) for o,v in zip(original,demand))
    assert len(demand)==N and max_demand_error<1e-10
    assert max(abs(float(next(iter(o.values())))-float(r["h2_demand_kg"])) for o,r in zip(original,rows)) < 1e-10
    a,b=io.StringIO(newline=""),io.StringIO(newline="")
    w=csv.DictWriter(a,fieldnames=COLS,lineterminator="\n");w.writeheader()
    mw=csv.DictWriter(b,fieldnames=["hour","representative_local_hour","source_utc","actual_source_local_hour","cyclic_boundary_wrap"],lineterminator="\n");mw.writeheader()
    for i,r in enumerate(rows):
        j=(i-3)%N
        w.writerow(dict(r,pv_kwh_per_kwp=pr[j]["electricity"],wind_kwh_per_kw=wr[j]["electricity"]))
        mw.writerow(dict(hour=i,representative_local_hour=(START+timedelta(hours=i)).isoformat(" "),source_utc=pt[j].isoformat(" "),actual_source_local_hour=(pt[j]+timedelta(hours=3)).isoformat(" "),cyclic_boundary_wrap=i<3))
    assert a.getvalue().encode()==(INPUTS/"profiles.csv").read_bytes(),"Normalized profiles do not reproduce byte-for-byte"
    assert b.getvalue().encode()==(INPUTS/"resource_time_mapping.csv").read_bytes(),"Time mapping does not reproduce byte-for-byte"
    meta=json.loads((INPUTS/"provenance.json").read_text(encoding="utf-8"))
    for name,key in (("pv_source_merra2_2025.csv","pv_original_sha256"),("wind_source_merra2_2025.csv","wind_original_sha256"),("profiles.csv","profiles_sha256"),("resource_time_mapping.csv","mapping_sha256")):
        assert sha(INPUTS/name)==meta[key],f"{name} provenance mismatch"
    assert math.isclose(math.fsum(pv),1612.559,abs_tol=1e-8)
    assert math.isclose(math.fsum(wind),2377.736,abs_tol=1e-8)
    return {"hours":N,"pv_annual_kwh_per_kwp":math.fsum(pv),"wind_annual_kwh_per_kw":math.fsum(wind),"demand_kg":math.fsum(float(r["h2_demand_kg"]) for r in rows),"cyclic_boundary_hours":3,"demand_generator_max_error_kg":max_demand_error,"profiles_sha256":meta["profiles_sha256"],"status":"PASS"}

if __name__ == "__main__":
    verify_engine()
    print(json.dumps(reconstruct(),indent=2))
