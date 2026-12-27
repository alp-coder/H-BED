"""Rebuild the model's 8760-hour input from the archived original MERRA-2 exports.
The model is a representative circular year in Turkey local time (UTC+3).
Only the 3-hour boundary is cyclically wrapped; all source data remain available.
No re-scaling, interpolation, injection of new meteorological values or second loss.
"""
from pathlib import Path
from datetime import datetime,timedelta
import csv, hashlib, json, math

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"inputs"
OLD=ROOT/"historical_previous_profile"
N=8760
COLS=["hour","h2_demand_kg","pv_kwh_per_kwp","wind_kwh_per_kw","grid_price_usd_per_kwh"]
START=datetime(2025,1,1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        header=[next(f) for _ in range(3)]
        meta=json.loads(header[2].removeprefix("# "))
        reader=csv.DictReader(f)
        if reader.fieldnames!=["time","electricity"]:raise ValueError(f"Unexpected columns: {path}")
        rows=list(reader)
    p=meta["params"];u=meta["units"]
    if (p["dataset"],p["date_from"],p["date_to"],p["capacity"],u["time"],u["electricity"])!=("merra2","2025-01-01","2025-12-31","1","UTC","kW"):
        raise ValueError(f"Incompatible source metadata: {path}")
    if abs(float(p["lat"])-40.0549886)>1e-9 or abs(float(p["lon"])-26.9278292)>1e-9:raise ValueError("Wrong coordinates")
    if len(rows)!=N:raise ValueError("Expected exactly 8760 rows")
    dates=[datetime.fromisoformat(r["time"]) for r in rows]
    if dates!=[START+timedelta(hours=i) for i in range(N)]:raise ValueError("Missing, duplicate or unordered UTC time")
    vals=[float(r["electricity"]) for r in rows]
    if not all(math.isfinite(v) and 0<=v<=1 for v in vals):raise ValueError("Invalid normalized output")
    return meta,dates,rows,vals

def build():
    pv=INPUT/"pv_source_merra2_2025.csv";wt=INPUT/"wind_source_merra2_2025.csv"
    pm,pt,pr,pvnum=source(pv);wm,wtimes,wr,wnum=source(wt)
    assert pt==wtimes
    assert pm["params"]["tilt"]=="35" and pm["params"]["azim"]=="180" and pm["params"]["system_loss"]=="0.1"
    assert wm["params"]["height"]=="80" and wm["params"]["turbine"]=="Vestas V90 3000"
    prev=OLD/"profiles.csv"
    with prev.open(newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f); assert reader.fieldnames==COLS
        old=list(reader)
    assert [int(r["hour"]) for r in old]==list(range(N))
    # Keep the demand and TOU series in their local-hour order. Rotate both UTC
    # resource series +3 hours on the cyclic representative-year index.
    # True 2025 local boundary would require 2024-12-31 UTC 21:00--23:00,
    # which are not supplied. Use the last three supplied hours explicitly.
    with (INPUT/"profiles.csv").open("w",newline="",encoding="utf-8") as f, (INPUT/"resource_time_mapping.csv").open("w",newline="",encoding="utf-8") as g:
        writer=csv.DictWriter(f,fieldnames=COLS,lineterminator="\n");writer.writeheader()
        mw=csv.DictWriter(g,fieldnames=["hour","representative_local_hour","source_utc","actual_source_local_hour","cyclic_boundary_wrap"],lineterminator="\n");mw.writeheader()
        for i,r in enumerate(old):
            j=(i-3)%N
            writer.writerow(dict(r,pv_kwh_per_kwp=pr[j]["electricity"],wind_kwh_per_kw=wr[j]["electricity"]))
            mw.writerow(dict(hour=i,representative_local_hour=(START+timedelta(hours=i)).isoformat(" "),source_utc=pt[j].isoformat(" "),actual_source_local_hour=(pt[j]+timedelta(hours=3)).isoformat(" "),cyclic_boundary_wrap=i<3))
    pvy=math.fsum(pvnum);wy=math.fsum(wnum)
    provenance=dict(hours=N,demand_kg=math.fsum(float(r["h2_demand_kg"]) for r in old),
      pv_yield_kwh_per_kwp=pvy,wind_yield_kwh_per_kw=wy,
      pv_daily_kwh_per_kwp=pvy/365,wind_daily_kwh_per_kw=wy/365,
      pv_capacity_factor=pvy/N,wind_capacity_factor=wy/N,
      pv_source_metadata=pm,wind_source_metadata=wm,pv_original_sha256=sha(pv),wind_original_sha256=sha(wt),
      dataset="Renewables.ninja MERRA-2 2025, both point profiles uncorrected (filenames supplied by author)",
      time_alignment="Both UTC sequences cyclically rotated +3 hours to match model local-hour demand and tariff; source UTC hours are preserved in resource_time_mapping.csv. First three model hours use final three supplied UTC hours (representative cyclic year, not exact local calendar boundary). No other change.",
      normalization="1 kW hourly average output = kWh over one hour per 1 kWp PV or 1 kW wind. No division by 1000; no additional PV derating.",
      demand_provenance="Original 8760 synthetic H2-demand series retained, same hour order and values; not measurements.",
      tariff_provenance="Original local-hour TOU tariff retained; no prices or costs modified.",
      historical_profiles_sha256=sha(prev),profiles_sha256=sha(INPUT/"profiles.csv"),
      mapping_sha256=sha(INPUT/"resource_time_mapping.csv"))
    (INPUT/"provenance.json").write_text(json.dumps(provenance,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"MERRA-2 profile: {N} h; PV {pvy:.3f} kWh/kWp; wind {wy:.3f} kWh/kW")
if __name__=="__main__":build()
