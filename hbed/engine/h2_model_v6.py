"""HRS hourly physical model and equivalent annual costing (revision v6.1).

All powers on the station AC bus are represented as kWh in a 1-hour step.
Dispatch is deterministic and causal, not an hourly optimal-control solver.
No direct diesel-to-hydrogen bypass. Battery only charges from renewable surplus.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import math
import numpy as np
import pandas as pd

try:
    from numba import njit
    ACCELERATION = "numba"
except ImportError:
    ACCELERATION = "python"
    def njit(*args, **kwargs):
        return lambda f: f

ARCHITECTURES = {
    "GRID_H2": (False, False, False, True, False),
    "GRID_PV_H2": (True, False, False, True, False),
    "OFFGRID_PV_BESS_H2": (True, False, True, False, False),
    "OFFGRID_PV_WT_BESS_H2": (True, True, True, False, False),
    "OFFGRID_PV_BESS_DG_H2": (True, False, True, False, True),
    "OFFGRID_PV_WT_BESS_DG_H2": (True, True, True, False, True),
}
GRID = tuple(a for a in ARCHITECTURES if a.startswith("GRID"))
OFFGRID = tuple(a for a in ARCHITECTURES if a.startswith("OFFGRID"))
X_NAMES = ("tank_kg","prod_kg_day","pv_kwp","wind_kw","batt_kwh","diesel_kw")
EPS = 1e-10
LOHS_TOL_KG = 1e-6  # explicit numerical tolerance: hours with unmet > 1 mg
TRACE_NAMES = (
    "h2_demand_kg","pv_gen_kwh","wind_gen_kwh","grid_available",
    "grid_price_usd_per_kwh","grid_bus_kwh","grid_import_kwh","grid_loss_kwh",
    "diesel_gen_kwh","diesel_dump_kwh","elz_kwh","aux_kwh","batt_charge_ac_kwh",
    "batt_discharge_ac_kwh","renewable_curtail_kwh","h2_produced_kg","h2_supplied_kg",
    "h2_unmet_kg","tank_start_kg","tank_soc_kg","batt_start_kwh","batt_soc_kwh",
    "ac_balance_error_kwh","battery_balance_error_kwh","hydrogen_balance_error_kg",
    "compression_kwh","pv_outage_blocked_kwh","pv_potential_kwh"
)
TOTAL_NAMES = ("demand","pv","wind","grid_bus","grid_import","grid_loss","diesel",
               "diesel_dump","elz","aux","charge","discharge","curtail","produced",
               "served","unmet","lohs","grid_cost","peak_grid_bus","dg_hours",
               "max_ac_error","max_batt_error","max_h2_error","peak_elz","peak_dg",
               "max_charge","max_discharge","min_tank","max_tank","min_batt","max_batt","compression","pv_blocked")

@dataclass(frozen=True)
class Case:
    architecture: str
    years: int = 20
    discount_rate: float = .06  # real, zero inflation
    sec: float = 52.5
    min_elz_load: float = .05
    max_elz_kw: float = 4000.
    elz_margin: float = 1.25
    eta_charge: float = .92
    eta_discharge: float = .92
    soc_min: float = .10
    soc_max: float = 1.
    c_rate: float = 1.
    min_dg_load: float = .30
    diesel_fuel_l_per_kwh: float = .27
    diesel_price: float = 1.20
    diesel_ef: float = 2.68
    grid_ef: float = .474
    aux_kwh_per_kg: float = 2.5  # served H2; baseline lumped auxiliary consumption
    compression_kwh_per_kg: float = 0.  # separate production-side compression in pressure scenarios
    refuel_pressure_bar: float = 0.  # 0 means unspecified lumped baseline
    elz_outlet_bar: float = 0.
    storage_pressure_bar: float = 0.
    compression_efficiency: float = 0.
    compressor_temperature_k: float = 298.15
    pv_island_capable: bool = False  # standard grid-following PV unavailable during grid outage
    lp_share: float = .60  # cost allocation only; no two-pressure physics
    water_l_per_kg: float = 16.
    water_usd_per_m3: float = 3.30
    unmet_limit: float = .01
    lohs_limit: int = 10
    emission_limit_kg_per_kg: float = math.inf
    cf_min: float = .25
    cf_max: float = .80
    curtail_limit: float = .55
    enforce_curtail: bool = True
    cyclic_max_years: int = 12
    cyclic_abs_tol: float = 1e-6
    cyclic_rel_tol: float = 1e-8
    grid_power_limit_kw: float = 5000.  # delivered AC service rating, scenario assumption
    grid_loss_fraction: float = 0.  # fractional import loss, independent of distance in this case
    connection_fixed_usd: float = 0.
    transformer_usd_per_kva: float = 0.
    transformer_pf: float = .95
    annual_line_om_per_km: float = 200.
    pv_cost_mult: float = 1.
    wind_cost_mult: float = 1.
    elz_cost_mult: float = 1.
    bess_cost_mult: float = 1.
    salvage: bool = False
    legacy_bounds: bool = False

    def __post_init__(self):
        if self.architecture not in ARCHITECTURES:
            raise ValueError("Unknown architecture")
        if not (0 <= self.soc_min < self.soc_max <= 1 and 0 < self.eta_charge <= 1 and 0 < self.eta_discharge <= 1):
            raise ValueError("Invalid battery parameters")
        if not (0 <= self.grid_loss_fraction < 1 and 0 < self.transformer_pf <= 1 and 0 <= self.lp_share <= 1):
            raise ValueError("Invalid connection/LP share")
        if (self.years < 1 or self.discount_rate < 0 or self.sec <= 0 or self.aux_kwh_per_kg < 0
            or not math.isfinite(self.compression_kwh_per_kg) or self.compression_kwh_per_kg < 0
            or self.c_rate <= 0 or not 0 <= self.min_elz_load <= 1 or not 0 <= self.min_dg_load <= 1
            or self.max_elz_kw <= 0 or self.elz_margin <= 0 or self.grid_power_limit_kw < 0
            or self.connection_fixed_usd < 0 or self.transformer_usd_per_kva < 0
            or self.diesel_price < 0 or self.unmet_limit < 0 or self.lohs_limit < 0
            or self.cyclic_max_years < 2 or self.cyclic_abs_tol <= 0 or self.cyclic_rel_tol < 0
            or not 0 <= self.cf_min <= self.cf_max <= 1 or self.curtail_limit < 0):
            raise ValueError("Invalid case parameters")

def compression_sec_isothermal(p_in_bar, p_storage_bar, efficiency, temperature_k=298.15):
    """Illustrative ideal-gas isothermal specific work divided by lumped efficiency.
    R_H2=8.314462618 kJ/(kmol K) / 2.01588 kg/kmol. NOT a real-gas compressor map.
    """
    if not (p_storage_bar>=p_in_bar>0 and 0<efficiency<=1 and temperature_k>0):
        raise ValueError("Invalid pressure/efficiency/temperature assumptions")
    return (8.314462618/2.01588)*temperature_k*math.log(p_storage_bar/p_in_bar)/(3600*efficiency)

def load_profiles(path: Path) -> np.ndarray:
    df=pd.read_csv(path)
    cols=["hour","h2_demand_kg","pv_kwh_per_kwp","wind_kwh_per_kw","grid_price_usd_per_kwh"]
    if list(df.columns)!=cols or len(df)!=8760 or not np.array_equal(df.hour.to_numpy(),np.arange(8760)):
        raise ValueError("profiles.csv must contain exactly 8760 consecutive ordered hourly rows and the documented columns")
    a=df[cols[1:]].to_numpy(dtype=np.float64)
    if not np.isfinite(a).all() or (a<0).any() or a[:,0].sum()<=0:
        raise ValueError("Invalid (nonfinite/negative/empty) profile; no silent fill or trimming")
    return np.ascontiguousarray(a)

def availability(n, duration=0, structure="dispersed", seed=42):
    """Synthetic stress patterns: same mask for every grid architecture in a scenario."""
    if not 0<=duration<=n or structure not in ("dispersed","block"):
        raise ValueError("Invalid outage pattern")
    mask=np.ones(n,dtype=np.float64)
    if duration:
        rng=np.random.default_rng(seed)
        if structure=="dispersed":
            idx=rng.choice(n,duration,replace=False)
        else:
            start=int(rng.integers(0,n-duration+1))
            idx=np.arange(start,start+duration)
        mask[idx]=0.
    return mask

def scenario_profiles(base, price=None, outage_hours=0, outage_structure="dispersed", outage_seed=42):
    d=np.column_stack((base,availability(len(base),outage_hours,outage_structure,outage_seed)))
    if price is not None:
        if price<0 or not np.isfinite(price): raise ValueError("Invalid electricity price")
        d[:,3]=float(price)
    return np.ascontiguousarray(d)

def bounds(case, data):
    average=float(data[:,0].sum()/ (len(data)/24))
    maximum=float(np.max(data[:,0].reshape(-1,24).sum(axis=1)))
    # In v5 off-grid tank lower bound was 3 x peak day vs 0.6 x mean day on-grid.
    # Expanded COMMON tank bounds in v6 avoid presupposing unequal storage.
    if case.legacy_bounds:
        tank_lb=max(50,3*maximum) if case.architecture in OFFGRID else max(50,.6*average)
        tank_ub=max(600,6*maximum)
        pv_max,batt_max,dg_max=8000.,30000.,1500.
    else:
        tank_lb=50.
        tank_ub=max(600,12*maximum)
        pv_max,batt_max,dg_max=16000.,60000.,3000.
    lb=np.array([tank_lb,50.,0.,0.,0.,0.])
    ub=np.array([tank_ub, min(8000.,case.max_elz_kw/case.sec*24/case.elz_margin,5*maximum,8*average),
                 pv_max,12000.,batt_max,dg_max])
    if ub[1]<lb[1]: raise ValueError("Demand scale too small for production bounds")
    cfg=ARCHITECTURES[case.architecture]
    for i,allow in [(2,cfg[0]),(3,cfg[1]),(4,cfg[2]),(5,cfg[4])]:
        if not allow: ub[i]=lb[i]=0.
    return lb,ub

@njit(cache=True)
def simulate_year(data,x,elz,sec,aux,eta_c,eta_d,soc_min,soc_max,c_rate,min_elz,min_dg,
                  allow_grid,grid_limit,loss,tank_start,batt_start,record,compression=0.,island_capable=False):
    n=data.shape[0]
    tank_cap,prod_day,pv_size,wind_size,batt_size,dg_size=x
    tank=tank_start
    batt=batt_start
    bmin=batt_size*soc_min
    bmax=batt_size*soc_max
    brate=batt_size*c_rate
    produced_today=0.
    totals=np.zeros(33,dtype=np.float64)
    totals[27]=tank; totals[28]=tank; totals[29]=batt; totals[30]=batt
    trace=np.empty((n if record else 0,28),dtype=np.float64)
    production_sec=sec+compression
    for t in range(n):
        if t%24==0: produced_today=0.
        demand=data[t,0]; pv_potential=data[t,1]*pv_size; wind=data[t,2]*wind_size
        grid_available=data[t,4] if allow_grid else 0.
        pv=pv_potential
        if allow_grid and not island_capable: pv*=grid_available
        pv_blocked=pv_potential-pv
        ren=pv+wind; price=data[t,3]
        gmax=grid_limit*grid_available
        bdismax=min(brate,max(0.,(batt-bmin)*eta_d))
        e_available=ren+bdismax+gmax+dg_size
        m0=tank; b0=batt
        # First reserve electricity for dispensing H2 already present.
        base_serve=min(tank,demand)
        if aux>0.: base_serve=min(base_serve,e_available/aux)
        aux_base=base_serve*aux
        left=max(0.,e_available-aux_base)
        extra=max(0.,demand-base_serve)
        # Every additional kg produced for immediate demand also requires auxiliary electricity.
        if left<=extra*(production_sec+aux):
            p_energy=left/(production_sec+aux)
        else:
            p_energy=(left-extra*aux)/production_sec
        # Causal inventory-responsive dispatch; nominal daily target, with catch-up at rated power.
        nominal=prod_day/24.
        recovery=max(0.,(0.5*tank_cap-tank)/6.)
        target=max(nominal,extra,recovery)
        room=max(0.,tank_cap-tank+base_serve+extra)
        p=min(target, room, elz/sec, max(0.,prod_day-produced_today),max(0.,p_energy))
        if p*sec+1e-9<elz*min_elz or p<1e-12:
            p=0.
        # Same-hour production may serve same-hour demand; capacity enforced on resulting inventory.
        serve=min(demand,tank+p)
        if aux>0.: serve=min(serve,max(0.,(e_available-p*production_sec)/aux))
        e_elz=p*sec; e_comp=p*compression; e_aux=serve*aux; load=e_elz+e_comp+e_aux
        tank=tank+p-serve
        produced_today+=p
        # Joint supply dispatch: no repeated battery or diesel power budget.
        ren_direct=min(ren,load)
        residual=max(0.,load-ren_direct)
        bd=min(residual,bdismax)
        residual=max(0.,residual-bd)
        grid=min(gmax,residual)
        residual=max(0.,residual-grid)
        dg=0.; dump=0.
        if residual>1e-9:
            dg=min(dg_size,max(residual,min_dg*dg_size))
            dump=max(0.,dg-residual)
        # Only renewable surplus charges the battery; no simultaneous charge/discharge.
        batt-=bd/eta_d
        surplus=max(0.,ren-ren_direct)
        charge=0.
        if bd<=1e-10:
            charge=min(surplus,brate,max(0.,(bmax-batt)/eta_c))
            batt+=eta_c*charge
        curtail=surplus-charge
        grid_import=grid/(1.-loss)
        gl=grid_import-grid
        unmet=max(0.,demand-serve)
        acerr=ren+grid+dg+bd-load-charge-curtail-dump
        berr=batt-b0-eta_c*charge+bd/eta_d
        merr=tank-m0-p+serve
        totals[0]+=demand; totals[1]+=pv; totals[2]+=wind
        totals[3]+=grid; totals[4]+=grid_import; totals[5]+=gl
        totals[6]+=dg; totals[7]+=dump; totals[8]+=e_elz; totals[9]+=e_aux
        totals[10]+=charge; totals[11]+=bd; totals[12]+=curtail; totals[13]+=p
        totals[14]+=serve; totals[15]+=unmet
        if unmet>1e-6: totals[16]+=1.
        totals[17]+=grid_import*price
        totals[18]=max(totals[18],grid)
        if dg>1e-9: totals[19]+=1.
        totals[20]=max(totals[20],abs(acerr)); totals[21]=max(totals[21],abs(berr))
        totals[22]=max(totals[22],abs(merr)); totals[23]=max(totals[23],e_elz)
        totals[24]=max(totals[24],dg); totals[25]=max(totals[25],charge)
        totals[26]=max(totals[26],bd)
        totals[27]=min(totals[27],tank); totals[28]=max(totals[28],tank)
        totals[29]=min(totals[29],batt); totals[30]=max(totals[30],batt)
        totals[31]+=e_comp; totals[32]+=pv_blocked
        if record:
            trace[t,0]=demand;trace[t,1]=pv;trace[t,2]=wind;trace[t,3]=grid_available
            trace[t,4]=price;trace[t,5]=grid;trace[t,6]=grid_import;trace[t,7]=gl
            trace[t,8]=dg;trace[t,9]=dump;trace[t,10]=e_elz;trace[t,11]=e_aux
            trace[t,12]=charge;trace[t,13]=bd;trace[t,14]=curtail;trace[t,15]=p
            trace[t,16]=serve;trace[t,17]=unmet;trace[t,18]=m0;trace[t,19]=tank
            trace[t,20]=b0;trace[t,21]=batt;trace[t,22]=acerr;trace[t,23]=berr;trace[t,24]=merr
            trace[t,25]=e_comp;trace[t,26]=pv_blocked;trace[t,27]=pv_potential
    return tank,batt,totals,trace

# Optional native accelerator, chosen only when explicitly built on this machine.
# Use H2_ENGINE=python to force the reference implementation for verification.
simulate_year_reference = getattr(simulate_year, "py_func", simulate_year)
import os
if os.environ.get("H2_ENGINE", "auto") == "python":
    simulate_year = simulate_year_reference
    ACCELERATION = "python"
elif os.environ.get("H2_ENGINE", "auto") in ("auto", "native"):
    import ctypes
    import platform
    suffix = {"Windows":".dll","Darwin":".dylib"}.get(platform.system(),".so")
    dll = Path(__file__).resolve().with_name("h2_dispatch_native"+suffix)
    # Refuse old binaries (v6 had a different ABI). Check source hash before loading.
    import hashlib, json
    stamp = dll.with_suffix(dll.suffix+".json")
    expected = hashlib.sha256(Path(__file__).resolve().with_name("h2_dispatch_native.c").read_bytes()).hexdigest()
    if dll.exists() and (not stamp.exists() or json.loads(stamp.read_text())["source_sha256"] != expected or json.loads(stamp.read_text())["binary_sha256"] != hashlib.sha256(dll.read_bytes()).hexdigest()):
        raise RuntimeError("Native accelerator is stale. Rebuild with python build_native.py, or use H2_ENGINE=python/numba.")
    if dll.exists():
        _lib = ctypes.CDLL(str(dll))
        _fn = _lib.dispatch_year
        _ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        _fn.argtypes = [_ptr,ctypes.c_int,_ptr]+[ctypes.c_double]*10+[ctypes.c_int]+[ctypes.c_double]*4+[ctypes.c_int,ctypes.c_double,ctypes.c_int]+[_ptr,_ptr,_ptr]
        _fn.restype = None
        def simulate_year(data,x,elz,sec,aux,eta_c,eta_d,soc_min,soc_max,c_rate,min_elz,min_dg,
                          allow_grid,grid_limit,loss,tank_start,batt_start,record,compression=0.,island_capable=False):
            t=np.zeros(33,dtype=np.float64)
            tr=np.empty((len(data) if record else 0,28),dtype=np.float64)
            end=np.empty(2,dtype=np.float64)
            _fn(np.ascontiguousarray(data,dtype=np.float64),len(data),np.ascontiguousarray(x,dtype=np.float64),
                elz,sec,aux,eta_c,eta_d,soc_min,soc_max,c_rate,min_elz,min_dg,int(allow_grid),
                grid_limit,loss,tank_start,batt_start,int(record),compression,int(island_capable),t,tr,end)
            return end[0],end[1],t,tr
        ACCELERATION="native"
    elif os.environ.get("H2_ENGINE")=="native":
        raise RuntimeError("Native accelerator requested but not built; run build_native.py")
elif os.environ.get("H2_ENGINE") != "numba":
    raise ValueError("H2_ENGINE must be auto, python, native or numba")
elif ACCELERATION != "numba":
    raise RuntimeError("Numba requested but not installed")

def crf(r,n):
    return 1./n if r==0 else r/(1-(1+r)**(-n))

def component_eac(capex, life, years, r, salvage=False):
    """Original deployment + like-for-like replacements at k*life < project end.
    Optional straight-line residual for the final installation. No residual in base.
    """
    dates=list(range(0,years,life))
    npv=sum(capex/(1+r)**k for k in dates)
    residual=capex*max(0.,(dates[-1]+life-years)/life) if salvage else 0.
    npv-=residual/(1+r)**years
    return npv*crf(r,years), npv, residual

def economic(case,x,elz,totals,peak_demand):
    tank,prod,pv,wind,batt,dg=x
    r=case.discount_rate; n=case.years
    storage=tank*(case.lp_share*695.2+(1-case.lp_share)*1258.4)
    # Component lifetimes explicitly aligned to submitted paper.
    # Auxiliary/storage/installation/BoP 20 y assumed where manuscript did not specify.
    equipment={
        "pv":(pv*600*case.pv_cost_mult,20,.01),
        "wind":(wind*1400*case.wind_cost_mult,20,.03),
        "electrolyzer":(elz*2046*case.elz_cost_mult,15,.02),
        "battery":(batt*250*case.bess_cost_mult,10,.02),
        "hydrogen_storage":(storage,20,0.),
        "diesel":(dg*300,15,.03),
        "hrs_aux":((433837.8+154000)*(prod/200.)**.40+math.ceil(peak_demand/60.)*117700,20,.08),
    }
    subtotal=sum(z[0] for z in equipment.values())
    equipment["installation"]=(.05*subtotal,20,0.)
    equipment["fixed_bop"]=(50000.,20,0.)
    breakdown=[]
    for name,(cap,life,om) in equipment.items():
        eac,npv,residual=component_eac(cap,life,n,r,case.salvage)
        breakdown.append(dict(component=name,initial_capex_usd=cap,lifetime_years=life,
                              npv_usd=npv,salvage_end_usd=residual,annualized_capex_usd=eac,annual_oandm_usd=cap*om))
    ann_cap=sum(a["annualized_capex_usd"] for a in breakdown)
    tank_om=tank*(case.lp_share*6.6+(1-case.lp_share)*12.1)
    water=totals[13]*case.water_l_per_kg/1000.*case.water_usd_per_m3 # produced H2, not dispensed
    ann_om=sum(a["annual_oandm_usd"] for a in breakdown)+tank_om+water
    fuel=totals[6]*case.diesel_fuel_l_per_kwh
    energy=totals[17]+fuel*case.diesel_price
    # Dedicated connection at D=0 as well: conservative nameplate simultaneous peak, PF factor.
    kva=min(case.grid_power_limit_kw,elz*(1+case.compression_kwh_per_kg/case.sec)+peak_demand*case.aux_kwh_per_kg)/case.transformer_pf if case.architecture in GRID else 0.
    con_cap=(case.connection_fixed_usd+case.transformer_usd_per_kva*kva) if case.architecture in GRID else 0.
    con_ann=con_cap*crf(r,n)
    return dict(initial_capex_usd=sum(a["initial_capex_usd"] for a in breakdown),
                annualized_capex_usd=ann_cap,annual_oandm_usd=ann_om,annual_water_cost_usd=water,
                annual_grid_electricity_cost_usd=totals[17],annual_diesel_fuel_cost_usd=fuel*case.diesel_price,
                annual_energy_cost_usd=energy,connection_capex_usd=con_cap,annual_fixed_connection_usd=con_ann,
                connection_kva=kva,annual_grid_extension_usd=0.,real_annual_cost_usd=ann_cap+ann_om+energy+con_ann),breakdown

def evaluate(case, data, x, record=False, design_bounds=None, peak_demand=None):
    """Return summary and optional hourly trace. Candidate fitness is feasible-first.
    Periodic fixed point is solved by repeating the same year from empty H2/min SOC.
    Final year included only if both storage state mismatches satisfy declared tolerances.
    """
    lb,ub=design_bounds if design_bounds is not None else bounds(case,data)
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(6,) or not np.isfinite(x).all(): raise ValueError("Invalid design")
    x=np.clip(x,lb,ub)
    tank,prod,pv,wind,batt,dg=x
    elz=min(case.max_elz_kw,prod/24.*case.sec*case.elz_margin)
    args=(data,x,elz,case.sec,case.aux_kwh_per_kg,case.eta_charge,case.eta_discharge,
          case.soc_min,case.soc_max,case.c_rate,case.min_elz_load,case.min_dg_load,
          case.architecture in GRID,case.grid_power_limit_kw,case.grid_loss_fraction)
    ts=0.; bs=batt*case.soc_min
    mtol=max(case.cyclic_abs_tol,case.cyclic_rel_tol*tank)
    btol=max(case.cyclic_abs_tol,case.cyclic_rel_tol*batt)
    converged=False
    for years in range(1,case.cyclic_max_years+1):
        te,be,totals,_=simulate_year(*args,ts,bs,False,case.compression_kwh_per_kg,case.pv_island_capable)
        if abs(te-ts)<=mtol and abs(be-bs)<=btol:
            converged=True
            break
        if years<case.cyclic_max_years:
            ts,bs=te,be
    if record:
        te,be,totals,trace=simulate_year(*args,ts,bs,True,case.compression_kwh_per_kg,case.pv_island_capable)
    else: trace=None
    t=totals
    cf=t[8]/(len(data)*elz)
    unmet=t[15]/t[0]
    fuel=t[6]*case.diesel_fuel_l_per_kwh
    co2=t[4]*case.grid_ef+fuel*case.diesel_ef
    intensity=co2/t[14] if t[14]>0 else math.inf
    ren=t[1]+t[2]
    curt=t[12]/ren if ren>0 else 0.
    # All normalized constraint violations. A feasible design always beats an infeasible design.
    violations={
        "unmet":max(0.,unmet-case.unmet_limit)/max(case.unmet_limit,.0001),
        "lohs":max(0.,t[16]-case.lohs_limit)/max(case.lohs_limit,1.),
        "cf_low":max(0.,case.cf_min-cf)/max(case.cf_min,.01),
        "cf_high":max(0.,cf-case.cf_max)/max(case.cf_max,.01),
        "curtailment":max(0.,curt-case.curtail_limit)/max(case.curtail_limit,.01) if case.architecture in OFFGRID and case.enforce_curtail else 0.,
        "emission":max(0.,intensity-case.emission_limit_kg_per_kg)/max(case.emission_limit_kg_per_kg,.1) if math.isfinite(case.emission_limit_kg_per_kg) else 0.,
        "cyclic_h2":max(0.,abs(te-ts)-mtol)/max(tank,1.),
        "cyclic_batt":max(0.,abs(be-bs)-btol)/max(batt,1.),
        "physical":max(0.,t[20]-1e-6,t[21]-1e-6,t[22]-1e-6,
                       -t[27]-1e-8,t[28]-tank-1e-8,batt*case.soc_min-t[29]-1e-8,
                       t[30]-batt*case.soc_max-1e-8,t[23]-elz-1e-8,t[24]-dg-1e-8,
                       t[25]-batt*case.c_rate-1e-8,t[26]-batt*case.c_rate-1e-8),
    }
    violation=sum(violations.values())
    feasible=converged and violation<=1e-10 and t[14]>0
    econ,components=economic(case,x,elz,t,float(np.max(data[:,0])) if peak_demand is None else peak_demand)
    cost=econ["real_annual_cost_usd"]
    source_total=ren-t[12]+t[3]+t[6]
    gross_total=ren+t[3]+t[6]
    metrics=dict(zip(X_NAMES,map(float,x)))
    metrics.update(electrolyzer_kw=elz,annual_h2_kg=t[0],annual_h2_produced_kg=t[13],
        annual_h2_served_kg=t[14],annual_unmet_h2_kg=t[15],unmet_h2_fraction=unmet,
        loss_of_hydrogen_supply_hours=int(t[16]),lohs_ratio=t[16]/len(data),
        lcoh_usd_per_kg=cost/t[14] if t[14]>0 else math.inf,co2_kg=co2,co2_kg_per_kg_h2=intensity,
        pv_gen_kwh=t[1],pv_potential_kwh=t[1]+t[32],pv_outage_blocked_kwh=t[32],wind_gen_kwh=t[2],grid_bus_kwh=t[3],grid_import_kwh=t[4],grid_loss_kwh=t[5],
        diesel_kwh=t[6],diesel_dump_kwh=t[7],diesel_fuel_l=fuel,diesel_hours=int(t[19]),
        diesel_capacity_factor=t[6]/(len(data)*dg) if dg>0 else 0.,
        diesel_share_gross_generation=t[6]/gross_total if gross_total>0 else 0.,
        diesel_share_noncurtailed_supply=t[6]/source_total if source_total>0 else 0.,
        renewable_share_noncurtailed_supply=(ren-t[12])/source_total if source_total>0 else 0.,
        renewable_curtail_kwh=t[12],curtailment_rate=curt,renewable_self_consumption=1-curt if ren>0 else 0.,
        elz_kwh=t[8],aux_kwh=t[9],compression_kwh=t[31],total_auxiliary_kwh=t[9]+t[31],elz_capacity_factor=cf,max_grid_bus_kw=t[18],
        battery_charge_ac_kwh=t[10],battery_discharge_ac_kwh=t[11],battery_throughput_ac_kwh=t[10]+t[11],
        tank_initial_kg=ts,tank_final_kg=te,tank_terminal_delta_kg=te-ts,
        battery_initial_kwh=bs,battery_final_kwh=be,battery_terminal_delta_kwh=be-bs,
        cyclic_converged=converged,cyclic_years=years,cyclic_h2_tolerance_kg=mtol,cyclic_batt_tolerance_kwh=btol,
        max_ac_balance_error_kwh=t[20],max_battery_balance_error_kwh=t[21],max_h2_balance_error_kg=t[22],
        annual_ac_balance_error_kwh=ren+t[3]+t[6]+t[11]-t[8]-t[9]-t[31]-t[10]-t[12]-t[7],
        annual_h2_balance_error_kg=te-ts-t[13]+t[14],
        annual_battery_balance_error_kwh=be-bs-case.eta_charge*t[10]+t[11]/case.eta_discharge,
        feasible=bool(feasible),constraint_violation=float(violation),
        bound_hits=";".join(n+(":lower" if abs(v-l)<=1e-6*max(1.,u) else ":upper")
                            for n,v,l,u in zip(X_NAMES,x,lb,ub) if u>l and min(abs(v-l),abs(v-u))<=1e-6*max(1.,u)))
    metrics.update(econ)
    metrics.update({f"violation_{k}":float(v) for k,v in violations.items()})
    score=(0.,0.,cost) if feasible else (1.,min(float(violation)+ (0. if converged else 1e-9),1e30),cost)
    if record:
        trace=pd.DataFrame(trace,columns=TRACE_NAMES)
        trace.insert(0,"hour",np.arange(len(trace)))
    return score,metrics,trace,components
