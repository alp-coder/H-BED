"""One-factor-at-a-time stress scenarios; values are assumptions, not field estimates."""
from dataclasses import dataclass, field
from typing import Optional
from h2_model_v6 import ARCHITECTURES, compression_sec_isothermal
GECC_VALUES=(8000,15000,25000,40000)
DISTANCES=(0,10,20,30,40,50,75,100)
EXTRAPOLATION_MAX_KM=300
@dataclass(frozen=True)
class Condition:
    group: str
    name: str
    overrides: dict=field(default_factory=dict)
    price: Optional[float]=None
    outage_hours: int=0
    outage_structure: str="dispersed"
    outage_seed: int=42
    description: str=""
    optimizer_seed: Optional[int]=None
    distance_km: Optional[float]=None
    loss_per_km: Optional[float]=None

def conditions():
    c=[Condition("baseline","BASE",description="Common 1% unmet/10 h LOHS; no outages; no extra connection costs")]
    c.append(Condition("economic","ECONOMIC_ONLY",{"unmet_limit":.01,"lohs_limit":8760},
                       description="Annual unmet requirement retained; only hourly LOHS limit relaxed for cost reference"))
    for l in (5,25,50):
        c.append(Condition("reliability",f"LOHS_{l}H",{"lohs_limit":l}))
    for u in (.0001,.001,.005):
        c.append(Condition("reliability",f"UNMET_{100*u:g}PCT",{"unmet_limit":u}))
    for h in (5,10,25,50):
        for p in ("dispersed","block"):
            c.append(Condition("outage",f"OUTAGE_{h}H_{p.upper()}",outage_hours=h,outage_structure=p,
                               description="Synthetic scenario; shared availability mask for grid architectures"))
    # Temporal robustness: multiple outage patterns at key stress levels.
    for h in (10,50):
        for structure in ("dispersed","block"):
            for seed in (43,44):
                c.append(Condition("outage_timing",f"OUTAGE_{h}H_{structure.upper()}_SEED{seed}",
                                   outage_hours=h,outage_structure=structure,outage_seed=seed,
                                   description="Synthetic timing robustness; no field statistic claimed"))
    for h in (10,50):
        c.append(Condition("outage_timing",f"OUTAGE_{h}H_BLOCK_ISLAND_PV",{"pv_island_capable":True},
                           outage_hours=h,outage_structure="block",
                           description="Hypothetical island-capable PV counterfactual; islanding equipment not priced"))
    for p in (.15,.20,.21,.22,.23,.24,.25,.30,.35,.45):
        c.append(Condition("price",f"PRICE_{p:.2f}",price=p))
    for r in (.04,.08,.10,.12):
        c.append(Condition("discount",f"DR_{int(round(r*100))}",{"discount_rate":r}))
    for name,o in [
        ("ELZ_MINUS20",{"elz_cost_mult":.8}),("ELZ_MINUS40",{"elz_cost_mult":.6}),
        ("PV_MINUS20",{"pv_cost_mult":.8}),("BESS_MINUS20",{"bess_cost_mult":.8}),
        ("FUTURE_COMBINED",{"elz_cost_mult":.6,"pv_cost_mult":.8,"bess_cost_mult":.8})]:
        c.append(Condition("technology",name,o))
    for cap in (50_000.,100_000.,250_000.):
        c.append(Condition("connection",f"FIXED_{cap/1000:g}K",{"connection_fixed_usd":cap},
                           description="Illustrative fixed connection/permitting capex"))
    for cap in (100.,250.):
        c.append(Condition("connection",f"TRANSFORMER_{cap:g}",{"transformer_usd_per_kva":cap},
                           description="Illustrative USD/kVA, includes dedicated transformer investment even at 0 km"))
    for fraction in (.02,.05,.10):
        c.append(Condition("connection",f"LOSS_{100*fraction:g}PCT",{"grid_loss_fraction":fraction},
                           description="Illustrative total import loss fraction; NOT per-km loss or power-flow feasibility"))
    c.append(Condition("connection","CONNECTION_COMBINED",
                       {"connection_fixed_usd":100000.,"transformer_usd_per_kva":150.,"grid_loss_fraction":.05},
                       description="Illustrative combined connection cost/loss scenario"))
    # Linear fractional-loss stress model: reoptimize grid designs at each sampled distance.
    # Not an electrical power-flow model; rates are illustrative, not calibrated.
    for rate in (.0002,.0005,.001):
        for d in (0,10,20,40,60,80,100):
            c.append(Condition("distance_loss",f"LOSS_{rate:g}_D{d}",{"grid_loss_fraction":rate*d},
                               description="Assumed distance-dependent import loss; reoptimized designs, sampled distances only",
                               distance_km=d,loss_per_km=rate))
    for a in (1.5,4.,6.):
        c.append(Condition("auxiliary",f"AUX_{a:g}",{"aux_kwh_per_kg":a},
                           description="Energy sensitivity, not calibrated 350/700 bar scenarios"))
    # Explicit illustrative pressure cases, with energy split production vs dispensing.
    # All pressures/efficiencies are scenario assumptions, NOT verified actual station operation.
    for refuel,p_store,aux in ((350.,450.,.8),(700.,900.,1.5)):
        for eff in (.5,.7):
            comp=compression_sec_isothermal(30.,p_store,eff)
            c.append(Condition("pressure",f"REFUEL_{refuel:g}BAR_ETA{int(eff*100)}",
                      {"refuel_pressure_bar":refuel,"elz_outlet_bar":30.,"storage_pressure_bar":p_store,
                       "compression_efficiency":eff,"compressor_temperature_k":298.15,
                       "compression_kwh_per_kg":comp,"aux_kwh_per_kg":aux},
                       description="Illustrative isothermal ideal-gas compression with assumed efficiency; aggregate tank, no real-gas/transient model or pressure-specific CAPEX"))
    for lp in (.80,.40,.20):
        c.append(Condition("storage",f"LP_{int(lp*100)}",{"lp_share":lp},
                           description="LP/HP cost allocation sensitivity, not separate pressure states"))
    for cap in (0.,5.,10.,20.,30.):
        c.append(Condition("emissions",f"CO2CAP_{cap:g}",{"emission_limit_kg_per_kg":cap},
                           description="Common operational CO2 intensity cap; no life-cycle emissions"))
    for p in (.80,1.60,2.00):
        c.append(Condition("diesel",f"DIESEL_{p:.2f}",{"diesel_price":p}))
    c.extend([Condition("model_sensitivity","LEGACY_BOUNDS",{"legacy_bounds":True}),
              Condition("model_sensitivity","SALVAGE",{"salvage":True}),
              Condition("model_sensitivity","NO_CURTAIL_CAP",{"enforce_curtail":False})])
    # H-BED robustness: all six architectures reoptimized for a shared PSO seed.
    for seed in (43,44,45,46):
        c.append(Condition("paired_seed",f"SEED{seed}",optimizer_seed=seed,
                           description="All architectures under same optimizer seed; baseline provides seed 42"))
    return c

BENCHMARK_ARCHITECTURES=("GRID_PV_H2","OFFGRID_PV_WT_BESS_DG_H2")
BENCHMARK_SEEDS=(42,43,44,45,46)
BENCHMARK_POPULATIONS=(20,40,60,80)
BENCHMARK_EVALUATIONS=7920 # divisible by all four populations, including initial generation
