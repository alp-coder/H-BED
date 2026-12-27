"""Physical cases unchanged; targeted candidate-seeded refinement plan."""
from dataclasses import asdict,replace
from h2_model_v6 import ARCHITECTURES,GRID,OFFGRID,Case
from h2_scenarios_v6 import conditions,Condition
from h2_optimize_v6 import Optimizer
import hashlib,json,math

def safe(o):
    if isinstance(o,dict):return {str(k):safe(v) for k,v in o.items()}
    if isinstance(o,(tuple,list)):return [safe(v) for v in o]
    if isinstance(o,float) and not math.isfinite(o):return None
    if hasattr(o,"item"):return safe(o.item())
    return o

def digest(obj):return hashlib.sha256(json.dumps(safe(obj),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

G1,G2=GRID
O1,O2,O3,O4=OFFGRID
SEEDS=(42,43,44,45,46)

def all_conditions():
    c=[q for q in conditions() if q.group!="paired_seed"]
    for p in (.245,.249,.2505,.251,.252,.255,.26):
        c.append(Condition("price",f"PRICE_{p:.4f}",price=p,description="Fine sampled price threshold refinement"))
    for cf in (.90,1.):
        c.append(Condition("model_sensitivity",f"CF_MAX{int(cf*100)}",{"cf_max":cf},
                           description="Sensitivity to assumed electrolyzer utilization ceiling"))
    for curt in (.65,.75):
        c.append(Condition("model_sensitivity",f"CURTAIL_{int(curt*100)}PCT",{"curtail_limit":curt},
                           description="Sensitivity to assumed renewable curtailment ceiling"))
    return c

def target_payload(cond,arch):
    overrides=dict(cond.overrides)
    if arch in OFFGRID:
        for k in ("connection_fixed_usd","transformer_usd_per_kva","grid_loss_fraction"):overrides.pop(k,None)
    else:
        # Curtailment ceiling is not enforced in grid cases. Preserve physical equivalence.
        for k in ("curtail_limit","enforce_curtail"):overrides.pop(k,None)
    if not arch.endswith("DG_H2"):overrides.pop("diesel_price",None)
    cfg=ARCHITECTURES[arch]
    for flag,k in [(cfg[0],"pv_cost_mult"),(cfg[1],"wind_cost_mult"),(cfg[2],"bess_cost_mult")]:
        if not flag:overrides.pop(k,None)
    if arch!=G2:overrides.pop("pv_island_capable",None)
    h=cond.outage_hours if arch in GRID else 0
    return safe(dict(case=asdict(Case(arch,**overrides)),price=cond.price if arch in GRID else None,
                     outage_hours=h,outage_structure=cond.outage_structure if h else "dispersed",
                     outage_seed=cond.outage_seed if h else 42))

def reconstruct(payload):
    kw=payload["case"].copy()
    if kw["emission_limit_kg_per_kg"] is None:kw["emission_limit_kg_per_kg"]=math.inf
    return Case(**kw)

def refinement_requests(cond,arch):
    """Five warm-start PSO seeds on key cases, one seed on selected secondary cases.
    Original matched-budget PSO/DE comparison stays separate.
    """
    g,n=cond.group,cond.name
    if g=="baseline":return [("pso",s) for s in SEEDS]+([("de",42)] if arch in (G2,O4) else [])
    if n=="ECONOMIC_ONLY":return [("pso",s) for s in (SEEDS if arch in (G2,O4) else (42,))]
    if n in ("LOHS_5H","UNMET_0.01PCT"):
        return [("pso",s) for s in (SEEDS if arch in (G2,O4) else (42,))]
    if n in ("CO2CAP_5","CO2CAP_10"):
        if arch==G1:return [] # positive grid emission factor makes 5/10 cap impossible with grid-only.
        return [("pso",s) for s in (SEEDS if arch in (G2,O4) else (42,))]+([("de",42)] if n=="CO2CAP_10" and arch in (G2,O4) else [])
    if n=="CO2CAP_0":
        return [("pso",s) for s in (SEEDS if arch in (O2,O4) else (42,))] if arch in OFFGRID else []
    if g=="price" and arch in GRID:
        if cond.price in (.249,.25,.2505,.251):
            return [("pso",s) for s in (SEEDS if arch==G2 else (42,))]+([("de",42)] if arch==G2 and cond.price==.25 else [])
        if cond.price in (.24,.245,.252,.255,.26) and arch==G2:return [("pso",42)]
    if n in ("CF_MAX90","CF_MAX100"):return [("pso",42)]
    if n in ("CURTAIL_65PCT","CURTAIL_75PCT","NO_CURTAIL_CAP") and arch in OFFGRID:
        return [("pso",s) for s in (SEEDS if arch==O1 else (42,))]
    return []

def build_plan(quick=False,population=40,iterations=300):
    targets={};mapping=[];runs={}
    for c in all_conditions():
        for a in ARCHITECTURES:
            p=target_payload(c,a);tid=digest(p)[:24];targets.setdefault(tid,p)
            mapping.append(dict(group=c.group,condition=c.name,architecture=a,target_id=tid,
                                distance_km=c.distance_km,loss_per_km=c.loss_per_km,flat_price=c.price,description=c.description))
            for alg,seed in refinement_requests(c,a):
                opt=Optimizer(algorithm=alg,population=4 if quick else population,iterations=2 if quick else iterations,seed=seed)
                rid=digest(dict(target_id=tid,optimizer=asdict(opt)))[:24]
                runs.setdefault(rid,dict(run_id=rid,target_id=tid,group=c.group,condition=c.name,architecture=a,optimizer=asdict(opt)))
    return targets,mapping,runs
