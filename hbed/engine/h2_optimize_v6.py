"""Feasible-first PSO and DE/rand/1/bin with equal-budget benchmarking.
Atomic generation checkpoints preserve RNG, positions, scores and history.
"""
from pathlib import Path
from dataclasses import dataclass,asdict
import os,json,time
import numpy as np
from h2_model_v6 import evaluate,bounds,X_NAMES

@dataclass(frozen=True)
class Optimizer:
    algorithm:str="pso"
    population:int=40
    iterations:int=200
    seed:int=42
    c1:float=1.5
    c2:float=1.5
    inertia:float=.85
    de_f:float=.8
    de_cr:float=.9
    warm_start:bool=True
    def __post_init__(self):
        if self.algorithm not in ("pso","de") or self.population<4 or self.iterations<0:
            raise ValueError("Invalid optimizer settings")

def atomic_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def atomic_npz(path,**kwargs):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**kwargs)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def lex_lt(a,b):
    return tuple(a)<tuple(b)

def best_index(scores):
    return min(range(len(scores)),key=lambda i:tuple(scores[i]))

def optimize(case,data,opt,checkpoint,signature,warm_x=None,show=True,stop_after=None):
    """stop_after: test-only interruption after a completed generation (checkpoint written)."""
    lb,ub=bounds(case,data); peak=float(data[:,0].max())
    rng=np.random.default_rng(opt.seed); n=opt.population
    start=time.perf_counter()
    checkpoint=Path(checkpoint)
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as z:
            if str(z["signature"].item())!=signature:
                raise RuntimeError("Checkpoint signature mismatch; do not reuse it")
            generation=int(z["generation"]);pos=z["pos"].copy();vel=z["vel"].copy()
            scores=z["scores"].copy();pbest=z["pbest"].copy();pbest_scores=z["pbest_scores"].copy()
            history=z["history"].tolist();rng.bit_generator.state=json.loads(str(z["rng_state"].item()))
            elapsed=float(z["elapsed"])
        if show: print(f"    Resume generation {generation}/{opt.iterations}",flush=True)
    else:
        pos=rng.uniform(lb,ub,size=(n,6))
        if opt.warm_start and warm_x is not None:
            pos[0]=np.clip(warm_x,lb,ub)
            # Common deterministic second design: increased storage/renewables, no artificial demand.
            pos[1]=np.clip(np.asarray(warm_x)*np.array([1.5,1.,1.2,1.2,1.5,1.]),lb,ub)
        vel=np.zeros_like(pos)
        scores=np.array([evaluate(case,data,p,design_bounds=(lb,ub),peak_demand=peak)[0] for p in pos])
        pbest=pos.copy();pbest_scores=scores.copy()
        generation=0;elapsed=0.;history=[]
    def save():
        atomic_npz(checkpoint,signature=signature,generation=generation,pos=pos,vel=vel,scores=scores,
                   pbest=pbest,pbest_scores=pbest_scores,history=np.asarray(history,dtype=float),
                   rng_state=json.dumps(rng.bit_generator.state),elapsed=elapsed+time.perf_counter()-start)
    def report():
        k=best_index(pbest_scores)
        # generation, evaluation count, feasible flag, normalized violation, real annual cost
        history.append([generation,n*(generation+1),1.-pbest_scores[k,0],pbest_scores[k,1],pbest_scores[k,2],
                        float(np.mean(pbest_scores[:,0]==0))])
    if not history:
        report();save()
    active=np.flatnonzero(ub>lb)
    if not len(active): raise RuntimeError("No active design variables")
    while generation<opt.iterations:
        if opt.algorithm=="pso":
            # Synchronous generation: global best frozen until all particles evaluated.
            g=pbest[best_index(pbest_scores)].copy()
            r1=rng.random(pos.shape);r2=rng.random(pos.shape)
            vel=opt.inertia*vel+opt.c1*r1*(pbest-pos)+opt.c2*r2*(g-pos)
            pos=np.clip(pos+vel,lb,ub)
            scores=np.array([evaluate(case,data,p,design_bounds=(lb,ub),peak_demand=peak)[0] for p in pos])
            for i in range(n):
                if lex_lt(scores[i],pbest_scores[i]):
                    pbest[i]=pos[i];pbest_scores[i]=scores[i]
        else:
            prev=pos.copy();prev_scores=scores.copy()
            for i in range(n):
                choices=np.delete(np.arange(n),i)
                a,b,c=rng.choice(choices,3,replace=False)
                mutant=np.clip(prev[a]+opt.de_f*(prev[b]-prev[c]),lb,ub)
                mask=rng.random(6)<opt.de_cr
                mask[int(rng.choice(active))]=True
                trial=np.where(mask,mutant,prev[i])
                sc=np.asarray(evaluate(case,data,trial,design_bounds=(lb,ub),peak_demand=peak)[0])
                if lex_lt(sc,prev_scores[i]):
                    pos[i]=trial;scores[i]=sc
            pbest=pos.copy();pbest_scores=scores.copy()
        generation+=1;report();save()
        if show and (generation==1 or generation%20==0 or generation==opt.iterations):
            _,ev,feas,viol,cost,frac=history[-1]
            print(f"    {opt.algorithm.upper()} generation {generation}/{opt.iterations} | eval={int(ev)} | best feasible={bool(feas)} | violation={viol:.5g} | real cost={cost:,.2f} | population feasible={frac:.0%}",flush=True)
        if stop_after is not None and generation>=stop_after:
            raise InterruptedError("Intentional test interruption")
    idx=best_index(pbest_scores)
    return pbest[idx], np.asarray(history), elapsed+time.perf_counter()-start
