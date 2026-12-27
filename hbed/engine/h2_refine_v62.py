"""Atomic Windows-safe IO and reproducible candidate-seeded PSO/DE refinement."""
from pathlib import Path
import errno, os, time, json
import numpy as np
from h2_model_v6 import evaluate, bounds
from h2_optimize_v6 import Optimizer, lex_lt, best_index

MAX_ATTEMPTS=30
def retry(fn, label="", *, sleep=time.sleep, attempts=MAX_ATTEMPTS):
    for i in range(attempts):
        try:return fn()
        except OSError as e:
            if (getattr(e,"winerror",None) not in (5,32,33)
                and e.errno not in (errno.EACCES,errno.EPERM)) or i+1==attempts:raise
            delay=min(.25*2**min(i,4),3.)
            if i==0 or (i+1)%5==0:print(f"    [SAVE RETRY {i+1}/{attempts}] {label}; wait {delay:g}s",flush=True)
            sleep(delay)

def atomic_replace(src,dst):
    return retry(lambda:os.replace(src,dst),str(dst))

def atomic_write(path, writer, mode="w"):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    def write():
        with tmp.open(mode,**({"encoding":"utf-8","newline":""} if mode=="w" else {})) as f:
            writer(f);f.flush();os.fsync(f.fileno())
    retry(write,str(tmp))
    atomic_replace(tmp,path)

def atomic_json(path,obj):
    atomic_write(path,lambda f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False))
def atomic_csv(path,df):
    atomic_write(path,lambda f:df.to_csv(f,index=False))
def atomic_npz(path,**kw):
    atomic_write(path,lambda f:np.savez_compressed(f,**kw),"wb")
def read_json(path):
    return json.loads(retry(lambda:Path(path).read_text(encoding="utf-8"),str(path)))

def optimize_seeded(case,data,opt,checkpoint,signature,seeds,show=True,stop_after=None):
    """Independent seed runs use a fixed pre-screened library; best incumbent is never discarded.
    Report search evaluations separately from pool screening evaluations.
    """
    lb,ub=bounds(case,data);peak=float(data[:,0].max())
    rng=np.random.default_rng(opt.seed);n=opt.population;start=time.perf_counter()
    checkpoint=Path(checkpoint)
    if checkpoint.exists():
        def load():
            with np.load(checkpoint,allow_pickle=False) as z:
                return {k:z[k].copy() for k in z.files}
        z=retry(load,str(checkpoint))
        if str(z['signature'].item())!=signature:raise RuntimeError("Checkpoint signature mismatch")
        generation=int(z['generation']);pos=z['pos'];vel=z['vel'];scores=z['scores']
        pbest=z['pbest'];pbest_scores=z['pbest_scores'];history=z['history'].tolist()
        rng.bit_generator.state=json.loads(str(z['rng_state'].item()));elapsed=float(z['elapsed'])
        if show:print(f"    Resume generation {generation}/{opt.iterations}",flush=True)
    else:
        pos=rng.uniform(lb,ub,size=(n,6))
        seeds=np.asarray(seeds,dtype=float).reshape(-1,6)
        if not len(seeds) or not np.isfinite(seeds).all():raise ValueError("Missing/invalid seed designs")
        if np.any(seeds<lb-1e-7) or np.any(seeds>ub+1e-7):raise ValueError("Seed outside target bounds")
        keep=min(len(seeds),8,max(1,n//4))
        pos[:keep]=np.clip(seeds[:keep],lb,ub)
        # Preserve exact candidates plus a small reproducible local exploration.
        local=min(4,max(0,n//4))
        for i in range(local):
            pos[keep+i]=np.clip(seeds[i%keep]+.035*(ub-lb)*rng.normal(size=6),lb,ub)
        vel=np.zeros_like(pos)
        scores=np.array([evaluate(case,data,x,design_bounds=(lb,ub),peak_demand=peak)[0] for x in pos])
        pbest=pos.copy();pbest_scores=scores.copy();generation=0;elapsed=0.;history=[]
    def save():
        atomic_npz(checkpoint,signature=signature,generation=generation,pos=pos,vel=vel,scores=scores,
                   pbest=pbest,pbest_scores=pbest_scores,history=np.asarray(history,dtype=float),
                   rng_state=json.dumps(rng.bit_generator.state),elapsed=elapsed+time.perf_counter()-start)
    def report():
        k=best_index(pbest_scores)
        history.append([generation,n*(generation+1),1.-pbest_scores[k,0],pbest_scores[k,1],pbest_scores[k,2],
                        float(np.mean(pbest_scores[:,0]==0))])
    if not history:report();save()
    active=np.flatnonzero(ub>lb)
    if not len(active):raise RuntimeError("No active variables")
    while generation<opt.iterations:
        if opt.algorithm=="pso":
            g=pbest[best_index(pbest_scores)].copy()
            r1=rng.random(pos.shape);r2=rng.random(pos.shape)
            vel=opt.inertia*vel+opt.c1*r1*(pbest-pos)+opt.c2*r2*(g-pos)
            pos=np.clip(pos+vel,lb,ub)
            scores=np.array([evaluate(case,data,x,design_bounds=(lb,ub),peak_demand=peak)[0] for x in pos])
            for i in range(n):
                if lex_lt(scores[i],pbest_scores[i]):pbest[i]=pos[i];pbest_scores[i]=scores[i]
        elif opt.algorithm=="de":
            prev=pos.copy();prev_scores=scores.copy()
            for i in range(n):
                a,b,c=rng.choice(np.delete(np.arange(n),i),3,replace=False)
                mutant=np.clip(prev[a]+opt.de_f*(prev[b]-prev[c]),lb,ub)
                mask=rng.random(6)<opt.de_cr;mask[int(rng.choice(active))]=True
                trial=np.where(mask,mutant,prev[i])
                v=np.array(evaluate(case,data,trial,design_bounds=(lb,ub),peak_demand=peak)[0])
                if lex_lt(v,prev_scores[i]):pos[i]=trial;scores[i]=v
            pbest=pos.copy();pbest_scores=scores.copy()
        else:raise ValueError("Invalid algorithm")
        generation+=1;report();save()
        if show and (generation==1 or generation%50==0 or generation==opt.iterations):
            _,ev,f,v,c,frac=history[-1]
            print(f"    {opt.algorithm.upper()} {generation}/{opt.iterations} | eval={int(ev)} | feasible={bool(f)} | violation={v:.6g} | cost={c:,.2f}",flush=True)
        if stop_after is not None and generation>=stop_after:raise InterruptedError("Intentional checkpoint test")
    i=best_index(pbest_scores)
    return pbest[i].copy(),np.asarray(history),elapsed+time.perf_counter()-start
