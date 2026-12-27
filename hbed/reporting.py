"""Generate the publication numerical tables and plots in a NEW report folder."""
from pathlib import Path
import shutil,json,subprocess,sys
import pandas as pd
from .paths import ROOT, PUBLISHED
from .tables import export

def convergence(data,dest):
    status=pd.read_csv(data/"refinement_status.csv");frames=[]
    for r in status[(status.group=="baseline") & status.architecture.isin(["GRID_PV_H2","OFFGRID_PV_WT_BESS_DG_H2"])].itertuples():
        q=pd.read_csv(data/"refinement_runs"/r.run_id/"convergence.csv")
        q["architecture"]=r.architecture;q["algorithm"]=r.algorithm;q["seed"]=r.seed;frames.append(q)
    pd.concat(frames,ignore_index=True).to_csv(dest/"baseline_refinement_convergence.csv",index=False)

def reproduce(data,dest,fresh=False):
    data=Path(data);dest=Path(dest)
    if dest.resolve().is_relative_to(PUBLISHED.resolve()):raise RuntimeError("Published evidence is read-only")
    if dest.exists():raise RuntimeError(f"Report already exists: {dest}. Select a new report ID.")
    status=json.loads((data/"completion_status.json").read_text())
    if not(status["completed"] and status["mode"]=="RESEARCH"):raise RuntimeError("The publication report requires completed research-budget output, not smoke output")
    dest.mkdir(parents=True)
    d=dest/"data";d.mkdir()
    for f in data.iterdir():
        if f.is_file() and f.suffix in (".csv",".json"):shutil.copy2(f,d/f.name)
    if fresh:
        # Engine exports the unchanged first-stage statistics under historical
        # internal filenames. Provide the publication-facing aliases here.
        aliases={"v61_original_optimizer_benchmark_summary.csv":"matched_budget_benchmark_summary.csv","v61_original_optimizer_benchmark_runs.csv":"matched_budget_benchmark_runs.csv","v61_original_paired_seed_hbed_summary.csv":"independent_seed_hbed_summary.csv"}
        for src,tgt in aliases.items():
            if not (d/tgt).exists():shutil.copy2(d/src,d/tgt)
        convergence(data,d)
    n=export(d,dest/"tables",check=not fresh,fresh=fresh)
    # Original publication plotting source, copied into a new isolated
    # data/figures layout. It uses the same archive inputs as the manuscript.
    (dest/"scripts").mkdir()
    shutil.copy2(ROOT/"scripts/generate_figures.py",dest/"scripts/generate_figures.py")
    # Fixed publication plot positions are only appropriate for the exact archived
    # data. New results receive automatically scaled, neutral diagnostic plots.
    if not fresh:
        subprocess.run([sys.executable,str(dest/"scripts/generate_figures.py"),"--data",str(d),"--out",str(dest/"figures")],check=True)
    else:
        diagnostic(d,dest/"figures")
    info={"source":"new independent research run" if fresh else "immutable submitted publication archive","numeric_tables":n,"notes":"Fresh generated results are not substituted for the manuscript archive. Figure 1 is the separate conceptual TikZ diagram in docs/.","figures":len(list((dest/"figures").glob("*.pdf")))}
    (dest/"report_manifest.json").write_text(json.dumps(info,indent=2)+"\n")
    print("[REPORT]",dest,info,flush=True)

def diagnostic(d,f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f.mkdir()
    b=pd.read_csv(d/"baseline_architecture_summary.csv");h=pd.read_csv(d/"hbed_summary.csv")
    def save(fig,n):
        fig.tight_layout();fig.savefig(f/(n+".pdf"));fig.savefig(f/(n+".png"),dpi=240);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5));ax.barh(b.architecture,b.lcoh_usd_per_kg,color=["#367ba0" if v else "#aaa" for v in b.feasible]);ax.set_xlabel("LCOH (USD/kg; gray = infeasible diagnostic)");save(fig,"architecture_lcoh")
    fig,ax=plt.subplots(figsize=(9,5))
    g=h[h.group.eq("baseline")].sort_values("gecc_usd_per_km")
    ax.plot(g.gecc_usd_per_km,g.hbed_km,"o-");ax.axhline(100,ls="--",color="gray");ax.set(xlabel="GECC (USD/km)",ylabel="H-BED (km; >100 conditional extrapolation)");save(fig,"baseline_hbed")
    fig,ax=plt.subplots(figsize=(10,5))
    tech=h[(h.group.isin(["technology","baseline"]))&h.gecc_usd_per_km.eq(40000)]
    ax.barh(tech.condition,tech.hbed_km);ax.set_xlabel("H-BED (km), GECC 40,000 USD/km");save(fig,"technology_sensitivity")
