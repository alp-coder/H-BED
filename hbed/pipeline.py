"""User-facing command-line interface."""
import argparse,json,sys
from pathlib import Path
from .paths import ROOT, PUBLISHED, GENERATED, ENGINE

def main(argv=None):
    if sys.flags.optimize: raise RuntimeError("Run with standard Python; optimized -O mode disables scientific assertions.")
    p=argparse.ArgumentParser(description="Hydrogen Break-Even Distance (H-BED) reproducibility pipeline")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("plan",help="List the exact publication plans without optimization")
    v=sub.add_parser("verify",help="Validate code, inputs, published tables and six baseline hourly traces")
    v.add_argument("--full-archive",type=Path,help="Optional full raw research archive for all 338 cases")
    sub.add_parser("validate-inputs",help="Reconstruct the active 8760-hour profiles and verify source data")
    a=sub.add_parser("run",help="Run or resume independent optimization; never overwrite published results")
    a.add_argument("--mode",choices=("smoke","research"),default="smoke")
    a.add_argument("--run-id",default="run-001")
    a.add_argument("--engine",choices=("auto","numba","native","python"),default="auto")
    a.add_argument("--baseline-only",action="store_true")
    a.add_argument("--initial-only",action="store_true")
    a.add_argument("--max-initial-cases",type=int)
    a.add_argument("--max-refinement-runs",type=int)
    a.add_argument("--engine-plots",action="store_true",help="Also save the original engine's diagnostic plots")
    b=sub.add_parser("reproduce",help="Recreate figures and all ten tables without optimization")
    b.add_argument("--source",choices=("published","research"),default="published")
    b.add_argument("--run-id",default="run-001")
    b.add_argument("--report-id",default="report-001")
    args=p.parse_args(argv)
    if args.command=="plan":
        from .paths import verify_engine
        from .inputs import reconstruct
        verify_engine();reconstruct()
        sys.path.insert(0,str(ENGINE))
        from hydrogen_grid_extension_v6 import plan
        from h2_optimize_v6 import Optimizer
        from h2_plan_v62 import build_plan
        jobs,index=plan(Optimizer(),{"plan_only":True},False)
        t,m,r=build_plan()
        print(f"Initial: {len(jobs)} distinct cases, {len(index)} mappings")
        print(f"Final: {len(t)} distinct cases, {len(m)} mappings, {len(r)} refinement runs")
        print(index.groupby("group",sort=False).case_id.nunique().to_string())
    elif args.command=="validate-inputs":
        from .paths import verify_engine
        from .inputs import reconstruct
        verify_engine();print(json.dumps(reconstruct(),indent=2))
    elif args.command=="verify":
        from .audit import verify
        verify(args.full_archive)
    elif args.command=="run":
        if any(x is not None and x<0 for x in [args.max_initial_cases,args.max_refinement_runs]):p.error("Execution limits must be nonnegative")
        from .runner import run
        run(args)
    else:
        from .reporting import reproduce
        import re
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",x) for x in (args.report_id,args.run_id)):
            p.error("IDs must be simple names")
        if args.source=="published":
            reproduce(PUBLISHED/"data",GENERATED/"reproduction"/args.report_id)
        else:
            root=GENERATED/"research"/args.run_id
            reproduce(root/"final",root/args.report_id,fresh=True)
if __name__=="__main__":main()
