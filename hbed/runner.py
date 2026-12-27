"""Orchestration around the exact, archived optimization implementation."""
from pathlib import Path
import sys, os, shutil, subprocess, json, importlib.util, contextlib, re
from .paths import ROOT, INPUTS, ENGINE, GENERATED, manifest, verify_engine, sha

@contextlib.contextmanager
def single_writer(path):
    """OS advisory lock releases on a crash; stale lock files do not prevent resume."""
    f=path.open("a+b")
    try:
        if os.name=="nt":
            import msvcrt
            if f.tell()==0:f.write(b"1");f.flush()
            f.seek(0)
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:raise RuntimeError("Another process is running this experiment")
        else:
            import fcntl
            try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError:raise RuntimeError("Another process is running this experiment")
        yield
    finally:
        f.close()

def stage_engine(run):
    runtime=run/"_engine";runtime.mkdir(exist_ok=True)
    # No silent overwrite on resume: a different source or input requires a fresh run ID.
    for base,dest in ((ENGINE,runtime),(INPUTS,runtime/"inputs")):
        for source in base.rglob("*"):
            if not source.is_file() or "__pycache__" in source.parts or source.suffix in (".pyc",".so",".dll",".dylib"):continue
            target=dest/source.relative_to(base);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if sha(target)!=sha(source):raise RuntimeError(f"Run source/input changed: {target}; choose a new run ID")
            else:shutil.copy2(source,target)
    return runtime

def choose_engine(runtime,request):
    # Explicitly use the same accelerator as requested. Auto prioritizes the
    # published Numba implementation; native is optional and built locally.
    if request=="auto":
        request="numba" if importlib.util.find_spec("numba") else ("native" if shutil.which("gcc") or shutil.which("clang") else "python")
    if request=="native":
        import platform
        suffix={"Windows":".dll","Darwin":".dylib"}.get(platform.system(),".so")
        binary=runtime/("h2_dispatch_native"+suffix)
        if not binary.exists():
            subprocess.run([sys.executable,str(runtime/"build_native.py")],check=True)
    if request=="numba" and importlib.util.find_spec("numba") is None:
        raise RuntimeError("Numba not installed. Run pip install -r requirements.txt or choose --engine native.")
    os.environ["H2_ENGINE"]=request
    return request

def run(args):
    verify_engine()
    from .inputs import reconstruct
    reconstruct()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",args.run_id):
        raise ValueError("Run ID must be a simple name with letters, digits, hyphens or underscores")
    quick=args.mode=="smoke"
    base=GENERATED/args.mode/args.run_id;base.mkdir(parents=True,exist_ok=True)
    print(f"[RUN] {args.mode.upper()} : {base}",flush=True)
    with single_writer(base/".run.lock"):
        runtime=stage_engine(base)
        chosen=choose_engine(runtime,args.engine)
        run_settings={"mode":args.mode,"engine":chosen,"profile_sha256":manifest()["profile_sha256"],"source_sha256":manifest()["source_sha256"]}
        settings=base/"experiment.json"
        if settings.exists() and json.loads(settings.read_text())!=run_settings:
            raise RuntimeError("Engine, input or source changed; use a new run ID")
        if not settings.exists():settings.write_text(json.dumps(run_settings,indent=2)+"\n",encoding="utf-8")
        # Import the signed engine only from this run's private staging directory.
        # Input reconstruction imports the unchanged parser; remove it so the
        # run engine resolves its own input directory.
        sys.modules.pop("prepare_merra2_inputs",None)
        sys.path.insert(0,str(runtime))
        import hydrogen_grid_extension_v6 as initial
        import hydrogen_grid_extension_v6_2 as refinement
        import run_merra2_2025 as original
        from h2_model_v6 import ACCELERATION
        assert ACCELERATION==chosen,(ACCELERATION,chosen)
        initial_dir=base/"initial"; final_dir=base/"final"
        ref=runtime/("reference_v6_1_smoke" if quick else "reference_v6_1")
        original.validate_input()
        if args.baseline_only or not ref.exists():
            print("[STAGE 1] Initial optimization and independent benchmark candidates",flush=True)
            cmd=["--groups","baseline" if args.baseline_only else "all","--profiles",str(runtime/"inputs/profiles.csv"),"--out",str(initial_dir)]
            if quick:cmd+=["--quick"]
            if not args.engine_plots:cmd+=["--no-plots"]
            if args.max_initial_cases is not None:cmd+=["--max-cases",str(args.max_initial_cases)]
            initial.main(cmd)
            if args.baseline_only:
                print("[STOP] Initial baseline only. Repeat without --baseline-only to continue.",flush=True);return
            if not original.prepare_reference(initial_dir,ref,quick):
                print("[STOP] Partial initial plan; repeat the same command to resume.",flush=True);return
        else:
            original.validate_reference(ref,quick)
        if args.initial_only:
            print("[STOP] Initial reference complete; repeat without --initial-only for refinement.",flush=True);return
        print("[STAGE 2] Candidate-seeded refinement and final common-pool evaluation",flush=True)
        cmd=["--out",str(final_dir)]
        if quick:cmd+=["--quick"]
        if not args.engine_plots:cmd+=["--no-plots"]
        if args.max_refinement_runs is not None:cmd+=["--max-runs",str(args.max_refinement_runs)]
        refinement.main(cmd)
        complete=final_dir/"completion_status.json"
        if complete.exists():
            status=json.loads(complete.read_text())
            assert status["completed"] and status["mode"]==("SMOKE_ONLY" if quick else "RESEARCH")
            print("[COMPLETE] Numerical results in",final_dir,flush=True)
            if not quick:
                from .reporting import reproduce
                report=base/"report"
                if (report/"report_manifest.json").is_file():
                    print("[REPORT] Existing completed report retained.")
                elif report.exists():
                    print("[REPORT] Partial report exists; use reproduce --source research --run-id "+args.run_id+" --report-id report-retry.")
                else:reproduce(final_dir,report,fresh=True)
            else:print("SMOKE ONLY: results are not suitable for publication.",flush=True)
        else:print("[STOP] Refinement paused; repeat the same command to resume.",flush=True)
