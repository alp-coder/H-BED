"""Spyder entry point. Change ACTION/MODE only after the first validation."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hbed.pipeline import main
ACTION = "verify"  # verify, plan, reproduce, run
MODE = "smoke"     # smoke or research; research is computationally intensive
RUN_ID = "run-001"
ENGINE = "auto"     # auto, numba, native, python
BASELINE_ONLY = True  # first experiment: six initial architectures only
if __name__ == "__main__":
    args = [ACTION]
    if ACTION == "run":
        args += ["--mode", MODE, "--run-id", RUN_ID, "--engine", ENGINE]
        if BASELINE_ONLY:
            args += ["--baseline-only"]
    main(args)
