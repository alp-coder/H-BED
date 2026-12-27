from pathlib import Path
import hashlib
ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
ENGINE = ROOT / "hbed" / "engine"
PUBLISHED = ROOT / "results" / "published"
GENERATED = ROOT / "results" / "generated"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def manifest():
    import json
    return json.loads((PUBLISHED / "data" / "run_manifest.json").read_text(encoding="utf-8"))["context"]

def verify_engine():
    m = manifest()
    for name, digest in m["source_sha256"].items():
        if sha(ENGINE / name) != digest:
            raise RuntimeError(f"Archived engine changed: {name}")
    if sha(INPUTS / "profiles.csv") != m["profile_sha256"]:
        raise RuntimeError("Published normalized input differs from the run manifest")
