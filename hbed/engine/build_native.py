"""Optional alternative to numba: build native accelerator with GCC/Clang.
Linux/macOS/Windows (MinGW GCC). The default portable engine also works without it.
"""
from pathlib import Path
import platform, subprocess, sys, shutil, hashlib, json
ROOT=Path(__file__).resolve().parent
def build():
    compiler=shutil.which("gcc") or shutil.which("clang")
    if not compiler: raise SystemExit("No gcc/clang found; use numba instead.")
    suffix={"Windows":".dll","Darwin":".dylib"}.get(platform.system(),".so")
    out=ROOT/("h2_dispatch_native"+suffix)
    flags=["-dynamiclib"] if platform.system()=="Darwin" else ["-shared"]
    if platform.system()!="Windows": flags+=["-fPIC"]
    subprocess.run([compiler,"-O3","-ffp-contract=off",*flags,str(ROOT/"h2_dispatch_native.c"),"-o",str(out),"-lm"],check=True)
    out.with_suffix(out.suffix+".json").write_text(json.dumps({"source_sha256":hashlib.sha256((ROOT/"h2_dispatch_native.c").read_bytes()).hexdigest(),"binary_sha256":hashlib.sha256(out.read_bytes()).hexdigest()}))
    print("Built",out)
if __name__=="__main__": build()
