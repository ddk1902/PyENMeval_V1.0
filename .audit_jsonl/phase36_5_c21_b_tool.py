# C21-B toolchain real: R CMD config + RBuildTools (sin instalar nada)
import json, subprocess
from pathlib import Path
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
RSCRIPT=r"C:/Program Files/R/R-4.4.2/bin/x64/Rscript.exe"
RBIN=r"C:/Program Files/R/R-4.4.2/bin/x64/R.exe"
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
        return {"code":r.returncode,"out":(r.stdout or "")[:3000],"err":(r.stderr or "")[:1500]}
    except Exception as e:
        return {"code":-1,"out":"","err":repr(e)}
out={}
out["R_exe_exists"]=Path(RBIN).exists()
out["R_CMD_config_CC"]=run([RBIN,"CMD","config","CC"])
out["R_CMD_config_CXX"]=run([RBIN,"CMD","config","CXX"])
out["R_CMD_config_MAKE"]=run([RBIN,"CMD","config","MAKE"])
out["ls_RBuildTools"]=[str(p) for p in Path("C:/RBuildTools").glob("*")] if Path("C:/RBuildTools").exists() else None
out["ls_mingw64_bin"]=None
for cand in [Path("C:/RBuildTools/4.4/x86_64-w64-mingw32.static.posix/bin"),Path("C:/RBuildTools/4.4/usr/bin")]:
    if cand.exists():
        out["ls_mingw64_bin"]=[x.name for x in cand.iterdir()][:30]
        break
out["gcc_direct"]=run([str(Path("C:/RBuildTools/4.4/x86_64-w64-mingw32.static.posix/bin/gcc.exe")),"--version"]) if Path("C:/RBuildTools/4.4/x86_64-w64-mingw32.static.posix/bin/gcc.exe").exists() else None
out["make_direct"]=run([str(Path("C:/RBuildTools/4.4/usr/bin/make.exe")),"--version"]) if Path("C:/RBuildTools/4.4/usr/bin/make.exe").exists() else None
out["src_makevars"]=(ROOT/".audit_jsonl/phase36_5_c20_src/glmnet/src/Makevars").read_text() if (ROOT/".audit_jsonl/phase36_5_c20_src/glmnet/src/Makevars").exists() else None
(O/"phase36_5_c21_toolchain_raw.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(json.dumps({"CC":out["R_CMD_config_CC"],"CXX":out["R_CMD_config_CXX"],"RBuildTools":out["ls_RBuildTools"],"gcc":(out["gcc_direct"] or {}).get("out","")[:200]},indent=1))
