# C20-A setup: integridad + versiones (solo lectura/escritura audit, no toca prod)
import hashlib, json, subprocess, sys, platform
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
O = ROOT/".audit_jsonl"
PROD = ["pyenmeval/_glmnet_l1_cd.py","pyenmeval/maxnet_model.py","pyenmeval/enmevaluate.py","pyenmeval/feature_generation.py","pyenmeval/metrics.py","pyenmeval/data_split.py","pyenmeval/run_kfold.py","pyenmeval/run_jackknife.py","pyenmeval/utils.py","pyenmeval/maxent_wrapper.py","pyenmeval/__init__.py"]
def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20), b""): h.update(c)
    return h.hexdigest().upper()
def run(cmd, cwd=str(ROOT)):
    try:
        r=subprocess.run(cmd,cwd=cwd,capture_output=True,text=True,timeout=120)
        return {"code":r.returncode,"out":(r.stdout or "")[:4000],"err":(r.stderr or "")[:2000]}
    except Exception as e:
        return {"code":-1,"out":"","err":repr(e)}
prod={f:sha256(ROOT/f) for f in PROD}
head=run(["git","rev-parse","HEAD"])
status=run(["git","status","--porcelain","--","pyenmeval","tests",".audit_jsonl","utils"])
RSCRIPT=r"C:/Program Files/R/R-4.4.2/bin/x64/Rscript.exe"
rver=run([RSCRIPT,"--version"])
rinfo=run([RSCRIPT,"-e","cat(as.character(getRversion()));cat('|');cat(as.character(packageVersion('glmnet')));cat('|');cat(.libPaths(),sep=';')"])
out={"head":head["out"].strip(),"status":status["out"],"prod":prod,"py":sys.version.replace("\n"," "),"numpy":__import__("numpy").__version__,"platform":platform.platform(),"rscript_exists":Path(RSCRIPT).exists(),"r_version_raw":rver,"r_info_raw":rinfo}
(O/"phase36_5_c20_setup_raw.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print("setup-ok head="+out["head"][:8]+" rscript="+str(out["rscript_exists"]))
