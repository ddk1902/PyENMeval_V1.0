# C21-A setup: integridad + toolchain (solo lectura/escritura audit)
import hashlib, json, subprocess, sys, platform, shutil
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
O = ROOT/".audit_jsonl"
PROD = ["pyenmeval/_glmnet_l1_cd.py","pyenmeval/maxnet_model.py","pyenmeval/enmevaluate.py","pyenmeval/feature_generation.py","pyenmeval/metrics.py","pyenmeval/data_split.py","pyenmeval/run_kfold.py","pyenmeval/run_jackknife.py","pyenmeval/utils.py","pyenmeval/maxent_wrapper.py","pyenmeval/__init__.py"]
def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20), b""): h.update(c)
    return h.hexdigest().upper()
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
        return {"code":r.returncode,"out":(r.stdout or "")[:3000],"err":(r.stderr or "")[:1500]}
    except Exception as e:
        return {"code":-1,"out":"","err":repr(e)}
prod={f:sha256(ROOT/f) for f in PROD}
RSCRIPT=r"C:/Program Files/R/R-4.4.2/bin/x64/Rscript.exe"
tools={}
for t in ["gcc","g++","make","cmake","R"]:
    tools[t]=shutil.which(t)
tools["Rscript_path_exists"]=Path(RSCRIPT).exists()
tools["rtools_dirs"]=[str(p) for p in Path("C:/").glob("*") if "rtools" in p.name.lower()]
tools["R_version"]=run([RSCRIPT,"--version"])
tools["R_pkg"]=run([RSCRIPT,"-e","cat(as.character(getRversion()));cat('|');cat(as.character(packageVersion('glmnet')))"])
tools["R_cc"]=run([RSCRIPT,"-e","cat(R.version$platform,'|',Sys.getenv('RTOOLS45_HOME'),'|',Sys.getenv('PATH'))"])
tools["R_Rcpp"]=run([RSCRIPT,"-e","cat(as.character(packageVersion('Rcpp')));cat('|');cat(as.character(packageVersion('RcppEigen')))"])
tools["R_Makeconf"]=run([RSCRIPT,"R","CMD","config","CC"])
tarball=O/"phase36_5_c20_glmnet_4.1-10.tar.gz"
out={"head":run(["git","rev-parse","HEAD"])["out"].strip(),"prod":prod,"py":sys.version.replace("\n"," "),"numpy":__import__("numpy").__version__,"platform":platform.platform(),"tools":tools,"tarball_exists":tarball.exists(),"tarball_sha256":(sha256(tarball) if tarball.exists() else None),"tarball_size":(tarball.stat().st_size if tarball.exists() else None)}
(O/"phase36_5_c21_setup_raw.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print("c21-setup head="+out["head"][:8]+" tarball="+str(out["tarball_sha256"])[:12]+" gcc="+str(tools["gcc"]))
