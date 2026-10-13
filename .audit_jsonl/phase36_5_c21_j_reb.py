# C21-J rebuild limpio: borra objetos/DLL viejos de la copia y reinstala
import shutil, subprocess
from pathlib import Path
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
C21=ROOT/"phase36_5_c21_src/glmnet-c21"
for pat in ["src/*.o","src/*.so","src/*.dll"]:
    for p in C21.glob(pat):
        try: p.unlink()
        except Exception: pass
RLIB=O/"phase36_5_c21_Rlib"
for d in [RLIB/"glmnet",RLIB/"00LOCK-glmnet-c21",RLIB/"00LOCK"]:
    if d.exists(): shutil.rmtree(d)
RBIN=r"C:/Program Files/R/R-4.4.2/bin/x64/R.exe"
import os
env=dict(os.environ); env["R_LIBS"]=str(RLIB)
r=subprocess.run([RBIN,"CMD","INSTALL","--library="+str(RLIB),str(C21)],capture_output=True,text=True,timeout=1800,env=env)
(O/"phase36_5_c21_install2.log").write_text("RC=%d\nOUT:\n%s\nERR:\n%s"%(r.returncode,r.stdout[-6000:],r.stderr[-6000:]),encoding="utf-8")
print("rebuild-RC=",r.returncode)
