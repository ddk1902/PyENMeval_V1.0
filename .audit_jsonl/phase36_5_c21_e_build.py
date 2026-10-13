# C21-E compila copia aislada en Rlib propia (sin tocar instalacion normal)
import subprocess, sys
from pathlib import Path
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
RLIB=O/"phase36_5_c21_Rlib"; RLIB.mkdir(exist_ok=True)
RBIN=r"C:/Program Files/R/R-4.4.2/bin/x64/R.exe"
SRC=ROOT/"phase36_5_c21_src/glmnet-c21"
env=None
import os
env=dict(os.environ)
env["R_LIBS"]=str(RLIB)
r=subprocess.run([RBIN,"CMD","INSTALL","--library="+str(RLIB),str(SRC)],capture_output=True,text=True,timeout=1800)
(O/"phase36_5_c21_install.log").write_text("RC=%d\nSTDOUT:\n%s\nSTDERR:\n%s"%(r.returncode,r.stdout[-8000:],r.stderr[-8000:]),encoding="utf-8")
print("install-RC=",r.returncode)
print((r.stdout or "")[-1500:])
print((r.stderr or "")[-1500:])
