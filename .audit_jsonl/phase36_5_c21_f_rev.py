# C21-F revierte renombre: Package glmnet en Rlib aislada (aislamiento por R_LIBS)
from pathlib import Path
import shutil, subprocess
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
C21=ROOT/"phase36_5_c21_src/glmnet-c21"
t=(C21/"DESCRIPTION").read_text()
t=t.replace("Package: glmnetC21","Package: glmnet",1)
(C21/"DESCRIPTION").write_text(t)
RLIB=O/"phase36_5_c21_Rlib"
if (RLIB/"glmnetC21").exists(): shutil.rmtree(RLIB/"glmnetC21")
if (RLIB/"00LOCK-glmnet-c21").exists(): shutil.rmtree(RLIB/"00LOCK-glmnet-c21")
if (RLIB/"glmnet").exists(): shutil.rmtree(RLIB/"glmnet")
if (RLIB/"00LOCK").exists(): shutil.rmtree(RLIB/"00LOCK")
print("revert-ok")
