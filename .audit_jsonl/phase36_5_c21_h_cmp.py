# C21-H ejecuta normal + instrumentada y compara (criterios estrictos previos)
import subprocess, json
from pathlib import Path
import numpy as np
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
RSCRIPT=r"C:/Program Files/R/R-4.4.2/bin/x64/Rscript.exe"
def run(env_extra, tag):
    import os
    env=dict(os.environ); env.update(env_extra); env["C21_TAG"]=tag
    r=subprocess.run([RSCRIPT,str(O/"phase36_5_c21_g_run.R")],capture_output=True,text=True,timeout=900,env=env)
    (O/f"phase36_5_c21_run_{tag}.log").write_text("RC=%d\nOUT:\n%s\nERR:\n%s"%(r.returncode,r.stdout,r.stderr),encoding="utf-8")
    return r
def loadv(p): return np.atleast_1d(np.loadtxt(str(p), delimiter=","))
import os
base_env={k:v for k,v in os.environ.items() if k!="R_LIBS"}
r1=run(base_env,"orig")
print("orig-RC=",r1.returncode); print((r1.stdout or "")[-800:])
r2=run({**base_env,"R_LIBS":str(O/"phase36_5_c21_Rlib")+";C:/Users/gomez/AppData/Local/R/win-library/4.4;C:/Program Files/R/R-4.4.2/library"},"inst")
print("inst-RC=",r2.returncode); print((r2.stdout or "")[-800:])
comp={}
for ds,tg in [("H","B"),("H","C"),("C15","E")]:
    lo=loadv(O/f"phase36_5_c21_{ds}{tg}_orig_lambda.csv"); li=loadv(O/f"phase36_5_c21_{ds}{tg}_inst_lambda.csv")
    ref=loadv(O/f"_c17_R_{ds}_{tg}_auto_lambda.csv")
    comp[f"{ds}/{tg}"]={"K_orig":int(lo.size),"K_inst":int(li.size),"K_ref":int(ref.size),
      "maxdiff_inst_vs_orig":float(np.max(np.abs(li-lo))),"maxdiff_inst_vs_ref":float(np.max(np.abs(li-ref))),
      "bitwise_inst_vs_orig":bool(np.array_equal(li,lo)),"bitwise_inst_vs_ref":bool(np.array_equal(li,ref))}
    tr=O/f"phase36_5_c21_trace_{ds}{tg}_inst.txt"
    comp[f"{ds}/{tg}"]["trace_lines"]=len(tr.read_text().splitlines()) if tr.exists() else 0
(O/"phase36_5_c21_compare_raw.json").write_text(json.dumps(comp,indent=2),encoding="utf-8")
print(json.dumps(comp,indent=1))
