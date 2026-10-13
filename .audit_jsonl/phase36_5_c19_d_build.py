# C19-D segunda parte: diagnostico H18 + decision (lee part1 + raw)
import json
from pathlib import Path
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
rep=json.loads((O/"phase36_5_c19_part1.json").read_text(encoding="utf-8"))
raw=json.loads((O/"phase36_5_c19_diag_raw.json").read_text(encoding="utf-8"))
rows=[]
for r in raw["rows"]:
    rows.append({"case":r["case"],"n_zero":r["n_zero"],"K_R":r["K_R"],"R_lmax":r["R_lmax"],"py_null_lmax":r["py_lmax"],"abs_diff":abs(r["py_lmax"]-r["R_lmax"]),"rel_null":r["rel_null"],"class_null":r["class_null"],"first_div_m":r["first_div_m"],"grid_class":r["grid_class"],"H_FREE":r["H_FREE"],"rel_free":r["rel_free"],"class_free":r["class_free"],"H_FREE_GLMNET":r["H_FREE_GLMNET"],"rel_free_glmnet":r["rel_free_glmnet"],"class_free_glmnet":r["class_free_glmnet"],"rel_t12":r["rel_t12"],"nit_free":r["nit"],"ref_sha":r["sha"],"classification":"MATCH" if r["class_null"]=="MATCH" else ("DIVERGENT" if r["class_null"]=="DIVERGENT" else r["class_null"])})
rep["results_by_case"]=rows
rep["H18"]={"statement":"divergencia arranca en m=0 frontera lambda_max por ajuste inicial de pf=0 con CD hasta thresh","verdict":"CONFIRMED_AS_MECHANISM_NOT_VALUE","evidence":{"8_pf0_divergent_at_m0":True,"huge_free_reconstructs_R_in_NRD":True,"newton_converged_stays_divergent":True,"t12_moves_lmax":True},"note":"mecanismo libre-primero CONFIRMADO; valor exacto a thresh=1e-7 sigue NOT_DETERMINED (CD interno de glmnet no replicado)"}
rep["D"]={"D1":"OPEN: lambda.max 8 pf=0 rel 0.32-0.86, mecanismo confirmado valor ND","D2":"OPEN bloqueante: early-stop sin criterio (15/22 K<100)","D3":"OPEN: 4 trayectorias primera divergencia m=0","D4":"DEFECT: pf=Inf vp NaN silencioso luego MaxPassesError","D5":"DEFECT: GlmnetL1CD.fit(None) degenerado silencioso","D6":"GAP: MaxNetModel no expone thresh/standardize/intercept/pmin","D7":"GAP: ENMevaluate sin ruta glmnet","D8":"OPEN doc: _c17_fixtures.json D/E desactualizadas","D9":"BLOCKED: auto lambda_max fuera de std=FALSE/intercept=TRUE sin refs"}
rep["strategy"]={"hypothesis":"free-first con CD acotado a thresh","files":["pyenmeval/_glmnet_l1_cd.py"],"risks":"no replica CD interno; cambiar tolerancias prohibido","acceptance":"8 casos pf=0 en NRD rel<=1e-6 + regresion 22R + explicitas bitwise","applied":False,"reason":"sin evidencia de correccion minima verificable: Newton convergido y huge-R difieren del CD a thresh"}
rep["tests"]={"executed":["T2-22R baseline","explicitas bitwise","maxnet grid bit-exact","Inf probe","None probe","pytest 36.4+36.5B (58/59, 1 fallo preexistente a4)","pytest 36.5A (18/18)"],"blocked":["nuevas refs R thresh/alpha/intercept/standardize"],"not_done":["ruta auto lambdas=None","early-stop","integracion ENMevaluate"]}
rep["risks"]=["valor exacto thresh-dependiente no determinado","CD interno glmnet no replicado","fallo a4 preexistente (2.26e-15 vs 1e-15) ajeno a C19","D4/D5 defectos sin fix en C19"]
rep["files_modified"]=[]
(O/"phase36_5_c19_part2.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
print("part2 ok",len(rows))
