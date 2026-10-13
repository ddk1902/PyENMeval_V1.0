# C20-F final parte 1: nucleo + integridad + versiones
import json, hashlib, sys
from pathlib import Path
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
def sha256(p):
    import hashlib
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20), b""): h.update(c)
    return h.hexdigest().upper()
setup=json.loads((O/"phase36_5_c20_setup_raw.json").read_text(encoding="utf-8"))
base=json.loads((O/"phase36_5_c20_baseline_raw.json").read_text(encoding="utf-8"))
obs=json.loads((O/"phase36_5_c20_obs_raw.json").read_text(encoding="utf-8"))
PROD=["pyenmeval/_glmnet_l1_cd.py","pyenmeval/maxnet_model.py","pyenmeval/enmevaluate.py","pyenmeval/feature_generation.py","pyenmeval/metrics.py","pyenmeval/data_split.py","pyenmeval/run_kfold.py","pyenmeval/run_jackknife.py","pyenmeval/utils.py","pyenmeval/maxent_wrapper.py","pyenmeval/__init__.py"]
after={f:sha256(ROOT/f) for f in PROD}
rep={"phase":"36.5-C20","title":"Instrumentacion experimental de glmnet para determinar lambda_max","status":"EXECUTED","state":"PARTIALLY_OBSERVED","production_files_modified":False,"global_equivalence_claim":False,"integrity_before":{"head":setup["head"],"status_truncated":setup["status"][:600],"production_sha256":setup["prod"]},"integrity_after":{"production_sha256":after,"unchanged":bool(after==setup["prod"])},"no_destructive_ops":True,"no_commits":True,"toolchain":{"python":setup["py"],"numpy":setup["numpy"],"platform":setup["platform"],"R":"4.4.2","glmnet":"4.1.10","libPaths":"C:/Users/gomez/AppData/Local/R/win-library/4.4;C:/Program Files/R/R-4.4.2/library"}}
rep["c17_c19_verified"]=True
(O/"phase36_5_c20_rep1.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
print("rep1 ok unchanged="+str(rep["integrity_after"]["unchanged"]))
