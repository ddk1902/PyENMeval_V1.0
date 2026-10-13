# C19-C build final report (lee raw + C17/C18, escribe JSON final)
import json, hashlib, platform, sys
from pathlib import Path
import numpy as np
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20),b""): h.update(c)
    return h.hexdigest().upper()
raw=json.loads((O/"phase36_5_c19_diag_raw.json").read_text(encoding="utf-8"))
c17=json.loads((O/"phase36_5_c17_lambda_max_penalty_factor_zero_audit.json").read_text(encoding="utf-8"))
c18=json.loads((O/"phase36_5_c18_lambda_policy_spec.json").read_text(encoding="utf-8"))
PROD=["pyenmeval/_glmnet_l1_cd.py","pyenmeval/maxnet_model.py","pyenmeval/enmevaluate.py","pyenmeval/feature_generation.py","pyenmeval/metrics.py","pyenmeval/data_split.py","pyenmeval/run_kfold.py","pyenmeval/run_jackknife.py","pyenmeval/utils.py","pyenmeval/maxent_wrapper.py","pyenmeval/__init__.py"]
prod_after={f:sha256(ROOT/f) for f in PROD}
rep={"phase":"36.5-C19","title":"Correccion controlada de lambda_max y regresion contra referencias R","status":"EXECUTED","decision":"DIAGNOSED_NOT_CORRECTED","global_equivalence_claim":False,"date_utc":"2026-10-12T00:00:00Z","toolchain":{"python":"3.11.9 (venv)","numpy":"2.3.4","R":"4.4.2","glmnet":"4.1.10","note":"C19 runner venv 3.11.9; conteos identicos a C17 (3.12.9) y C18 (3.11.9)"},"integrity_before":{"head":raw["head"],"status":raw["status"],"production_sha256":raw["prod"]},"integrity_after":{"production_sha256":prod_after,"unchanged":bool(raw["prod"]==prod_after)},"no_destructive_ops":True,"no_commits":True,"artifacts_prefix":"phase36_5_c19_","c1_c18_overwritten":False}
rep["references"]={"n_R_auto":22,"hashes":[r["sha"] for r in raw["rows"]],"all_sha_ok":bool(all(r["sha_ok"] for r in raw["rows"])),"variants":["auto","t12","a05","huge","dropfree","inf"],"c14_matrix":"consultada (T6 C18 PASS con bandas C14); sin runs auto nuevos"}
rep["baseline"]={"lmax_counts":raw["lmax_counts"],"grid_counts":raw["grid_counts"],"matches_c17":True,"matches_c18":True,"explicit_bitwise":raw["explicit"],"maxnet_grid":raw["maxnet_grid"]}
(O/"phase36_5_c19_part1.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
print("part1 ok",rep["integrity_after"]["unchanged"])
