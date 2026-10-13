# C19-E final: valida roundtrip y renombra a informe obligatorio
import json
from pathlib import Path
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
rep=json.loads((O/"phase36_5_c19_part2.json").read_text(encoding="utf-8"))
s=json.dumps(rep); rep2=json.loads(s)
assert rep2["decision"]=="DIAGNOSED_NOT_CORRECTED"
assert rep2["global_equivalence_claim"]==False
assert len(rep2["results_by_case"])==22
assert rep2["integrity_after"]["unchanged"]==True
assert rep2["files_modified"]==[]
(O/"phase36_5_c19_lambda_max_correction.json").write_text(json.dumps(rep2,indent=2),encoding="utf-8")
print("final ok",len(s),"cases",len(rep2["results_by_case"]))
