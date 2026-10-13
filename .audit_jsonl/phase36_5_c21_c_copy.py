# C21-C copia experimental + manifiesto (fuente original intacta)
import hashlib, json, shutil
from pathlib import Path
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
SRC=O/"phase36_5_c20_src/glmnet"
DST=Path(r"C:/Users/gomez/PyENMeval_V1.0/phase36_5_c21_src/glmnet-c21")
def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20), b""): h.update(c)
    return h.hexdigest().upper()
files=[p for p in SRC.rglob("*") if p.is_file()]
man={str(p.relative_to(SRC)).replace("\\","/"):sha256(p) for p in files}
(O/"phase36_5_c21_manifest_pristine.json").write_text(json.dumps({"root":".audit_jsonl/phase36_5_c20_src/glmnet","n_files":len(man),"sha256":man},indent=1),encoding="utf-8")
if DST.exists(): shutil.rmtree(DST)
shutil.copytree(SRC,DST)
# renombra DESCRIPTION Package para aislamiento (unico cambio funcional: nombre)
desc=(DST/"DESCRIPTION").read_text()
desc2=desc.replace("Package: glmnet","Package: glmnetC21",1)
(DST/"DESCRIPTION").write_text(desc2)
print("copy-ok n="+str(len(man))+" rename="+str("glmnetC21" in desc2))
