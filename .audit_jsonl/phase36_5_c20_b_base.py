# C20-B baseline: 3 casos foco (1 cero / varios ceros / libre correlacionada)
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M
O = ROOT/".audit_jsonl"; F = ROOT/"tests/fixtures/phase36_4"
def loadv(p): return np.atleast_1d(np.loadtxt(str(p), delimiter=","))
def loadm(p): return np.loadtxt(str(p), delimiter=",", ndmin=2)
def sha256f(p):
    import hashlib
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20), b""): h.update(c)
    return h.hexdigest().upper()
def cls(rel):
    return "MATCH" if rel<=1e-12 else ("NRD" if rel<=1e-6 else "DIVERGENT")
cases=[("H","B","un factor cero"),("H","C","varios factores cero"),("C15","E","libre + no-uniforme")]
c17c=json.loads((O/"_c17_compare.json").read_text(encoding="utf-8"))
out=[]
for ds,tag,desc in cases:
    if ds=="H": X=loadm(F/"H_mm.csv"); y=loadv(F/"H_p.csv"); w=loadv(F/"H_w.csv")
    elif ds=="C15": X=loadm(O/"_c15_X.csv"); y=loadv(O/"_c15_y.csv"); w=loadv(O/"_c15_w.csv")
    n,p=X.shape; wn=w/w.sum()
    std=M.weighted_standardize(X,wn,intr=True,isd=False)
    null=M.compute_null_state(std.Xs,y,wn,has_intercept=True)
    pf=loadv(O/f"_c17_{ds}_pf_{tag}.csv"); lamR=loadv(O/f"_c17_R_{ds}_{tag}_auto_lambda.csv")
    vp=M.normalize_penalty_factors(pf,p)
    pyl=M.compute_lambda_max(null.grad,vp,std.ju,alpha=1.0)
    rel=abs(pyl-lamR[0])/abs(lamR[0])
    c=c17c["datasets"][ds]["cases"][tag]
    rec=c["python_production"]
    out.append({"case":f"{ds}/{tag}","desc":desc,"R_lmax":float(lamR[0]),"py_lmax":pyl,"rel":float(rel),"class":cls(rel),"first_div_m":rec.get("first_sequence_divergence_index"),"ref_sha":sha256f(O/f"_c17_R_{ds}_{tag}_auto_lambda.csv"),"rec_sha":c["R_reference"]["lambda_csv_sha256"],"sha_ok":bool(sha256f(O/f"_c17_R_{ds}_{tag}_auto_lambda.csv")==c["R_reference"]["lambda_csv_sha256"]),"c17_rel":rec.get("rel_diff_vs_R_observed"),"c17_class":rec.get("classification")})
(O/"phase36_5_c20_baseline_raw.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
for r in out: print(r["case"],r["desc"],"R=%.10g py=%.10g rel=%.4g %s sha_ok=%s c17=%s"%(r["R_lmax"],r["py_lmax"],r["rel"],r["class"],r["sha_ok"],r["c17_class"]))
