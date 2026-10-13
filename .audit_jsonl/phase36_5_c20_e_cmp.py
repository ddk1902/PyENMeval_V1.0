# C20-E: compara observables R (big/exact/t12) vs Python y referencias C17
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M
O = ROOT/".audit_jsonl"; F = ROOT/"tests/fixtures/phase36_4"
def loadv(p): return np.atleast_1d(np.loadtxt(str(p), delimiter=","))
def loadm(p): return np.loadtxt(str(p), delimiter=",", ndmin=2)
def sig(z): return 1.0/(1.0+np.exp(-np.clip(z,-700,700)))
def cls(rel):
    return "MATCH" if rel<=1e-12 else ("NRD" if rel<=1e-6 else "DIVERGENT")
X=loadm(F/"H_mm.csv"); y=loadv(F/"H_p.csv"); w=loadv(F/"H_w.csv")
pf=loadv(O/"_c17_H_pf_B.csv"); lamR=loadv(O/"_c17_R_H_B_auto_lambda.csv")
b_big=loadm(O/"phase36_5_c20_HB_big_beta.csv")[0]; a_big=float(loadv(O/"phase36_5_c20_HB_big_a0.csv")[0])
b_huge=loadm(O/"_c17_R_H_B_huge_beta.csv")[0]; a_huge=float(loadv(O/"_c17_R_H_B_huge_a0.csv")[0])
lam_t12=loadv(O/"phase36_5_c20_HB_t12_lambda.csv")
b_ex=loadm(O/"phase36_5_c20_HB_exact_beta.csv"); a_ex=loadv(O/"phase36_5_c20_HB_exact_a0.csv")
b_auto=loadm(O/"_c17_R_H_B_auto_beta.csv"); a_auto=loadv(O/"_c17_R_H_B_auto_a0.csv")
wn=w/w.sum(); vp=pf*X.shape[1]/pf.sum(); m=vp>0
for name,(b,a) in {"big":(b_big,a_big),"hugeC17":(b_huge,a_huge)}.items():
    mu=sig(a+X@b); g=np.abs(X.T@(wn*(y-mu))); l=float(np.max(g[m]/vp[m]))
    print(name,"lmax=%.17g rel_vs_Rauto=%.3g maxpen_beta=%.3g"%(l,abs(l-lamR[0])/abs(lamR[0]),np.max(np.abs(np.delete(b,[0])))))
print("t12 lam1=%.17g rel_vs_auto=%.3g"%(lam_t12[0],abs(lam_t12[0]-lamR[0])/abs(lamR[0])))
print("exact_vs_auto beta=%.3g a0=%.3g"%(np.max(np.abs(b_ex-b_auto)),np.max(np.abs(a_ex-a_auto))))
out={"big":{"beta0":float(b_big[0]),"a0":a_big},"t12_lam1":float(lam_t12[0]),"exact_maxdiff_beta":float(np.max(np.abs(b_ex-b_auto))),"exact_maxdiff_a0":float(np.max(np.abs(a_ex-a_auto)))}
(O/"phase36_5_c20_obs_raw.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print("obs-ok")
