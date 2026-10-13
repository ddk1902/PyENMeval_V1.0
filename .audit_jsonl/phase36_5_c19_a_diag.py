# C19-A diag parte 1: imports + utilidades (solo lectura, no toca produccion)
import hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M
O = ROOT/".audit_jsonl"; F = ROOT/"tests/fixtures/phase36_4"
PROD = ["pyenmeval/_glmnet_l1_cd.py","pyenmeval/maxnet_model.py","pyenmeval/enmevaluate.py","pyenmeval/feature_generation.py","pyenmeval/metrics.py","pyenmeval/data_split.py","pyenmeval/run_kfold.py","pyenmeval/run_jackknife.py","pyenmeval/utils.py","pyenmeval/maxent_wrapper.py","pyenmeval/__init__.py"]
def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20), b""): h.update(c)
    return h.hexdigest().upper()
def loadv(p): return np.atleast_1d(np.loadtxt(str(p), delimiter=","))
def loadm(p): return np.loadtxt(str(p), delimiter=",", ndmin=2)
def sig(z): return 1.0/(1.0+np.exp(-np.clip(z,-700,700)))
def cls(rel):
    return "MATCH" if rel<=1e-12 else ("NUMERICAL_REPRESENTATION_DIFFERENCE" if rel<=1e-6 else "DIVERGENT")
def free_newton(X,y,wn,fi):
    if len(fi)==0:
        pb=float(wn@y); return np.zeros(0),float(np.log(pb/(1-pb))),np.full(y.size,pb),0
    A=np.column_stack([np.ones(y.size),X[:,fi]]); b=np.zeros(A.shape[1]); n=0
    for n in range(500):
        eta=A@b; mu=np.clip(sig(eta),1e-12,1-1e-12); Wd=wn*mu*(1-mu)
        z=eta+(y-mu)/np.maximum(mu*(1-mu),1e-300)
        WA=A.T@(A*Wd[:,None]); Wz=A.T@(Wd*z)
        try: bn=np.linalg.solve(WA,Wz)
        except np.linalg.LinAlgError: bn=np.linalg.lstsq(WA,Wz,rcond=None)[0]
        if np.max(np.abs(bn-b))<1e-15: b=bn; break
        b=bn
    return b[1:],float(b[0]),sig(A@b),n+1
