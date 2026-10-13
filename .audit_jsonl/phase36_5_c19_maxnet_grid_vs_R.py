import numpy as np, json
from pathlib import Path
ROOT = Path("c:/Users/gomez/PyENMeval_V1.0")
O = ROOT / ".audit_jsonl"
F = ROOT / "tests/fixtures/phase36_4"

def loadv(p): return np.loadtxt(str(p))

# Load data per dataset
def load_ds(ds):
    if ds == "H":
        X = loadv(F/"H_mm.csv"); y = loadv(F/"H_p.csv"); w = loadv(F/"H_w.csv")
    elif ds == "C15":
        X = loadv(O/"_c15_X.csv"); y = loadv(O/"_c15_y.csv"); w = loadv(O/"_c15_w.csv")
    else:
        X = loadv(O/"_c17_SYN_X.csv"); y = loadv(O/"_c17_SYN_y.csv"); w = loadv(O/"_c17_SYN_w.csv")
    return X, y, w

n_lam = 100
flmin = 0.01  # R default for n<p
results = {}
for ds in ("H","C15","SYN"):
    X, y, w = load_ds(ds)
    n, p = X.shape
    wn = w/w.sum()
    tags = ("A","B","C","D","E","Dpos","Epos") if ds!="SYN" else ("A","B","C","D","E","E2","Dpos","Epos")
    for tag in tags:
        pf = loadv(O/"_c17_%s_pf_%s.csv" % (ds, tag))
        lam_R = loadv(O/"_c17_R_%s_%s_auto_lambda.csv" % (ds, tag))
        n_zero = int((pf == 0).sum())
        # production maxnet_grid first lambda
        reg = np.asarray(pf, dtype=float)
        mean_reg = float(reg.mean())
        # standardize=False path used by C17 comparison: weights p+(1-p)*100
        sw = (pf + (1-pf)*100.0).sum()
        maxnet_first = 1e4 * mean_reg * n / sw
        R_first = float(lam_R[0])
        rel = abs(maxnet_first - R_first) / abs(R_first)
        results[(ds, tag)] = dict(n_zero=n_zero, R_first=R_first, maxnet_first=maxnet_first, rel=rel)

print("ds  tag  n_zero_pf  R_first           py_maxnet_first       rel_diff   divergence?")
for k, r in sorted(results.items()):
    div = "YES" if r["rel"] > 1e-6 else "no"
    print("%s  %s   %d   %e   %e   %r   %s" % (k[0], k[1], r["n_zero"], r["R_first"], r["maxnet_first"], r["rel"], div))
