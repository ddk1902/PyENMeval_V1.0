# C22-A baseline + viabilidad de la correccion (NO modifica produccion)
# Objetivo: reproducir las 22 referencias R con el codigo ACTUAL y probar si
# GlmnetL1CD con lambda=big reproduce el paso m=0 de glmnet (traza C21).
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M
O = ROOT/".audit_jsonl"; F = ROOT/"tests/fixtures/phase36_4"

# valores del paso m=0 leidos de las trazas instrumentadas de C21
C21_M0 = {
 ("H","B"):  {"b0": -6.677190019162443,  "free": {0: 3.655533783058485}},
 ("H","C"):  {"b0": -6.668728151578988,  "free": {0: -12.395511981775918, 1: 15.747923362341671}},
 ("C15","E"):{"b0": -1.102654215116822,  "free": {0: 0.9835905770672854}},
}
BIG = 9.9e35

def load(p, ndmin=2): return np.loadtxt(p, delimiter=",", ndmin=ndmin)
def lv(p): return np.atleast_1d(np.loadtxt(p, delimiter=","))

def load_ds(ds):
    if ds == "H":
        return load(F/"H_mm.csv"), lv(F/"H_p.csv"), lv(F/"H_w.csv")
    if ds == "C15":
        return load(O/"_c15_X.csv"), lv(O/"_c15_y.csv"), lv(O/"_c15_w.csv")
    return load(O/"_c17_SYN_X.csv"), lv(O/"_c17_SYN_y.csv"), lv(O/"_c17_SYN_w.csv")

out = {"m0_reproduction": {}, "baseline_22": {}}
for ds, tg in C21_M0:
    X, y, w = load_ds(ds); n, p = X.shape
    wn = w/w.sum()
    pf = lv(O/f"_c17_{ds}_pf_{tg}.csv")
    vp = M.normalize_penalty_factors(pf, p)
    sol = M.GlmnetL1CD(alpha=1.0, thresh=1e-7, standardize=False, intercept=True,
                       max_passes=100000, pmin=1e-16)
    sol.fit(X, y, [BIG], sample_weight=w, penalty_factor=pf)
    ref = C21_M0[(ds, tg)]
    db0 = abs(sol.intercept_ - ref["b0"])
    dfree = {j: abs(float(sol.coef_[j]) - v) for j, v in ref["free"].items()}
    # gradiente post-m=0 sobre X centrada por pesos (= std.Xs con isd=False)
    Xc = sol.standardization_.Xs
    r = sol.residual_
    g = Xc.T @ r
    pen = vp > 0
    lmax_cand = float((np.abs(g[pen])/vp[pen]).max()/max(1.0, 1e-3))
    lamR = lv(O/f"_c17_R_{ds}_{tg}_auto_lambda.csv")
    out["m0_reproduction"][f"{ds}/{tg}"] = {
        "npasses_big": int(sol.passes_), "converged": bool(sol.converged_),
        "abs_delta_b0": db0, "abs_delta_free": dfree,
        "b0_ours": float(sol.intercept_), "b0_c21": ref["b0"],
        "lambda_max_candidate": lmax_cand,
        "R_lambda1": float(lamR[0]),
        "rel_vs_R": abs(lmax_cand-float(lamR[0]))/abs(float(lamR[0])),
    }

# ---- baseline de las 22 referencias con el codigo ACTUAL ----
cases = []
for ds in ("H", "C15", "SYN"):
    tags = ("A","B","C","D","E","Dpos","Epos") if ds != "SYN" else ("A","B","C","D","E","E2","Dpos","Epos")
    for tg in tags:
        cases.append((ds, tg))
for ds, tg in cases:
    X, y, w = load_ds(ds); n, p = X.shape
    flmin = 0.01 if n < p else 1e-4
    lamR_p = O/f"_c17_R_{ds}_{tg}_auto_lambda.csv"
    if not lamR_p.exists():
        out["baseline_22"][f"{ds}/{tg}"] = {"status": "MISSING_REF"}; continue
    lamR = lv(lamR_p)
    pf = lv(O/f"_c17_{ds}_pf_{tg}.csv")
    wn = w/w.sum()
    std = M.weighted_standardize(X, wn, intr=True, isd=False)
    null = M.compute_null_state(std.Xs, y, wn, has_intercept=True)
    vp = M.normalize_penalty_factors(pf, p)
    py = M.compute_lambda_max(null.grad, vp, std.ju, alpha=1.0)
    obs = float(lamR[0]); rel = abs(py-obs)/abs(obs)
    cls = ("MATCH" if rel <= 1e-12 else
           "NUMERICAL_REPRESENTATION_DIFFERENCE" if rel <= 1e-6 else "DIVERGENT")
    seq = M.make_lambda_sequence(py, 100, flmin)
    Kc = min(lamR.size, 100)
    seq_rel = np.abs(seq[:Kc]-lamR[:Kc])/np.abs(lamR[:Kc])
    bad = np.flatnonzero(seq_rel > 1e-12)
    out["baseline_22"][f"{ds}/{tg}"] = {
        "n": int(n), "p": int(p), "flmin": flmin, "K_R": int(lamR.size),
        "n_free_pf0": int((pf == 0).sum()),
        "py_lambda_max": py, "R_lambda1": obs, "rel": rel, "class": cls,
        "seq_max_rel": float(seq_rel.max()),
        "first_div_m": (int(bad[0]) if bad.size else None),
        "seq_all_match": bool(bad.size == 0),
    }
cnt = {}
for v in out["baseline_22"].values():
    if "class" in v: cnt[v["class"]] = cnt.get(v["class"], 0)+1
out["baseline_counts"] = cnt
out["n_refs"] = len(cases)
(O/"phase36_5_c22_a_baseline.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("counts=", cnt, "n_refs=", len(cases))
print(json.dumps(out["m0_reproduction"], indent=1))
