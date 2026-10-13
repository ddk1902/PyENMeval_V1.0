# C22-C regresion de las 22 referencias R de C17: antes (null) vs despues (post-m0)
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M
O = ROOT/".audit_jsonl"; F = ROOT/"tests/fixtures/phase36_4"

def load(p, ndmin=2): return np.loadtxt(p, delimiter=",", ndmin=ndmin)
def lv(p): return np.atleast_1d(np.loadtxt(p, delimiter=","))
def load_ds(ds):
    if ds == "H":  return load(F/"H_mm.csv"), lv(F/"H_p.csv"), lv(F/"H_w.csv")
    if ds == "C15": return load(O/"_c15_X.csv"), lv(O/"_c15_y.csv"), lv(O/"_c15_w.csv")
    return load(O/"_c17_SYN_X.csv"), lv(O/"_c17_SYN_y.csv"), lv(O/"_c17_SYN_w.csv")

def classify(rel):
    return ("MATCH" if rel <= 1e-12 else
            "NUMERICAL_REPRESENTATION_DIFFERENCE" if rel <= 1e-6 else "DIVERGENT")

cases = [(ds, tg) for ds in ("H","C15","SYN")
         for tg in (("A","B","C","D","E","Dpos","Epos") if ds != "SYN"
                    else ("A","B","C","D","E","E2","Dpos","Epos"))]
res = {}
for ds, tg in cases:
    lamR_p = O/f"_c17_R_{ds}_{tg}_auto_lambda.csv"
    if not lamR_p.exists():
        res[f"{ds}/{tg}"] = {"class": "BLOCKED", "why": "referencia R ausente"}; continue
    X, y, w = load_ds(ds); n, p = X.shape
    flmin = 0.01 if n < p else 1e-4
    lamR = lv(lamR_p); K_R = int(lamR.size); obs = float(lamR[0])
    pf = lv(O/f"_c17_{ds}_pf_{tg}.csv")
    wn = w/w.sum()

    # ---- ANTES: compute_lambda_max con gradiente nulo (codigo previo) ----
    std = M.weighted_standardize(X, wn, intr=True, isd=False)
    null = M.compute_null_state(std.Xs, y, wn, has_intercept=True)
    vp = M.normalize_penalty_factors(pf, p)
    before = M.compute_lambda_max(null.grad, vp, std.ju, alpha=1.0)
    seq_before = M.make_lambda_sequence(before, 100, flmin)

    # ---- DESPUES: compute_lambda_max_post_m0 (codigo C22) ----
    after, diag = M.compute_lambda_max_post_m0(
        X, y, sample_weight=w, penalty_factor=pf, alpha=1.0, thresh=1e-7,
        standardize=False, intercept=True, max_passes=100000, pmin=1e-16)
    seq_after = M.make_lambda_sequence(after, 100, flmin)

    rel_b = abs(before-obs)/abs(obs); rel_a = abs(after-obs)/abs(obs)
    Kc = min(K_R, 100)
    def seqinfo(seq):
        sr = np.abs(seq[:Kc]-lamR[:Kc])/np.abs(lamR[:Kc])
        bad = np.flatnonzero(sr > 1e-12)
        if bad.size == 0:
            return {"seq_max_rel": float(sr.max()), "first_div_m": None,
                    "origin": ("early_stop_R_truncated_grid" if K_R < 100 else None)}
        fm = int(bad[0])
        return {"seq_max_rel": float(sr.max()), "first_div_m": fm,
                "origin": ("lambda_max" if fm == 0 else "grid_construction")}
    sb, sa = seqinfo(seq_before), seqinfo(seq_after)
    res[f"{ds}/{tg}"] = {
        "n": int(n), "p": int(p), "flmin": flmin, "K_R": K_R,
        "n_free_pf0": int((pf == 0).sum()),
        "R_lambda1": obs,
        "before": {"lambda_max": before, "rel": rel_b, "class": classify(rel_b), **sb},
        "after":  {"lambda_max": after,  "rel": rel_a, "class": classify(rel_a), **sa},
        "improved": rel_a < rel_b,
        "m0_passes": diag["n_passes_m0"], "m0_converged": diag["converged_m0"],
        "final_class": classify(rel_a),
    }

cnt = {"before": {}, "after": {}}
for v in res.values():
    if "before" in v:
        cnt["before"][v["before"]["class"]] = cnt["before"].get(v["before"]["class"], 0)+1
        cnt["after"][v["after"]["class"]] = cnt["after"].get(v["after"]["class"], 0)+1
out = {"n_refs": len(cases), "counts": cnt, "per_case": res,
       "divergent_before": sorted(k for k,v in res.items() if "before" in v and v["before"]["class"]=="DIVERGENT"),
       "divergent_after": sorted(k for k,v in res.items() if "before" in v and v["after"]["class"]=="DIVERGENT"),
       "regressions": sorted(k for k,v in res.items()
                             if "before" in v and v["after"]["rel"] > v["before"]["rel"] + 1e-15)}
(O/"phase36_5_c22_c_regression22.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("counts=", json.dumps(cnt))
print("divergent_before=", out["divergent_before"])
print("divergent_after=", out["divergent_after"])
print("regressions=", out["regressions"])
