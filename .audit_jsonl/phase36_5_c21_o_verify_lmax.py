# C21-O verificacion: fix.lam, origen del gradiente de lambda_max, traza m=0
import json, re
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
CASES = [("H", "B"), ("H", "C"), ("C15", "E")]
FIX = ROOT/"tests/fixtures/phase36_4"

def load_ds(ds):
    if ds == "H":
        return (np.loadtxt(FIX/"H_mm.csv", delimiter=","),
                np.array([float(x) for x in (FIX/"H_p.csv").read_text().split()]),
                np.array([float(x) for x in (FIX/"H_w.csv").read_text().split()]))
    return (np.loadtxt(O/"_c15_X.csv", delimiter=","),
            np.loadtxt(O/"_c15_y.csv", delimiter=","),
            np.loadtxt(O/"_c15_w.csv", delimiter=","))

irls_re = re.compile(r"^C21IRLS (.*)$"); pass_re = re.compile(r"^C21PASS (.*)$")
def kv(s):
    d = {}
    for tok in s.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try: d[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            except ValueError: pass
    return d

res = {}
for ds, tg in CASES:
    X, y, w = load_ds(ds)
    X = np.asarray(X); n, p = X.shape
    y = np.asarray(y); w = np.asarray(w, dtype=float); w = w/w.sum()
    pf = np.loadtxt(O/f"_c17_{ds}_pf_{tg}.csv", delimiter=",")
    vp = pf*p/np.sum(pf)
    lam = np.atleast_1d(np.loadtxt(O/f"phase36_5_c21_{ds}{tg}_inst_lambda.csv", delimiter=","))
    alf = (1e-4)**(1.0/(len(lam)-1))

    irls, passes = [], []
    for line in (O/f"phase36_5_c21_trace_{ds}{tg}_inst.txt").read_text().splitlines():
        m1 = irls_re.match(line)
        if m1: irls.append(kv(m1.group(1))); continue
        m2 = pass_re.match(line)
        if m2: passes.append(kv(m2.group(1)))

    m0 = [r for r in irls if int(r.get("m", -1)) == 0]
    m1 = [r for r in irls if int(r.get("m", -1)) == 1]
    lmax_trace = m1[0]["alm0"]; grid1_trace = m1[0]["alm"]

    # fix.lam sobre la rejilla cruda (grid1, grid2) del trazado C++
    grid2 = grid1_trace*alf
    fixlam = float(np.exp(2*np.log(grid1_trace) - np.log(grid2)))
    r = {
        "n": n, "p": p,
        "pf_zero_idx": [int(i) for i in np.where(pf <= 0)[0]],
        "vp_zero_idx": [int(i) for i in np.where(vp <= 0)[0]],
        "lambda_max_trace": lmax_trace,
        "grid1_trace": grid1_trace,
        "alf": alf,
        "grid0_R_reported": float(lam[0]),
        "fixlam_recon_from_trace": fixlam,
        "fixlam_rel_diff": abs(fixlam-float(lam[0]))/abs(float(lam[0])),
        "lmax_vs_grid0_rel": abs(lmax_trace-float(lam[0]))/abs(float(lam[0])),
        "alm_over_alf_eq_grid1": bool(abs(grid1_trace - lmax_trace*alf) <= 1e-18*abs(lmax_trace)),
    }

    # gradiente nulo (solo intercepto): pbar = sum(w y); r = w*(y-pbar); g = X' r
    pbar = float(np.sum(w*y)); rn = w*(y-pbar)
    g_null = X.T @ rn
    cand_null = [abs(g_null[j])/vp[j] for j in range(p) if vp[j] > 0]
    r["lambda_max_from_NULL_grad"] = max(cand_null) if cand_null else None
    # gradiente post-m0 (coeficientes libres ajustados en m=0, penalizados en 0)
    b0_last = m0[-1].get("b0")
    bfree_last = {k: v for k, v in m0[-1].items() if k.startswith("free") and not k.startswith("g")}
    beta_post = np.zeros(p)
    for k, v in bfree_last.items():
        beta_post[int(k.replace("free", ""))] = v
    eta = b0_last + X @ beta_post
    q = 1.0/(1.0+np.exp(-np.clip(eta, -35, 35)))
    r_post = w*(y-q)
    g_post = X.T @ r_post
    cand_post = [abs(g_post[j])/vp[j] for j in range(p) if vp[j] > 0]
    r["lambda_max_from_POST_m0_grad"] = max(cand_post) if cand_post else None
    if r["lambda_max_from_POST_m0_grad"]:
        r["post_m0_rel_vs_trace"] = abs(r["lambda_max_from_POST_m0_grad"]-lmax_trace)/lmax_trace
    if r["lambda_max_from_NULL_grad"]:
        r["null_rel_vs_trace"] = abs(r["lambda_max_from_NULL_grad"]-lmax_trace)/lmax_trace
    r["b0_m0_first"] = m0[0]["b0"]; r["b0_m0_last"] = m0[-1]["b0"]
    r["bfree_m0_last"] = bfree_last
    r["gfree_m1_first"] = {k: v for k, v in m1[0].items() if k.startswith("g")}
    r["m0_nlp"] = [int(x["nlp"]) for x in m0]
    r["m1_nlp"] = [int(x["nlp"]) for x in m1]

    # traza de pasadas CD pertenecientes a m=0 (nlp <= m0_nlp_last)
    nlp_m0_end = int(m0[-1]["nlp"])
    p_m0 = [x for x in passes if int(x["nlp"]) <= nlp_m0_end]
    r["m0_cd_passes"] = len(p_m0)
    r["m0_cd_last"] = p_m0[-1] if p_m0 else None
    res[f"{ds}/{tg}"] = r

(O/"phase36_5_c21_lmax_verify_raw.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
