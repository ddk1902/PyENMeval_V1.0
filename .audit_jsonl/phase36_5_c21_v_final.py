# C21-V: confirmacion final del mecanismo. Produccion usa g_null sobre X SIN centrar;
# glmnet usa g post-m0 sobre X centrado por pesos. Se cuantifica el error de produccion.
import json, sys, re
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(r"C:/Users/gomez/PyENMeval_V1.0")))
from pyenmeval import _glmnet_l1_cd as M
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
FIX = ROOT/"tests/fixtures/phase36_4"
CASES = [("H", "B"), ("H", "C"), ("C15", "E")]
irls_re = re.compile(r"^C21IRLS (.*)$")
def kv(s):
    d = {}
    for tok in s.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try: d[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            except ValueError: pass
    return d
def load_ds(ds):
    if ds == "H":
        return (np.loadtxt(FIX/"H_mm.csv", delimiter=","),
                np.array([float(x) for x in (FIX/"H_p.csv").read_text().split()]),
                np.array([float(x) for x in (FIX/"H_w.csv").read_text().split()]))
    return (np.loadtxt(O/"_c15_X.csv", delimiter=","), np.loadtxt(O/"_c15_y.csv", delimiter=","),
            np.loadtxt(O/"_c15_w.csv", delimiter=","))
out = {}
for ds, tg in CASES:
    X, y, w = load_ds(ds); X = np.asarray(X, float); n, p = X.shape
    y = np.asarray(y, float); w = np.asarray(w, float); wn = w/w.sum()
    pf = np.loadtxt(O/f"_c17_{ds}_pf_{tg}.csv", delimiter=",")
    vp = M.normalize_penalty_factors(pf, p)
    irls = [kv(m.group(1)) for line in (O/f"phase36_5_c21_trace_{ds}{tg}_inst.txt").read_text().splitlines()
            if (m := irls_re.match(line))]
    m0 = [r for r in irls if int(r.get("m", -1)) == 0]
    m1 = [r for r in irls if int(r.get("m", -1)) == 1]
    lmax = m1[0]["alm0"]
    lamR = np.atleast_1d(np.loadtxt(O/f"phase36_5_c21_{ds}{tg}_inst_lambda.csv", delimiter=","))
    pen = (vp > 0)

    # (A) PRODUCCION: g_null sobre X crudo (como hace _glmnet_l1_cd / null_state)
    pbar = float(np.sum(wn*y)); g_null = X.T @ (wn*(y-pbar))
    py_prod = M.compute_lambda_max(g_null, vp, ju=np.ones(p, bool), alpha=1.0)

    # (B) glmnet REAL: g post-m0 sobre X centrado por pesos
    last = m0[-1]; b0 = last["b0"]
    bint = {int(k[4:]): v for k, v in last.items() if k.startswith("free") and not k.startswith("g")}
    Xw = X - (wn @ X)
    beta = np.zeros(p)
    for j, v in bint.items(): beta[j] = v
    fmax = float(np.log(1.0/1e-16-1.0)); fmin = -fmax
    eta = b0 + Xw @ beta
    q = np.where(eta < fmin, 0.0, np.where(eta > fmax, 1.0, 1.0/(1.0+np.exp(-np.clip(eta, fmin, fmax)))))
    g_post = Xw.T @ (wn*(y-q))
    lmax_recon = float((np.abs(g_post[pen])/vp[pen]).max())

    out[f"{ds}/{tg}"] = {
        "R_lambda1_reported": float(lamR[0]),
        "lambda_max_glmnet_traced": lmax,
        "lambda_max_reconstructed": lmax_recon,
        "recon_rel_vs_traced": abs(lmax_recon-lmax)/lmax,
        "production_lambda_max": py_prod,
        "production_rel_vs_R": abs(py_prod-float(lamR[0]))/abs(float(lamR[0])),
        "recon_rel_vs_R": abs(lmax_recon-float(lamR[0]))/abs(float(lamR[0])),
        "n_free_pf_zero": int((pf <= 0).sum()),
        "free_indices": [int(i) for i in np.where(pf <= 0)[0]],
        "m0_free_coeffs_final": bint,
        "m0_b0_final": b0,
        "m0_cd_passes": int(last["nlp"]),
        "m1_alm_grid1": m1[0]["alm"],
        "alf": m1[0]["alm"]/lmax,
        "excluded_from_max": "variables con vp<=0 (pf=0): salto ju==0||vp<=0 en initialize_point",
    }
(O/"phase36_5_c21_final_mech_raw.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
