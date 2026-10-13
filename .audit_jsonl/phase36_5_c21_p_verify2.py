# C21-P validacion fina: alf real, fix.lam exacto, y origen del gradiente de lambda_max
import json, re
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
CASES = [("H", "B"), ("H", "C"), ("C15", "E")]
FIX = ROOT/"tests/fixtures/phase36_4"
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

res = {}
for ds, tg in CASES:
    X, y, w = load_ds(ds)
    X = np.asarray(X, dtype=float); n, p = X.shape
    y = np.asarray(y, dtype=float); w = np.asarray(w, dtype=float); w = w/w.sum()
    pf = np.loadtxt(O/f"_c17_{ds}_pf_{tg}.csv", delimiter=",")
    vp = pf*p/np.sum(pf)
    lam = np.atleast_1d(np.loadtxt(O/f"phase36_5_c21_{ds}{tg}_inst_lambda.csv", delimiter=","))
    irls = [kv(m.group(1)) for line in (O/f"phase36_5_c21_trace_{ds}{tg}_inst.txt").read_text().splitlines()
            if (m := irls_re.match(line))]
    m0 = [r for r in irls if int(r.get("m", -1)) == 0]
    m1 = [r for r in irls if int(r.get("m", -1)) == 1]
    lmax = m1[0]["alm0"]; grid1 = m1[0]["alm"]
    r = {"n": n, "p": p, "K_fit": int(lam.size)}

    # alf REAL medido desde la traza (independiente de flmin asumido)
    alf_meas = grid1/lmax
    r["alf_measured"] = alf_meas
    r["alf_flmin_1em2_n100"] = float((1e-2)**(1.0/99))
    r["alf_flmin_1em4_n100"] = float((1e-4)**(1.0/99))
    r["flmin_inferred"] = float(alf_meas**99)
    r["nlambda_used_for_alf"] = 100

    # fix.lam exacto: lambda[0] = exp(2 log(almo(1)) - log(almo(2))) = lmax
    grid2 = grid1*alf_meas
    fix = float(np.exp(2*np.log(grid1) - np.log(grid2)))
    r["fixlam_from_trace_grids"] = fix
    r["fixlam_rel_vs_lmax"] = abs(fix-lmax)/lmax
    r["R_lambda1"] = float(lam[0])
    r["lmax_rel_vs_R_lambda1"] = abs(lmax-float(lam[0]))/abs(float(lam[0]))
    r["fixlam_rel_vs_R_lambda1"] = abs(fix-float(lam[0]))/abs(float(lam[0]))

    # reconstruccion del gradiente post-m0 con clamp exacto (fmax=log(1/pmin-1), pmin=1e-16)
    fmax = float(np.log(1.0/1e-16 - 1.0)); fmin = -fmax
    last = m0[-1]
    b0 = last["b0"]
    beta = np.zeros(p)
    for k, v in last.items():
        if k.startswith("free") and not k.startswith("g"):
            beta[int(k[4:])] = v
    eta = b0 + X @ beta
    q = np.where(eta < fmin, 0.0, np.where(eta > fmax, 1.0, 1.0/(1.0+np.exp(-np.clip(eta, fmin, fmax)))))
    rr = w*(y-q)
    g = X.T @ rr
    r["grad_recon_gfree_vs_trace"] = {}
    for k, v in m1[0].items():
        if k.startswith("gfree"):
            j = int(k[5:])
            r["grad_recon_gfree_vs_trace"][f"j{j}"] = {
                "trace": v, "recon": float(g[j]),
                "rel": (abs(float(g[j])-v)/abs(v)) if v != 0 else None}
    pen = [j for j in range(p) if vp[j] > 0]
    if pen:
        gj = int(max(pen, key=lambda j: abs(g[j])/vp[j]))
        r["argmax_penalized_j"] = gj
        r["lmax_recon_post_m0"] = float(abs(g[gj])/vp[gj])
        r["lmax_recon_rel"] = abs(r["lmax_recon_post_m0"]-lmax)/lmax
    # gradiente nulo
    pbar = float(np.sum(w*y)); gn = X.T @ (w*(y-pbar))
    if pen:
        r["lmax_from_null_grad"] = float(max(abs(gn[j])/vp[j] for j in pen))
        r["null_rel_vs_lmax"] = abs(r["lmax_from_null_grad"]-lmax)/lmax
    # maximo si se INCLUYERAN los libres (vp=0 -> division por cero)
    r["free_would_be_excluded_because_vp_zero"] = True
    r["m0_nlp_list"] = [int(x["nlp"]) for x in m0]
    r["m0_cd_passes_total"] = int(m0[-1]["nlp"])
    r["m0_b0_first"] = m0[0]["b0"]; r["m0_b0_last"] = b0
    r["m0_free_last"] = {k: v for k, v in last.items() if k.startswith("free") and not k.startswith("g")}
    r["m1_rows_nlp"] = [int(x["nlp"]) for x in m1]
    res[f"{ds}/{tg}"] = r
(O/"phase36_5_c21_lmax_verify2_raw.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
