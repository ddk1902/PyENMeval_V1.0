# C21-U cierre: reproduce EXACTAMENTE el gfree trazado (estandarizacion interna de X)
import json, re
from pathlib import Path
import numpy as np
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
    vp = pf*p/np.sum(pf)
    irls = [kv(m.group(1)) for line in (O/f"phase36_5_c21_trace_{ds}{tg}_inst.txt").read_text().splitlines()
            if (m := irls_re.match(line))]
    m0 = [r for r in irls if int(r.get("m", -1)) == 0]
    m1 = [r for r in irls if int(r.get("m", -1)) == 1]
    last = m0[-1]; b0 = last["b0"]
    bint = {int(k[4:]): v for k, v in last.items() if k.startswith("free") and not k.startswith("g")}
    fmax = float(np.log(1.0/1e-16-1.0)); fmin = -fmax
    r = {"lambda_max_trace": m1[0]["alm0"],
         "gfree_trace": {k: v for k, v in m1[0].items() if k.startswith("gfree")},
         "beta_internal_trace": bint, "b0_trace": b0, "variants": {}}
    for vname, Xs in [
        ("X_raw", X),
        ("X_centered", X - X.mean(0)),
        ("X_zscored_unbiased", (X - X.mean(0))/X.std(0, ddof=1)),
        ("X_zscored_biased", (X - X.mean(0))/X.std(0, ddof=0)),
        ("X_wcentered", X - (wn @ X)),
        ("X_wcentered_wstd", (X - (wn @ X))/np.sqrt(wn @ ((X - (wn @ X))**2))),
    ]:
        beta = np.zeros(p)
        for j, v in bint.items(): beta[j] = v
        eta = b0 + Xs @ beta
        q = np.where(eta < fmin, 0.0, np.where(eta > fmax, 1.0, 1.0/(1.0+np.exp(-np.clip(eta, fmin, fmax)))))
        g = Xs.T @ (wn*(y-q))
        gfr = {f"j{j}": float(g[j]) for j in bint}
        pen = [j for j in range(p) if vp[j] > 0]
        # probar tambien con X_raw para el gradiente penalizado (g penalizado usa X interna)
        for gname, G in [("same", g), ("Xraw", X.T @ (wn*(y-q)))]:
            pass
        r["variants"][vname] = {"gfree_recon": gfr,
                                "lmax_sameX": float(max(abs(g[j])/vp[j] for j in pen)),
                                "lmax_Xraw": float(max(abs((X.T @ (wn*(y-q)))[j])/vp[j] for j in pen))}
    out[f"{ds}/{tg}"] = r
(O/"phase36_5_c21_grad_close_raw.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
