# C21-T: precision del gradiente usado en lambda_max (offset/weights/escala)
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
    y = np.asarray(y, float); w = np.asarray(w, float)
    pf = np.loadtxt(O/f"_c17_{ds}_pf_{tg}.csv", delimiter=",")
    irls = [kv(m.group(1)) for line in (O/f"phase36_5_c21_trace_{ds}{tg}_inst.txt").read_text().splitlines()
            if (m := irls_re.match(line))]
    m0 = [r for r in irls if int(r.get("m", -1)) == 0]
    m1 = [r for r in irls if int(r.get("m", -1)) == 1]
    lmax = m1[0]["alm0"]
    # chequeo del convenio de pesos: b0 inicial debe ser logit(w.y) si w normalizada
    q0_raw = float(np.sum(w*y)); q0_norm = float(np.sum((w/w.sum())*y))
    b0_first = m0[0]["b0"]
    def logit(z): return float(np.log(z/(1-z)))
    r = {"lmax": lmax,
         "sum_w_raw": float(w.sum()),
         "q0_raw": q0_raw, "q0_norm": q0_norm,
         "logit_q0_norm": logit(q0_norm), "logit_q0_raw": logit(q0_raw),
         "b0_m0_first": b0_first,
         "b0_matches_norm_weights": abs(logit(q0_norm)-b0_first) < 1e-9,
         "b0_matches_raw_weights": abs(logit(q0_raw)-b0_first) < 1e-9}
    # variante: penalizados NO en cero sino con su valor de m=0 (todos 0 por alm=big) -> igual
    # variante clave: g del ULTIMO estado de m=0 pero con vp SIN normalizar (pf*p/sum vs pf)
    last = m0[-1]; b0 = last["b0"]
    beta = np.zeros(p)
    for k, v in last.items():
        if k.startswith("free") and not k.startswith("g"): beta[int(k[4:])] = v
    fmax = float(np.log(1.0/1e-16-1.0)); fmin = -fmax
    wn = w/w.sum()
    eta = b0 + X @ beta
    q = np.where(eta < fmin, 0.0, np.where(eta > fmax, 1.0, 1.0/(1.0+np.exp(-np.clip(eta, fmin, fmax)))))
    rr = wn*(y-q); g = X.T @ rr
    pen = [j for j in range(p) if pf[j] > 0]
    r["n_penalized"] = len(pen)
    r["lmax_vp_norm"] = float(max(abs(g[j])/(pf[j]*p/np.sum(pf)) for j in pen))
    r["lmax_pf_plain"] = float(max(abs(g[j])/pf[j] for j in pen))
    # caso: g medido SOLO en variables fuera del strong set (skip_f del update_abs_grad)
    #   no replicable sin strong map; se documenta.
    r["top5_abs_g_over_vp"] = sorted(
        [(float(abs(g[j])/(pf[j]*p/np.sum(pf))), int(j)) for j in pen], reverse=True)[:5]
    r["gfree_trace_m1"] = {k: v for k, v in m1[0].items() if k.startswith("gfree")}
    r["gfree_recon_m0last"] = {f"j{int(k[4:])}": float(g[int(k[4:])])
                               for k in last if k.startswith("free") and not k.startswith("g")}
    r["bfree_m0_last"] = {k: v for k, v in last.items() if k.startswith("free") and not k.startswith("g")}
    r["X0_stats"] = {"min": float(X[:, 0].min()), "max": float(X[:, 0].max()),
                     "mean": float(X[:, 0].mean()), "std": float(X[:, 0].std())}
    r["n_eta_clamped_high"] = int((eta > fmax).sum()); r["n_eta_clamped_low"] = int((eta < fmin).sum())
    out[f"{ds}/{tg}"] = r
(O/"phase36_5_c21_grad_precision_raw.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
