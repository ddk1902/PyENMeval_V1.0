# .audit_jsonl/_c17_make_fixtures.py
# C17 step 1: declare the fixtures used by the lambda.max / auto-grid audit.
#
#   H    : the EXISTING validated fixture tests/fixtures/phase36_4/ (46 x 196).
#          Original files are READ ONLY, never rewritten.
#   C15  : the EXISTING validated synthetic fixture from _c15_make_fixture.py
#          (seed 20260515, n=60, p=8). Reused verbatim, generator never re-run.
#   SYN  : a NEW small deterministic synthetic fixture (n=40, p=4, seed
#          20260518) whose penalty-free columns (0 and 1) are constructed
#          WEIGHT-ORTHOGONAL to d = w*(y - pbar).  Because d is exactly the
#          null-model residual, the joint unpenalised fit of those columns is
#          exactly beta = 0 (the weighted logistic log-likelihood is concave and
#          (logit(pbar), 0, 0) has zero gradient), so the residual seen by
#          lambda.max is EXACTLY the null-model residual.  This isolates the
#          penalty.factor normalisation from the "free variables are fitted
#          first" effect that contaminates H and C15.
#
# Cases (identical rule on every dataset):
#   A: all penalty.factor = 1
#   B: penalty.factor[0] = 0, rest 1
#   C: penalty.factor[0:2] = 0, rest 1
#   D: all positive, non-uniform: pf[j] = 1 + 0.25*(j mod 4)
#   E: penalty.factor[0] = 0, rest = the case-D non-uniform values
#   (SYN only) E2: pf = c(0, 2, 1, 1) -- the two normalisation conventions
#      differ by the exact factor 4/3 on every penalized column.
#
# Writes only new _c17_* artifacts.
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
O = ROOT / ".audit_jsonl"
F = ROOT / "tests" / "fixtures" / "phase36_4"
MANIFEST = O / "_c17_fixtures.json"
SEED_SYN = 20260518


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def refuse(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE existing artifact: {path}")


def write_csv(a, name: str) -> None:
    p = O / name
    refuse(p)
    np.savetxt(p, np.asarray(a, dtype=float), delimiter=",", fmt="%.17g")


def pf_cases(p: int):
    nonunif = 1.0 + 0.25 * (np.arange(p) % 4)
    return {
        "A": np.ones(p),
        "B": np.concatenate([[0.0], np.ones(p - 1)]),
        "C": np.concatenate([[0.0, 0.0], np.ones(p - 2)]),
        "D": nonunif.copy(),
        "E": np.concatenate([[0.0], nonunif[1:]]),
    }


def case_entry(nm, v):
    return {
        "pf_csv": nm, "pf_sha256": sha256(O / nm),
        "n_zero": int((v == 0).sum()),
        "zero_indices": [int(i) for i in np.flatnonzero(v == 0)],
        "sum_pf": repr(float(v.sum())),
        "mean_pf_all_entries": repr(float(v.mean())),
        "mean_pf_positive_only": repr(float(v[v > 0].mean())),
        "min_pf_positive": repr(float(v[v > 0].min())),
        "max_pf": repr(float(v.max())),
    }

def build_syn():
    """Small deterministic fixture with weighted-orthogonal free columns."""
    rng = np.random.default_rng(SEED_SYN)
    n, p = 40, 4
    Xb = rng.standard_normal((n, p - 1))
    beta_true = np.array([1.1, -0.8, 0.6])
    prob = 1.0 / (1.0 + np.exp(-(Xb @ beta_true - 0.4)))
    y = (rng.random(n) < prob).astype(float)
    w = 0.5 + rng.random(n)
    pbar = float(w @ y / w.sum())
    d = w * (y - pbar)
    z = rng.standard_normal(n)
    # Columns 0 AND 1 are orthogonalised because both receive penalty.factor = 0
    # in cases B and C; the joint unpenalised fit of two columns that are each
    # orthogonal to d is still exactly beta = 0.
    z = z - (float(z @ d) / float(d @ d)) * d
    Xb[:, 0] = Xb[:, 0] - (float(Xb[:, 0] @ d) / float(d @ d)) * d
    X = np.column_stack([z, Xb])
    C = np.corrcoef(X, rowvar=False)
    dd = np.diag(C).copy()
    offmax = float(np.max(np.abs(C - np.diag(dd))))
    return {
        "X": X, "y": y, "w": w,
        "orthogonality": {
            "d_norm_sq": repr(float(d @ d)),
            "orthogonalised_columns": [0, 1],
            "z_dot_d_after_projection": repr(float(z @ d)),
            "z_dot_d_relative": repr(
                abs(float(z @ d)) / float(np.sqrt(d @ d) * np.sqrt(z @ z))),
            "col1_dot_d_relative": repr(
                abs(float(Xb[:, 0] @ d))
                / float(np.sqrt(d @ d) * np.sqrt(Xb[:, 0] @ Xb[:, 0]))),
            "null_gradient_of_free_columns": [
                repr(float(X[:, 0] @ d)), repr(float(X[:, 1] @ d))],
            "max_abs_offdiag_corr": repr(offmax),
            "perfect_collinearity": bool(offmax >= 1.0 - 1e-12),
        },
    }


if MANIFEST.exists():
    raise SystemExit(f"REFUSING TO OVERWRITE existing artifact: {MANIFEST}")

man = {
    "phase": "36.5-C17",
    "step": "1-fixtures",
    "case_rule": {
        "A": "all penalty.factor = 1",
        "B": "penalty.factor[0] = 0, rest 1",
        "C": "penalty.factor[0:2] = 0, rest 1",
        "D": "all positive non-uniform: pf[j] = 1 + 0.25*(j mod 4)",
        "E": "penalty.factor[0] = 0, rest = case-D values",
        "E2_SYN_only": "pf = c(0, 2, 1, 1): the two normalisation conventions "
                       "differ by the exact factor 4/3 on every penalized column",
    },
    "shared_parameters": {
        "family": "binomial", "alpha": 1.0, "standardize": False,
        "thresh": 1e-7, "pmin": 1e-16, "maxit": 100000, "intercept": True,
        "lambda": "R glmnet automatic sequence (no user lambda supplied)",
        "y_representation": "as.factor(c(0,1)) in R / float {0,1} in Python",
    },
    "datasets": {},
}

for ds in ("H", "C15"):
    if ds == "H":
        X = np.loadtxt(F / "H_mm.csv", delimiter=",")
        y = np.loadtxt(F / "H_p.csv")
        w = np.loadtxt(F / "H_w.csv")
        inputs = {rel: sha256(F / rel) for rel in
                  ("H_mm.csv", "H_p.csv", "H_w.csv", "H_lambda.csv", "H_reg.csv")}
        origin = "existing validated fixture, read only"
    else:
        X = np.loadtxt(O / "_c15_X.csv", delimiter=",")
        y = np.loadtxt(O / "_c15_y.csv")
        w = np.loadtxt(O / "_c15_w.csv")
        inputs = {rel: sha256(O / rel) for rel in
                  ("_c15_X.csv", "_c15_y.csv", "_c15_w.csv", "_c15_lambda.csv")}
        inputs["_c15_make_fixture.py"] = sha256(O / "_c15_make_fixture.py")
        origin = ("existing validated synthetic fixture, reused verbatim "
                  "(seed 20260515)")
    n, p = X.shape
    entry = {
        "dataset": ds, "origin": origin, "n": int(n), "p": int(p),
        "y_counts": [int((y == 0).sum()), int((y == 1).sum())],
        "sum_w": repr(float(w.sum())),
        "weighted_mean_y": repr(float(w @ y / w.sum())),
        "original_inputs_sha256": inputs, "cases": {},
    }
    for t, v in pf_cases(p).items():
        nm = f"_c17_{ds}_pf_{t}.csv"
        write_csv(v, nm)
        entry["cases"][t] = case_entry(nm, v)
    man["datasets"][ds] = entry


syn = build_syn()
X, y, w = syn["X"], syn["y"], syn["w"]
n, p = X.shape
write_csv(X, "_c17_SYN_X.csv")
write_csv(y, "_c17_SYN_y.csv")
write_csv(w, "_c17_SYN_w.csv")
cases = pf_cases(p)
cases["E2"] = np.array([0.0, 2.0, 1.0, 1.0])
entry = {
    "dataset": "SYN",
    "origin": "NEW deterministic synthetic discriminator (seed 20260518)",
    "construction": (
        "Xb = default_rng(20260518).standard_normal((40,3)); "
        "beta_true = (1.1,-0.8,0.6); prob = sigmoid(Xb@beta_true - 0.4); "
        "y = rng.random(40) < prob; w = 0.5 + rng.random(40); "
        "d = w*(y - pbar); z = default_rng(20260518).standard_normal(40); "
        "z <- z - (z.d/d.d)*d and Xb[:,0] <- Xb[:,0] - (Xb[:,0].d/d.d)*d; "
        "X = column_stack([z, Xb])"),
    "n": int(n), "p": int(p),
    "y_counts": [int((y == 0).sum()), int((y == 1).sum())],
    "sum_w": repr(float(w.sum())),
    "weighted_mean_y": repr(float(w @ y / w.sum())),
    "inputs_sha256": {nm: sha256(O / f"_c17_SYN_{k}.csv")
                      for nm, k in (("X", "X"), ("y", "y"), ("w", "w"))},
    "orthogonality": syn["orthogonality"],
    "cases": {},
}
for t, v in cases.items():
    nm = f"_c17_SYN_pf_{t}.csv"
    write_csv(v, nm)
    entry["cases"][t] = case_entry(nm, v)
man["datasets"]["SYN"] = entry

MANIFEST.write_text(json.dumps(man, indent=2), encoding="utf-8")

for ds in ("H", "C15", "SYN"):
    e = man["datasets"][ds]
    print(f"[{ds}] n={e['n']} p={e['p']} sum_w={e['sum_w']} "
          f"y_counts={e['y_counts']}")
    if ds == "SYN":
        o = e["orthogonality"]
        print(f"   z.d = {o['z_dot_d_after_projection']} "
              f"(rel {o['z_dot_d_relative']}), col1.d rel = "
              f"{o['col1_dot_d_relative']}, null grads of free cols = "
              f"{o['null_gradient_of_free_columns']}, max|offdiag corr| = "
              f"{o['max_abs_offdiag_corr']} "
              f"perfect_collinear={o['perfect_collinearity']}")
    for t in ("A", "B", "C", "D", "E") + (("E2",) if ds == "SYN" else ()):
        c = e["cases"][t]
        print(f"   {t}: sum={c['sum_pf']} mean_all={c['mean_pf_all_entries']} "
              f"mean_pos={c['mean_pf_positive_only']} zeros={c['zero_indices']}")
print("wrote", MANIFEST)

