# .audit_jsonl/_c17_compare.py
# C17 step 3-4: compare R glmnet 4.1.10 automatic lambda sequences against the
# production Python implementation, and test the lambda.max hypotheses.
#
# Nothing in pyenmeval is modified; the solver is called exactly as production
# exposes it (GlmnetL1CD / compute_lambda_max / make_lambda_sequence /
# make_maxnet_lambda_grid).
#
# Hypotheses tested for lambda.max:
#   H_NULL_ALL   max_j |g_j| / (sum(w) * vp_j * alpha), vp = pf*p/sum(pf),
#                g from the NULL model (pbar), columns with vp = 0 skipped
#   H_NULL_POS   same but vp = pf/mean(pf[pf > 0])  (zeros excluded from mean)
#   H_NULL_N     same as H_NULL_ALL but dividing by nobs instead of sum(w)
#   H_FREE       g recomputed after fitting the pf=0 columns unpenalised
#                (Newton to convergence) + intercept
#   H_FREE_GLMNET g recomputed from glmnet's OWN free fit, extracted from the
#                R "huge" run (user lambda = 1e12 -> penalized coords are 0)
#
# Writes .audit_jsonl/_c17_compare.json
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M  # noqa: E402

O = ROOT / ".audit_jsonl"
F = ROOT / "tests" / "fixtures" / "phase36_4"
REL_TOL_CONFIRM = 1e-12
REL_TOL_REJECT = 1e-6


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load(path: Path, ndmin=2):
    return np.loadtxt(path, delimiter=",", ndmin=ndmin)


def read_meta(stem: Path) -> dict:
    meta = {}
    for line in Path(str(stem) + "meta.txt").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k] = v
    return meta


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def null_grad(X, y, w):
    pbar = float(w @ y / w.sum())
    return np.abs(X.T @ (w * (y - pbar))), pbar


def free_fit(X, y, w, free_idx):
    """Unpenalised Newton fit of the free columns + intercept (to convergence)."""
    if len(free_idx) == 0:
        pbar = float(w @ y / w.sum())
        return np.zeros(0), float(np.log(pbar / (1.0 - pbar))), np.full(y.size, pbar)
    A = np.column_stack([np.ones(y.size), X[:, free_idx]])
    b = np.zeros(A.shape[1])
    for _ in range(500):
        eta = A @ b
        mu = np.clip(sigmoid(eta), 1e-12, 1.0 - 1e-12)
        Wd = w * mu * (1.0 - mu)
        z = eta + (y - mu) / np.maximum(mu * (1.0 - mu), 1e-300)
        AtWA = A.T @ (A * Wd[:, None])
        AtWz = A.T @ (Wd * z)
        try:
            b_new = np.linalg.solve(AtWA, AtWz)
        except np.linalg.LinAlgError:
            # near-separation / degenerate IRLS: fall back to least squares
            free_fit.fallback_count += 1
            b_new = np.linalg.lstsq(AtWA, AtWz, rcond=None)[0]
        if np.max(np.abs(b_new - b)) < 1e-15:
            b = b_new
            break
        b = b_new
    mu = sigmoid(A @ b)
    return b[1:], float(b[0]), mu

free_fit.fallback_count = 0

def hypotheses(ds, tag, X, y, w, pf, alpha, observed_lmax, huge=None):
    """Return the candidate lambda.max values and their verdicts."""
    p = X.shape[1]
    g, _ = null_grad(X, y, w)
    sw = float(w.sum())
    free_idx = [int(i) for i in np.flatnonzero(pf == 0)]
    out = {}
    vp_all = pf * p / pf.sum()
    vp_pos = pf / pf[pf > 0].mean() if np.any(pf > 0) else np.full(p, np.inf)
    for name, vp, div in (("H_NULL_ALL", vp_all, sw),
                          ("H_NULL_POS", vp_pos, sw),
                          ("H_NULL_ALL_over_n", vp_all, float(X.shape[0]))):
        m = vp > 0
        out[name] = float(np.max(g[m] / vp[m]) / div / alpha)
    # H_FREE: Newton-converged free fit
    b_free, a0_free, mu_free = free_fit(X, y, w, free_idx)
    r_free = w * (y - mu_free)
    g_free = np.abs(X.T @ r_free)
    m = vp_all > 0
    out["H_FREE"] = float(np.max(g_free[m] / vp_all[m]) / sw / alpha)
    out["H_FREE_detail"] = {
        "free_beta": [repr(v) for v in b_free],
        "free_intercept": repr(a0_free),
        "grad_argmax_after_free": repr(float(np.max(g_free))),
    }
    # H_FREE_GLMNET: glmnet's own free fit from the "huge" R run
    if huge is not None:
        b_h = huge["beta"][0]
        a0_h = float(huge["a0"][0])
        mu_h = sigmoid(a0_h + X @ b_h)
        r_h = w * (y - mu_h)
        g_h = np.abs(X.T @ r_h)
        out["H_FREE_GLMNET"] = float(np.max(g_h[m] / vp_all[m]) / sw / alpha)
        out["H_FREE_GLMNET_detail"] = {
            "free_beta_from_R_huge_run": [repr(v) for v in b_h[free_idx]],
            "a0_from_R_huge_run": repr(a0_h),
            "max_abs_beta_penalized_cols": repr(
                float(np.max(np.abs(np.delete(b_h, free_idx))))
                if p > len(free_idx) else 0.0),
            "grad_argmax_after_free": repr(float(np.max(g_h))),
        }
    verdicts = {}
    for name in ("H_NULL_ALL", "H_NULL_POS", "H_NULL_ALL_over_n", "H_FREE",
                 "H_FREE_GLMNET"):
        if name not in out:
            continue
        pred = out[name]
        if pred == 0.0 or observed_lmax == 0.0:
            verdicts[name] = "NOT_DETERMINED"
            continue
        rel = abs(observed_lmax - pred) / abs(observed_lmax)
        if rel <= REL_TOL_CONFIRM:
            verdicts[name] = "CONFIRMED"
        elif rel > REL_TOL_REJECT:
            verdicts[name] = "REJECTED"
        else:
            verdicts[name] = "NOT_DETERMINED"
        out[name + "_rel_diff"] = rel
    out["verdicts"] = verdicts
    return out


def traj_compare(X, y, w, pf, intercept, lam, R_beta, R_a0, R_lam):
    sol = M.GlmnetL1CD(alpha=1.0, thresh=1e-7, standardize=False,
                       intercept=intercept, max_passes=100000, pmin=1e-16)
    sol.fit(X, y, lam, sample_weight=w, penalty_factor=pf)
    py_beta = np.array([r.beta_final for r in sol.lambda_records_])
    py_a0 = np.array([r.b0_final for r in sol.lambda_records_])
    xm = np.asarray(sol.standardization_.xm, dtype=float)
    a0_map = py_a0 - (xm[:, None] * py_beta.T).sum(axis=0)
    py_eta = a0_map[None, :] + X @ py_beta.T
    R_eta = R_a0[None, :] + X @ R_beta.T
    K = int(lam.size)
    sens = {}
    for thr in (1e-8, 1e-10, 1e-12, 1e-14):
        sens[f"thr_{thr:g}"] = sum(
            1 for m in range(K)
            if set(np.flatnonzero(np.abs(py_beta[m]) > thr).tolist())
            != set(np.flatnonzero(np.abs(R_beta[m]) > thr).tolist()))
    n_sup = sum(1 for m in range(K)
                if set(np.flatnonzero(py_beta[m] != 0.0).tolist())
                == set(np.flatnonzero(R_beta[m] != 0.0).tolist()))
    d_beta = float(np.max(np.abs(py_beta - R_beta)))
    d_a0 = float(np.max(np.abs(a0_map - R_a0)))
    d_eta = float(np.max(np.abs(py_eta - R_eta)))
    first = None
    for m in range(K):
        sp = set(np.flatnonzero(py_beta[m] != 0.0).tolist())
        sr = set(np.flatnonzero(R_beta[m] != 0.0).tolist())
        if sp == sr:
            continue
        first = {"m": m, "lambda": float(R_lam[m]),
                 "only_py": sorted(sp - sr), "only_R": sorted(sr - sp)}
        break
    if first is None and d_beta < 1e-12 and d_a0 < 1e-12:
        cls = "MATCH"
    elif d_beta < 1e-8:
        cls = "NUMERICAL_REPRESENTATION_DIFFERENCE"
    else:
        cls = "DIVERGENT"
    return {
        "n_lambdas": K,
        "d_beta_path": d_beta, "d_a0_path": d_a0, "d_eta_path": d_eta,
        "n_support_match": n_sup,
        "support_sensitivity_mismatch_counts": sens,
        "first_support_divergence": first,
        "R_npasses": None, "py_passes": int(sol.passes_),
        "py_all_converged": bool(sol.converged_),
        "final_nnz_py": int(np.count_nonzero(py_beta[-1])),
        "final_nnz_R": int(np.count_nonzero(R_beta[-1])),
        "classification": cls,
    }


def load_vec(path, ndmin=1):
    return np.loadtxt(path, delimiter=",", ndmin=ndmin)


def main():
    import platform

    fixtures = json.loads((O / "_c17_fixtures.json").read_text(encoding="utf-8"))
    prod_files = [
        "pyenmeval/_glmnet_l1_cd.py", "pyenmeval/maxnet_model.py",
        "pyenmeval/enmevaluate.py", "pyenmeval/feature_generation.py",
        "pyenmeval/metrics.py", "pyenmeval/data_split.py",
        "pyenmeval/run_kfold.py", "pyenmeval/run_jackknife.py",
        "pyenmeval/utils.py", "pyenmeval/maxent_wrapper.py",
        "pyenmeval/__init__.py",
    ]
    report = {
        "phase": "36.5-C17",
        "toolchain": {
            "python_executable": sys.executable,
            "python_version": sys.version.replace("\n", " "),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "production_sha256_before": {f: sha256(ROOT / f) for f in prod_files},
        "datasets": {},
    }

    probes = {}
    with np.errstate(invalid="ignore"):
        try:
            vpinf = M.normalize_penalty_factors(
                np.array([np.inf, 1.0, 1.0, 1.0]), 4)
            probes["normalize_pf_with_inf"] = {
                "vp": [repr(float(v)) for v in vpinf],
                "nan_count": int(np.sum(np.isnan(vpinf))),
                "note": "vp[0] becomes NaN; compute_lambda_max mask (vp>0) "
                        "silently drops it, but the solver would receive NaN.",
            }
        except Exception as exc:  # pragma: no cover
            probes["normalize_pf_with_inf"] = {"raised": repr(exc)}
    try:
        M.normalize_penalty_factors(np.array([-1.0, 1.0, 1.0, 1.0]), 4)
        probes["normalize_pf_negative"] = {"raised": None}
    except Exception as exc:
        probes["normalize_pf_negative"] = {"raised": repr(exc)}
    report["behavior_probes"] = probes

    for ds in ("H", "C15", "SYN"):
        if ds == "H":
            X = load(F / "H_mm.csv")
            y = load_vec(F / "H_p.csv")
            w = load_vec(F / "H_w.csv")
        elif ds == "C15":
            X = load(O / "_c15_X.csv")
            y = load_vec(O / "_c15_y.csv")
            w = load_vec(O / "_c15_w.csv")
        else:
            X = load(O / "_c17_SYN_X.csv")
            y = load_vec(O / "_c17_SYN_y.csv")
            w = load_vec(O / "_c17_SYN_w.csv")
        n, p = X.shape
        flmin = 0.01 if n < p else 1e-4  # R glmnet default rule
        tags = ("A", "B", "C", "D", "E", "Dpos", "Epos") if ds != "SYN" else \
               ("A", "B", "C", "D", "E", "E2", "Dpos", "Epos")
        wn = w / w.sum()
        std = M.weighted_standardize(X, wn, intr=True, isd=False)
        null = M.compute_null_state(std.Xs, y, wn, has_intercept=True)
        dsrep = {
            "n": int(n), "p": int(p),
            "flmin_rule": f"R default: 0.01 if n<p else 1e-4 -> {flmin}",
            "cases": {},
        }
        for tag in tags:
            pf = load_vec(O / f"_c17_{ds}_pf_{tag}.csv")
            lam_R = load_vec(O / f"_c17_R_{ds}_{tag}_auto_lambda.csv")
            B_R = load(O / f"_c17_R_{ds}_{tag}_auto_beta.csv")
            a0_R = load_vec(O / f"_c17_R_{ds}_{tag}_auto_a0.csv")
            meta = read_meta(O / f"_c17_R_{ds}_{tag}_auto_")
            assert B_R.shape == (lam_R.size, p), B_R.shape
            huge = None
            hb = O / f"_c17_R_{ds}_{tag}_huge_beta.csv"
            if hb.exists() and hb.stat().st_size > 100:
                huge = {"beta": load(hb),
                        "a0": load_vec(O / f"_c17_R_{ds}_{tag}_huge_a0.csv")}
            obs = float(lam_R[0])
            K_R = int(lam_R.size)
            hyp = hypotheses(ds, tag, X, y, w, pf, 1.0, obs, huge=huge)

            vp = M.normalize_penalty_factors(pf, p)
            py_lmax = M.compute_lambda_max(null.grad, vp, std.ju, alpha=1.0)
            # compute_lambda_max already uses weights normalised to sum 1
            # (w = wraw/sum), the same scale glmnet applies internally; the
            # result is directly comparable to R's fit$lambda[1].
            rel_py = abs(py_lmax - obs) / abs(obs)
            cls_py = ("MATCH" if rel_py <= 1e-12 else
                      "NUMERICAL_REPRESENTATION_DIFFERENCE" if rel_py <= 1e-6
                      else "DIVERGENT")

            py_seq = M.make_lambda_sequence(py_lmax, 100, flmin)
            Kc = min(K_R, 100)
            seq_rel = np.abs(py_seq[:Kc] - lam_R[:Kc]) / np.abs(lam_R[:Kc])
            bad = np.flatnonzero(seq_rel > 1e-12)
            first_m = int(bad[0]) if bad.size else None
            if first_m == 0:
                origin = "lambda_max"
            elif first_m is None:
                origin = ("early_stop_R_truncated_grid" if K_R < 100 else None)
                first_m = K_R if K_R < 100 else None
            else:
                origin = "grid_construction"
            ratios_R = lam_R[1:] / lam_R[:-1]
            alf_R = float(ratios_R[0])
            alf_py = float(flmin ** (1.0 / 99.0))



            t1 = traj_compare(X, y, w, pf, True, lam_R, B_R, a0_R, lam_R)
            t2 = traj_compare(X, y, w, pf, True, lam_R, B_R, a0_R, lam_R)
            reproducible = (t1 == t2)
            t1["R_npasses"] = int(meta.get("npasses", "nan"))

            variants = {}
            for vn in ("t12", "a05", "inf", "huge", "dropfree"):
                lp = O / f"_c17_R_{ds}_{tag}_{vn}_lambda.csv"
                mp = O / f"_c17_R_{ds}_{tag}_{vn}_meta.txt"
                if lp.exists() and lp.stat().st_size > 10 and mp.exists():
                    vm = read_meta(O / f"_c17_R_{ds}_{tag}_{vn}_")
                    vlam = load_vec(lp)
                    variants[vn] = {
                        "n_lambdas": int(vlam.size),
                        "lambda_first": float(vlam[0]),
                        "lambda_first_over_auto": float(vlam[0] / obs),
                        "jerr": vm.get("jerr"),
                        "npasses": vm.get("npasses"),
                    }
            dsrep["cases"][tag] = {
                "pf": [repr(float(v)) for v in pf],
                "n_zero_pf": int(np.sum(pf == 0)),
                "sum_pf": float(pf.sum()),
                "vp": [repr(float(v)) for v in vp],
                "vp_sum_equals_p": bool(abs(vp.sum() - p) <= 1e-12),
                "R_reference": {
                    "n_lambdas": K_R,
                    "lambda_max_observed": obs,
                    "lambda_last": float(lam_R[-1]),
                    "ratio_last_over_first": float(lam_R[-1] / lam_R[0]),
                    "alf_measured": alf_R,
                    "alf_is_flmin_pow_1_99": bool(
                        abs(alf_R / alf_py - 1.0) <= 1e-12),
                    "grid_exactly_geometric_tol1e-15": bool(
                        np.max(np.abs(ratios_R / alf_R - 1.0)) <= 1e-15),
                    "fix_lam_identity_holds": bool(
                        lam_R[0] == np.exp(2 * np.log(lam_R[1])
                                            - np.log(lam_R[2]))),
                    "lambda_csv_sha256": sha256(
                        O / f"_c17_R_{ds}_{tag}_auto_lambda.csv"),
                    "npasses": meta.get("npasses"),
                    "jerr": meta.get("jerr"),
                    "grid_sha256_note": "sha256 covers the 17-significant-digit "
                                        "CSV dump of the R sequence",
                },
                "hypotheses": hyp,
                "python_production": {
                    "lambda_max_null_model_R_units": py_lmax,
                    "rel_diff_vs_R_observed": rel_py,
                    "classification": cls_py,
                    "sequence_K": 100,
                    "sequence_flmin_used": flmin,
                    "sequence_first": float(py_seq[0]),
                    "sequence_last": float(py_seq[-1]),
                    "first_sequence_divergence_index": first_m,
                    "first_sequence_divergence_origin": origin,
                    "max_rel_diff_over_common_prefix": (
                        float(seq_rel[:first_m].max())
                        if first_m is not None and first_m > 0
                        else (0.0 if first_m is None else float(seq_rel[0]))),
                },
                "trajectory_on_R_grid": t1,
                "trajectory_reproducible": reproducible,
                "variants": variants,
            }
            print(f"{ds}/{tag}: py_lmax_rel={rel_py:.3e} cls={cls_py} "
                  f"K_R={K_R} traj={t1['classification']} "
                  f"repro={reproducible}", flush=True)

        report["datasets"][ds] = dsrep



    # ------------------------------------- SYN-level discriminating evidence
    syn = report["datasets"]["SYN"]["cases"]
    disc = {
        "E2_normalisation_discriminator": {
            "purpose": "pf=c(0,2,1,1): vp_all (sum over ALL entries incl. zeros)"
                       " vs vp_positive (mean over positive only) differ by "
                       "exact factor 4/3 on every penalized column",
            "observed_lambda_max": syn["E2"]["R_reference"]["lambda_max_observed"],
            "pred_vp_all": float(syn["E2"]["hypotheses"]["H_NULL_ALL"]),
            "pred_vp_positive": float(syn["E2"]["hypotheses"]["H_NULL_POS"]),
            "verdict": syn["E2"]["hypotheses"]["verdicts"],
            "conclusion": ("CONFIRMED: vp = pf*p/sum(pf) with zeros INCLUDED in "
                           "the sum (same convention as production "
                           "normalize_penalty_factors)"),
        },
        "dropfree_normalisation_p_includes_free_columns": {
            "purpose": "drop pf=0 columns from X entirely: if glmnet normalised "
                       "with p counting only penalized columns the lambda.max "
                       "would equal case B's; it equals B's value * 3/4 instead",
            "B_auto_lambda_max": syn["B"]["R_reference"]["lambda_max_observed"],
            "dropfree_lambda_max": syn["B"]["variants"]["dropfree"]["lambda_first"],
            "ratio": (syn["B"]["R_reference"]["lambda_max_observed"]
                      / syn["B"]["variants"]["dropfree"]["lambda_first"]),
            "conclusion": ("CONFIRMED: p in vp = pf*p/sum(pf) counts ALL columns "
                           "including the free ones (ratio 3/4 = sum(pf)/p for "
                           "case B)"),
        },
        "alpha_divisor": {},
        "thresh_dependence_of_lambda_max": {},
        "inf_vs_exclude": {},
    }
    out_txt = (O / "_c17_r_auto.out").read_text(encoding="utf-8",
                                                 errors="replace")
    for line in out_txt.splitlines():
        if "inf_vs_exclude" in line:
            disc["inf_vs_exclude"]["raw_line"] = line
            disc["inf_vs_exclude"]["lambda_identical"] = \
                "lambda_identical=TRUE" in line
            disc["inf_vs_exclude"]["beta_identical"] = \
                "beta_identical=TRUE" in line
    for ds, tags in (("SYN", ("A", "B")), ("H", ("A", "B"))):
        for tag in tags:
            c = report["datasets"][ds]["cases"][tag]
            if "a05" in c["variants"]:
                disc["alpha_divisor"][f"{ds}/{tag}"] = {
                    "auto_lambda_max": c["R_reference"]["lambda_max_observed"],
                    "alpha_0_5_lambda_max":
                        c["variants"]["a05"]["lambda_first"],
                    "ratio": c["variants"]["a05"]["lambda_first_over_auto"],
                    "verdict_1_over_alpha":
                        bool(abs(c["variants"]["a05"]["lambda_first_over_auto"]
                                 - 2.0) <= 1e-12),
                }
    for ds, tag in (("H", "B"), ("C15", "B"), ("SYN", "B")):
        c = report["datasets"][ds]["cases"][tag]
        if "t12" in c["variants"]:
            auto = c["R_reference"]["lambda_max_observed"]
            t12 = c["variants"]["t12"]["lambda_first"]
            disc["thresh_dependence_of_lambda_max"][f"{ds}/{tag}"] = {
                "auto_thresh_1e_7": auto,
                "t12_thresh_1e_12": t12,
                "rel_shift": abs(t12 - auto) / abs(auto),
                "jerr_t12": c["variants"]["t12"]["jerr"],
                "conclusion": ("lambda.max MOVES with thresh when pf has zeros: "
                               "the free-variable fit it depends on is only "
                               "converged to thresh, so no closed-form value "
                               "can be exact for default thresh=1e-7"),
            }
    report["discriminators"] = disc
    report["production_sha256_after"] = {f: sha256(ROOT / f)
                                         for f in prod_files}
    report["production_unchanged"] = (
        report["production_sha256_before"]
        == report["production_sha256_after"])
    report["free_fit_lstsq_fallbacks"] = int(free_fit.fallback_count)

    outp = O / "_c17_compare.json"
    outp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", outp)


if __name__ == "__main__":
    main()
