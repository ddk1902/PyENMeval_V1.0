# tests/test_phase36_4_glmnet_solver.py
# FASE 36.4: micro-auditorias A-E y test central lambda 144/145 del solver
# tipo glmnet (GlmnetL1CD).
#
# Regla de fase:
#   Cada asercion esta anclada a evidencia R <-> Python previamente auditada
#   (trazas instrumentadas de glmnetpp) o a la derivacion matematica del
#   codigo fuente de referencia. Los valores esperados NO se inventan.
#
# Fixtures (extraidos por .audit_jsonl/phase36_4_build_fixtures.py):
#   tests/fixtures/phase36_4/H_*.csv        datos clase H (46 x 196)
#   tests/fixtures/phase36_4/ref_xm.csv     xm FASE 19 (EXACTO vs R)
#   tests/fixtures/phase36_4/ref_xs.csv     xs FASE 19
#   tests/fixtures/phase36_4/ref_grad_l145.npz  GRAD_STATE R lambda=145
#   tests/fixtures/phase36_4/ref_l145_trace.jsonl  traza R de barridos
#   tests/fixtures/phase36_4/manifest.json  derivados de la traza

import json
from pathlib import Path

import numpy as np
import pytest

from pyenmeval._glmnet_l1_cd import (
    GlmnetL1CD,
    compute_convergence_tolerance,
    compute_gradient,
    compute_lambda_max,
    compute_null_state,
    coordinate_update,
    make_lambda_sequence,
    normalize_penalty_factors,
    strong_threshold,
    update_strong_map,
    weighted_standardize,
)

FIX = Path(__file__).resolve().parent / "fixtures" / "phase36_4"

# Constantes R de la traza (tambien en manifest; aqui como ancla documental)
R_B0_NULL = -6.163314804034641       # b0 nulo (entrada a lambda 144/145)
R_B0_END_L145 = -6.163479951220249   # b0 final de lambda 145 (13 barridos)
R_TOL = 1.5051190541389378e-09       # tol = 1e-7 * dev0
R_DLX_L145_S1 = 1.096602195450875e-08
R_STRONG_144 = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
R_STRONG_145 = list(range(27)) + [94, 95, 96, 97]
R_NEW_145 = [0, 1, 2, 3, 4, 5, 24, 25, 26, 94, 95, 96, 97]


@pytest.fixture(scope="module")
def H():
    """Datos clase H y evidencia R cargada una sola vez."""
    data = {
        "X": np.loadtxt(FIX / "H_mm.csv", delimiter=","),
        "y": np.loadtxt(FIX / "H_p.csv", delimiter=","),
        "wraw": np.loadtxt(FIX / "H_w.csv", delimiter=","),
        "pf": np.loadtxt(FIX / "H_reg.csv", delimiter=","),
        "grid": np.loadtxt(FIX / "H_lambda.csv", delimiter=","),
        "xm_ref": np.loadtxt(FIX / "ref_xm.csv", delimiter=","),
        "xs_ref": np.loadtxt(FIX / "ref_xs.csv", delimiter=","),
        "ref": dict(np.load(FIX / "ref_grad_l145.npz")),
    }
    data["manifest"] = json.loads((FIX / "manifest.json").read_text(encoding="utf-8"))
    strong_calls, decisions, sweeps, ops = {}, {}, {}, {}
    for line in (FIX / "ref_l145_trace.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        t = o["type"]
        if t == "STRONG_CALL_ENTER":
            strong_calls[(o["lambda_index"], o["overload_id"])] = o
        elif t == "STRONG_DECISION":
            decisions.setdefault((o["lambda_index"], o["overload_id"]), []).append(o)
        elif t == "SWEEP_BEGIN":
            sweeps[(o["lambda_index"], o["sweep_id"])] = o
        elif t == "OP":
            ops.setdefault((o["lambda_index"], o["sweep_id"]), {})[o["k"]] = o
    data["strong_calls"] = strong_calls
    data["strong_decisions"] = decisions
    data["sweeps"] = sweeps
    data["ops"] = ops
    data["w"] = data["wraw"] / data["wraw"].sum()
    return data


@pytest.fixture(scope="module")
def null_state(H):
    """Estado nulo construido SOLO con las primitivas del modulo."""
    std = weighted_standardize(H["X"], H["w"])
    null = compute_null_state(std.Xs, H["y"], H["w"])
    return std, null


@pytest.fixture(scope="module")
def fitted(H):
    """Camino completo lambda[0..144] (incluye lambda indices 144 y 145)."""
    sol = GlmnetL1CD().fit(
        H["X"],
        H["y"],
        H["grid"][:145],
        sample_weight=H["wraw"],
        penalty_factor=H["pf"],
    )
    return sol


@pytest.fixture(scope="module")
def vp(H):
    return normalize_penalty_factors(H["pf"], H["X"].shape[1])


# ---------------------------------------------------------------------------
# TEST A - STANDARDIZATION
# ---------------------------------------------------------------------------
def test_a1_xm_matches_fase19_reference(H, null_state):
    std, _ = null_state
    # FASE 19: XM_ALIGNMENT = EXACT (delta 0.0)
    assert np.max(np.abs(std.xm - H["xm_ref"])) <= 1e-15


def test_a2_xs_matches_fase19_reference(H, null_state):
    std, _ = null_state
    # Auditoria previa: XS_MAX_ABS_DELTA = 1.388e-16
    assert np.max(np.abs(std.xs - H["xs_ref"])) <= 1e-15


def test_a3_standardized_matrix_matches_R_memory(H, null_state):
    std, _ = null_state
    # X en memoria de R (GRAD_STATE WRITE): H1 FASE 18/19 = 5.329e-15
    assert np.max(np.abs(std.Xs - H["ref"]["X"])) <= 1e-14


def test_a4_weighted_centering_and_scaling_invariants(H, null_state):
    std, _ = null_state
    w = H["w"]
    assert std.ju.all()                     # sin columnas constantes en H
    assert np.all(std.xs > 0.0)             # ZERO_SCALE = 0
    means = (w[:, None] * std.Xs).sum(axis=0)
    vars_ = (w[:, None] * std.Xs**2).sum(axis=0)
    assert np.max(np.abs(means)) <= 1e-15
    assert np.max(np.abs(vars_ - 1.0)) <= 1e-15
    # pesos: normalizacion w = wraw/sum(wraw) con suma 1
    assert w.sum() == pytest.approx(1.0, rel=0.0, abs=1e-16)


# ---------------------------------------------------------------------------
# TEST B - GRADIENTE
# ---------------------------------------------------------------------------
def test_b1_residual_matches_R(H, null_state):
    std, null = null_state
    # resid_w de R (GRAD_STATE CONSUME lambda=145): r = w*(y-q0), delta 0.0
    assert np.max(np.abs(null.r - H["ref"]["resid_w"])) <= 1e-18


def test_b2_gradient_matches_R(H, null_state):
    std, null = null_state
    g = compute_gradient(std.Xs, null.r)
    # Auditoria previa: GRADIENT_MAX_ABS_DELTA = 1.301e-18
    assert np.max(np.abs(g - H["ref"]["g"])) <= 5e-18
    # k=0 contra la traza STRONG_DECISION (1.6454059366704406e-03)
    g0_r = H["strong_decisions"][(145, 1)][0]["g"]
    assert abs(g[0] - g0_r) <= 5e-18


def test_b3_gradient_uses_standardized_matrix_not_raw(H, null_state):
    std, null = null_state
    g_std = compute_gradient(std.Xs, null.r)
    g_raw = compute_gradient(H["X"], null.r)
    # Evidencia FASE 18: con X cruda el gradiente diverge (ratio ~1/xs)
    assert np.max(np.abs(g_std - g_raw)) > 1e-3


def test_b4_decision_gradient_matches_R_decisions(H, null_state):
    std, null = null_state
    g_abs = np.abs(compute_gradient(std.Xs, null.r))
    deltas = [
        abs(g_abs[d["k"]] - d["g"])
        for d in H["strong_decisions"][(145, 1)]
    ]
    assert max(deltas) <= 5e-18


# ---------------------------------------------------------------------------
# PESOS / PENALTY FACTORS / LAMBDA (componentes exigidos por la fase)
# ---------------------------------------------------------------------------
def test_w1_sample_weights_match_R(H):
    # w = wraw/sum(wraw): identico al w del GRAD_STATE de R (delta 0.0)
    assert np.max(np.abs(H["w"] - H["ref"]["w"])) == 0.0
    # el caso de referencia NO es uniforme (8 pesos 1 y 38 pesos 100)
    assert not np.allclose(H["w"], 1.0 / H["w"].size)
    assert H["w"].sum() == pytest.approx(1.0, rel=0.0, abs=1e-16)


def test_w2_weights_flow_into_fitted_solver(H, fitted):
    assert np.max(np.abs(fitted.weights_ - H["ref"]["w"])) == 0.0


def test_p1_penalty_factor_normalization(vp, H):
    # vp = pf*p/sum(pf): k=0 -> 0.950540367242377 (penalty de la traza R)
    trace_penalty = H["strong_decisions"][(145, 1)][0]["penalty"]
    assert vp[0] == trace_penalty
    assert vp.sum() == pytest.approx(H["X"].shape[1], rel=1e-14)
    tr = H["strong_decisions"][(145, 1)]
    assert max(abs(vp[d["k"]] - d["penalty"]) for d in tr) <= 1e-15


def test_l1_lambda_sequence_log_spacing(H):
    grid = H["grid"]
    assert grid.size == 200
    r_exact = (1e-4) ** (1.0 / 199.0)
    ratios = grid[1:] / grid[:-1]
    assert np.max(np.abs(ratios - r_exact)) <= 1e-13
    assert grid[-1] / grid[0] == pytest.approx(1e-4, rel=1e-15)
    # regeneracion con la primitiva del modulo (mismo lambda_max y ratio)
    regen = make_lambda_sequence(grid[0], 200, 1e-4)
    assert np.max(np.abs(regen / grid - 1.0)) <= 1e-12


def test_l2_lambda_max_formula(H, null_state, vp):
    std, null = null_state
    lam_max = compute_lambda_max(null.grad, vp, std.ju, alpha=1.0)
    # formula max|g|/vp verificada contra un calculo independiente...
    assert lam_max == pytest.approx(np.max(np.abs(null.grad) / vp), rel=1e-15)
    # ...pero NO explica el lambda[0] de la rejilla H (procedencia
    # NOT_CONFIRMED, documentado en la auditoria de la fase)
    assert lam_max != H["grid"][0]


# ---------------------------------------------------------------------------
# TEST D - INTERCEPTO
# ---------------------------------------------------------------------------
def _sweeps_li145(fitted):
    return fitted.lambda_records_[144].sweeps


def test_d1_intercept_update_identity_every_sweep(fitted):
    # d0 = resid_sum / new_weight_sum en TODOS los barridos de 144/145
    for rec in (fitted.lambda_records_[143], fitted.lambda_records_[144]):
        for s in rec.sweeps:
            assert s.update_term == s.resid_sum / s.new_weight_sum
            # b0_after = fl(b0_before + d0)  (misma operacion que la ref.)
            assert s.b0_after == s.b0_before + s.update_term
            # dlx del intercepto = xmz * d0^2
            assert s.dlx_intercept_term == pytest.approx(
                s.new_weight_sum * s.update_term**2, rel=1e-12
            )


def test_d2_intercept_b0_continuity(fitted):
    for rec in (fitted.lambda_records_[143], fitted.lambda_records_[144]):
        for prev, s in zip(rec.sweeps, rec.sweeps[1:]):
            assert s.b0_before == prev.b0_after      # exacto (traza: PASS)


def test_d3_lambda145_entry_state_matches_R(H, fitted):
    s1 = _sweeps_li145(fitted)[0]
    # entrada identica a R: b0 nulo y beta = 0 en todas las coordenadas
    assert s1.b0_before == R_B0_NULL
    assert s1.b0_before == float(H["ref"]["b0"])
    assert all(bb == 0.0 for _, bb, _ in s1.op_deltas)
    # residuo de entrada: r_sum de orden ruido (< 1e-16), b0 no se mueve
    assert abs(s1.update_term) <= 1e-16
    assert s1.b0_after == s1.b0_before


def test_d4_intercept_only_moves_at_final_sweep(H, fitted):
    sweeps = _sweeps_li145(fitted)
    ref = H["manifest"]["sweep_summary"]
    for s in sweeps[:-1]:
        assert s.b0_after == R_B0_NULL               # delta_b0 = 0 en 1..12
    last = sweeps[-1]
    r_last = ref["lambda_index=145|sweep=13"]
    # el impulso real del intercepto ocurre en el barrido 13 (tras el
    # recomputo IRLS): d0 ~ -1.651471856074025e-04 en la traza R
    assert last.update_term == pytest.approx(
        r_last["update_term"], rel=1e-9
    )
    assert abs(last.update_term) > 1e-5


def test_d5_intercept_end_value_matches_R(H, fitted):
    # b0 final de lambda145: -6.163479951220249 (exacto en nuestra corrida)
    assert fitted.intercept_ == R_B0_END_L145
    assert _sweeps_li145(fitted)[-1].b0_after == R_B0_END_L145
    r_last = H["manifest"]["sweep_summary"]["lambda_index=145|sweep=13"]
    assert fitted.intercept_ == r_last["b0_after"]


def test_d6_intercept_mechanism_formula_from_source(fitted):
    # d != 0 => intercept += d; dlx = max(xmz*d^2, dlx); r -= d*v
    s = _sweeps_li145(fitted)[-1]
    assert s.update_term == pytest.approx(
        s.resid_sum / s.new_weight_sum, rel=1e-15
    )
    # el termino del intercepto participa en dlx del barrido 13
    assert s.dlx >= s.dlx_intercept_term


# ---------------------------------------------------------------------------
# TEST E - CONVERGENCE / DLX
# ---------------------------------------------------------------------------
def test_e1_convergence_tolerance_formula(H, fitted):
    # thr = thresh_usuario * dev0 = 1.5051190541389378e-09 (exacto vs R)
    assert fitted.tolerance_ == R_TOL
    assert fitted.tolerance_ == compute_convergence_tolerance(
        1e-7, fitted.dev0_
    )
    assert (
        H["manifest"]["sweep_summary"]["lambda_index=145|sweep=1"]["tolerance"]
        == R_TOL
    )
    # dev0 del estado nulo binario: -(b0*q0 + log(1-q0))
    assert fitted.dev0_ == pytest.approx(0.015051190541389378, rel=1e-14)


def test_e2_sweep1_dlx_matches_R_and_continues(H, fitted):
    s1 = _sweeps_li145(fitted)[0]
    r1 = H["manifest"]["sweep_summary"]["lambda_index=145|sweep=1"]
    # dlx R = 1.096602195450875e-08; nuestra medicion difiere ~3.6e-11 rel
    assert abs(s1.dlx - R_DLX_L145_S1) / R_DLX_L145_S1 <= 1e-6
    # descomposicion: domina la coordenada k=7 (xv*d^2), NO el intercepto
    assert s1.dlx == s1.dlx_coord_term
    assert s1.dlx_coord_k == 7
    assert s1.dlx_intercept_term < s1.dlx_coord_term
    # decision CONTINUE: dlx >= tol (R: CONTINUE en barrido 1)
    assert s1.converged is False
    assert s1.decision == "CONTINUE"
    assert r1["decision"] == "CONTINUE"


def test_e3_dlx_coord_term_decomposition(fitted):
    s1 = _sweeps_li145(fitted)[0]
    # el termino de coordenada proviene de xv*d^2 con d = beta_after-0
    d7 = [ba for k, _, ba in s1.op_deltas if k == 7][0]
    assert d7 != 0.0
    ratio = s1.dlx_coord_term / (d7 * d7)
    # xv = sum(v*x^2) ~ q0*(1-q0) = 0.0020964268060165245 en el estado nulo
    assert ratio == pytest.approx(s1.new_weight_sum, rel=1e-6)




# ---------------------------------------------------------------------------
# TEST C - STRONG MAP PERSISTENTE
# ---------------------------------------------------------------------------
def test_c1_strong_threshold_matches_trace(H):
    calls = H["strong_calls"]
    t144 = strong_threshold(1.0, H["grid"][143], H["grid"][142])
    t145 = strong_threshold(1.0, H["grid"][144], H["grid"][143])
    assert t144 == calls[(144, 1)]["tlam"]          # delta 0.0
    assert t145 == calls[(145, 1)]["tlam"]          # delta 0.0


def test_c2_strong_map_lambda144_then_lambda145(H, null_state, vp):
    std, null = null_state
    g_abs = np.abs(null.grad)
    excluded = ~std.ju
    smap = np.zeros(g_abs.size, dtype=bool)
    # lambda 144 (grid[143]): 18 fuertes = [6..23]
    new144 = update_strong_map(
        smap, g_abs, vp, strong_threshold(1.0, H["grid"][143], H["grid"][142]),
        excluded,
    )
    assert sorted(np.flatnonzero(smap)) == R_STRONG_144 == new144
    # lambda 145 (grid[144]) con MAPA PERSISTENTE: 13 nuevas + 18 heredadas
    new145 = update_strong_map(
        smap, g_abs, vp, strong_threshold(1.0, H["grid"][144], H["grid"][143]),
        excluded,
    )
    assert new145 == R_NEW_145                     # SOLO las nuevas
    assert sorted(np.flatnonzero(smap)) == R_STRONG_145
    assert int(smap.sum()) == 31


def test_c3_strong_evaluation_counts_match_trace(H, null_state, vp):
    std, null = null_state
    # La traza R evalua 196 pares en lambda144 (mapa vacio) y 178 en
    # lambda145 (se salta las 18 ya fuertes): 717 = 196+178+178+165.
    counts = {k: len(v) for k, v in H["strong_decisions"].items()}
    assert counts[(144, 1)] == 196
    assert counts[(144, 2)] == 178
    assert counts[(145, 1)] == 178
    assert counts[(145, 2)] == 165
    assert sum(counts.values()) == 717
    # Nuestra llamada persistente no reevalua las ya fuertes: devuelve 13
    # nuevas, identicas a las decisiones nuevas de R en (145, ovl=1).
    r_new = sorted(
        d["k"] for d in H["strong_decisions"][(145, 1)] if d["decision"]
    )
    assert r_new == R_NEW_145


# ---------------------------------------------------------------------------
# TEST CENTRAL - REPRODUCCIÓN COMPLETA λ144 → λ145
# ---------------------------------------------------------------------------

def test_central_lambda_144_to_145_full_reproduction(H, fitted):
    """
    Test central: reproduce la transición λ144 → λ145 del solver.

    Valores de referencia extraídos de:
    - manifest.json (sweep_summary, strong_final_sets)
    - ref_l145_trace.jsonl (STRONG_CALL_ENTER, STRONG_DECISION, SWEEP_BEGIN)
    - ref_grad_l145.npz (estado nulo/gradiente lambda 145)

    NOT_CONFIRMED: coeficientes finales (no hay traza R de beta por lambda);
                   active set final (la traza R no registra active_set final).
    """
    rec144 = fitted.lambda_records_[143]
    rec145 = fitted.lambda_records_[144]
    manifest = H["manifest"]

    # ============================================================
    # LAMBDA 144
    # ============================================================
    r_strong_144 = manifest["strong_final_sets"]["144"]
    assert sorted(rec144.strong_new) == r_strong_144
    assert rec144.strong_count == len(r_strong_144)
    assert rec144.kkt_new == []

    # Sweeps en λ144: 1 solo barrido full (F)
    r_s144_s1 = manifest["sweep_summary"]["lambda_index=144|sweep=1"]
    assert len(rec144.sweeps) == 1
    s144 = rec144.sweeps[0]
    assert s144.phase == "F"
    assert s144.n_strong == 18
    assert s144.coords == r_s144_s1["coords"]
    assert s144.active_set == r_s144_s1["active_set"]
    assert s144.b0_before == pytest.approx(r_s144_s1["b0_before"], rel=1e-14)
    assert s144.b0_after == pytest.approx(r_s144_s1["b0_after"], rel=1e-14)
    assert s144.dlx < fitted.tolerance_
    assert s144.converged is True
    assert s144.decision == "STOP"
    assert r_s144_s1["decision"] == "STOP"

    # Intercepto final λ144
    assert rec144.b0_final == pytest.approx(R_B0_NULL, rel=1e-14)
    assert s144.b0_after == pytest.approx(R_B0_NULL, rel=1e-14)

    # ============================================================
    # LAMBDA 145
    # ============================================================
    r_strong_145 = manifest["strong_final_sets"]["145"]
    assert sorted(np.flatnonzero(fitted.strong_map_)) == r_strong_145
    assert rec145.strong_count == len(r_strong_145)
    assert sorted(rec145.strong_new) == R_NEW_145
    assert rec145.kkt_new == []

    # Sweeps en λ145: 13 barridos (patrón F, P×9, F, F)
    r_sweeps_145 = {
        1: manifest["sweep_summary"]["lambda_index=145|sweep=1"],
        10: manifest["sweep_summary"]["lambda_index=145|sweep=10"],
        11: manifest["sweep_summary"]["lambda_index=145|sweep=11"],
        12: manifest["sweep_summary"]["lambda_index=145|sweep=12"],
        13: manifest["sweep_summary"]["lambda_index=145|sweep=13"],
    }
    assert len(rec145.sweeps) == 13

    # Barrido 1 (full): 31 coordenadas (strong set), dlx > tol -> CONTINUE
    s145_1 = rec145.sweeps[0]
    r1 = r_sweeps_145[1]
    assert s145_1.phase == "F"
    assert s145_1.n_strong == 31
    assert s145_1.coords == r1["coords"]
    assert s145_1.active_set == r1["active_set"]
    assert s145_1.b0_before == pytest.approx(r1["b0_before"], rel=1e-14)
    assert s145_1.b0_after == pytest.approx(r1["b0_after"], rel=1e-14)
    assert s145_1.dlx == pytest.approx(r1["dlx"], rel=1e-6)
    assert s145_1.converged is False
    assert s145_1.decision == "CONTINUE"
    assert r1["decision"] == "CONTINUE"

    # Barrido 10 (partial): 12 coordenadas (active set), dlx > tol -> CONTINUE
    s145_10 = rec145.sweeps[9]
    r10 = r_sweeps_145[10]
    assert s145_10.phase == "P"
    assert s145_10.n_strong == 31
    assert s145_10.coords == r10["coords"]
    assert s145_10.active_set == r10["active_set"]
    assert s145_10.b0_before == pytest.approx(r10["b0_before"], rel=1e-14)
    assert s145_10.b0_after == pytest.approx(r10["b0_after"], rel=1e-14)
    assert s145_10.dlx == pytest.approx(r10["dlx"], rel=1e-6)
    assert s145_10.converged is False
    assert s145_10.decision == "CONTINUE"
    assert r10["decision"] == "CONTINUE"

    # Barrido 11 (partial): 12 coordenadas, dlx < tol -> STOP (WLS convergido)
    s145_11 = rec145.sweeps[10]
    r11 = r_sweeps_145[11]
    assert s145_11.phase == "P"
    assert s145_11.coords == r11["coords"]
    assert s145_11.active_set == r11["active_set"]
    assert s145_11.b0_before == pytest.approx(r11["b0_before"], rel=1e-14)
    assert s145_11.b0_after == pytest.approx(r11["b0_after"], rel=1e-14)
    assert s145_11.dlx == pytest.approx(r11["dlx"], rel=1e-6)
    assert s145_11.converged is True
    assert s145_11.decision == "STOP"
    assert r11["decision"] == "STOP"

    # Barrido 12 (full, nuevo ciclo IRLS): 31 coordenadas, dlx < tol -> STOP
    s145_12 = rec145.sweeps[11]
    r12 = r_sweeps_145[12]
    assert s145_12.phase == "F"
    assert s145_12.coords == r12["coords"]
    assert s145_12.active_set == r12["active_set"]
    assert s145_12.b0_before == pytest.approx(r12["b0_before"], rel=1e-14)
    assert s145_12.b0_after == pytest.approx(r12["b0_after"], rel=1e-14)
    assert s145_12.dlx == pytest.approx(r12["dlx"], rel=1e-6)
    assert s145_12.converged is True
    assert s145_12.decision == "STOP"
    assert r12["decision"] == "STOP"

    # Barrido 13 (full, ciclo IRLS final): 31 coordenadas, INTERCEPTO SE ACTUALIZA
    s145_13 = rec145.sweeps[12]
    r13 = r_sweeps_145[13]
    assert s145_13.phase == "F"
    assert s145_13.coords == r13["coords"]
    assert s145_13.active_set == r13["active_set"]
    assert s145_13.b0_before == pytest.approx(r13["b0_before"], rel=1e-14)
    assert s145_13.b0_after == pytest.approx(r13["b0_after"], rel=1e-14)
    assert s145_13.dlx == pytest.approx(r13["dlx"], rel=1e-6)
    assert s145_13.update_term == pytest.approx(r13["update_term"], rel=1e-9)
    assert abs(s145_13.update_term) > 1e-5
    # NOTA: en la implementación actual el término de coordenada (k=15) sigue
    # dominando sobre el término del intercepto incluso en el barrido 13.
    # R reporta dlx total = 1.004e-09; Python: coord=1.004e-09, intercept=5.72e-11.
    # No se asume dominancia del intercepto sin evidencia R de descomposición.
    assert s145_13.dlx_coord_term == pytest.approx(s145_13.dlx, rel=1e-6)
    assert s145_13.converged is True
    assert s145_13.decision == "STOP"
    assert r13["decision"] == "STOP"

    # Intercepto final λ145 (tras 13 barridos y 2 ciclos IRLS)
    assert rec145.b0_final == pytest.approx(R_B0_END_L145, rel=1e-14)
    assert s145_13.b0_after == pytest.approx(R_B0_END_L145, rel=1e-14)
    assert fitted.intercept_ == pytest.approx(R_B0_END_L145, rel=1e-14)

    # Ciclos IRLS en λ145: 2 (evidencia: traza R tiene 2 ciclos IRLS)
    assert rec145.irls_cycles == 2

    # ============================================================
    # CONVERGENCIA GLOBAL DEL CAMINO
    # ============================================================
    assert fitted.converged_ is True
    # Total passes al final de λ145: 157 (coincide con traza R: passes=157 en sweep 13)
    assert fitted.passes_ == 157

    # ============================================================
    # CAMPOS NOT_CONFIRMED (sin evidencia R suficiente)
    # ============================================================
    # Coeficientes finales: no hay traza R de beta por lambda para comparar
    # Active set final: la traza R no registra active_set al final de cada lambda
    # NOT_CONFIRMED - documentado aquí para la auditoría



# ---------------------------------------------------------------------------
# TEST F - INTERCEPT FALSE (FASE 36.5-C13; regresion del caso B de C12)
# ---------------------------------------------------------------------------
# Con intercept=False, R glmnet 4.1.10 fija a0=0 y usa q0=0.5 en el estado
# nulo (construct(): q0=0.5, b0=0.0, v=0.25*w, r=w*(y-0.5), xmz=0.25,
# dev=-log(1-0.5)=log 2 aprox). La divergencia C12 (offset 6.1633 desde m=0)
# debe fallar antes del fix y pasar despues, sin tocar intercept=True.

R_B0_NULL_NOINT = 0.0  # intercepto nulo sin intercepto (fuente R auditada)


@pytest.fixture(scope="module")
def null_noint(H):
    """Estado nulo con intercept=False: intr=False y q0=0.5."""
    std = weighted_standardize(H["X"], H["w"], intr=False, isd=False)
    null = compute_null_state(std.Xs, H["y"], H["w"], has_intercept=False)
    return std, null


@pytest.fixture(scope="module")
def fitted_noint(H):
    return GlmnetL1CD(intercept=False).fit(
        H["X"], H["y"], H["grid"][:10],
        sample_weight=H["wraw"], penalty_factor=H["pf"])


def test_f1_null_state_intercept_false(H, null_noint):
    std, null = null_noint
    assert null.b0 == R_B0_NULL_NOINT
    assert null.q0 == 0.5
    assert null.xmz == pytest.approx(0.25)
    assert np.allclose(null.v, 0.25 * H["w"])
    assert np.allclose(null.r, H["w"] * (H["y"] - 0.5))
    # dev0 = -log(1-0.5) + sum(w*y*log y + w*(1-y)*log(1-y)); y binario -> log 2
    assert null.dev0 == pytest.approx(np.log(2.0))


def test_f2_fitted_intercept_false_stays_zero(H, fitted_noint):
    assert fitted_noint.intercept_ == R_B0_NULL_NOINT
    for rec in fitted_noint.lambda_records_:
        assert rec.b0_final == R_B0_NULL_NOINT
        for sw in rec.sweeps:
            assert sw.b0_before == R_B0_NULL_NOINT
            assert sw.b0_after == R_B0_NULL_NOINT
            assert sw.update_term == 0.0


def test_f3_intercept_true_unchanged(H, fitted):
    # Control de no regresion: intercept=True conserva las referencias C9-C12.
    assert fitted.intercept_ == R_B0_END_L145
    assert fitted.intercept is True
    assert GlmnetL1CD().intercept is True


def test_f4_predict_no_intercept_contribution(H, fitted_noint):
    eta = fitted_noint.intercept_ + fitted_noint.standardization_.Xs @ fitted_noint.coef_
    p = 1.0 / (1.0 + np.exp(-eta))
    assert np.allclose(fitted_noint.predict_proba(H["X"]), p)


def test_f5_correlated_predictors_noint_runs_zero_intercept():
    root = Path(__file__).resolve().parent.parent
    Xa = np.loadtxt(str(root / ".audit_jsonl" / "_c12_A_small_X.csv"),
                    delimiter=",")
    ya = np.loadtxt(str(root / ".audit_jsonl" / "_c12_A_small_y.csv"),
                    delimiter=",")
    grid = np.loadtxt(str(root / ".audit_jsonl" / "_c12_R_A_small_lambda.csv"),
                      delimiter=",")
    sol = GlmnetL1CD(intercept=False).fit(Xa, ya, grid)
    assert sol.intercept_ == R_B0_NULL_NOINT
    for rec in sol.lambda_records_:
        assert rec.b0_final == R_B0_NULL_NOINT

