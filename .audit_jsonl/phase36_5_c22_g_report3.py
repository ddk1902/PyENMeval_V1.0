# C22-G informe final (parte 3: pruebas, limites, pendientes) + escritura
import hashlib, json
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
r = json.loads((O/"phase36_5_c22_report_part2.json").read_text())

r["tests"] = {
 "executed": [
  {"name": "22 referencias R de C17 (lambda_max + secuencia completa)",
   "result": "22/22 MATCH; 0 regresiones"},
  {"name": "focalizados H/B, H/C, C15/E (lambda_max, rejilla, beta, a0, eta, pasadas, convergencia)",
   "result": "lambda_max rel <= 6.7e-16; H/B trayectoria 1.2e-13"},
  {"name": "todos los factores positivos (C15/Dpos)", "result": "rel = 0.0"},
  {"name": "variantes intercept x standardize (H/B)", "result": "ejecutadas; solo (True,False) tiene referencia R"},
  {"name": "secuencias explicitas de lambdas (H/B, C15/E)", "result": "bitwise identicas a la rejilla de entrada y reproducibles"},
  {"name": "rejilla maxnet (H, K=200)", "result": "max_rel = 0.0, bitwise"},
  {"name": "guardas: penalty_factor=Inf, fit(None), MaxNet lambdas=None, post_m0 todo-libre",
   "result": "todos con comportamiento identico al pre-edit"},
  {"name": "no-regresion pre-edit vs post-edit", "result": "bitwise identico en beta/a0/npasses"},
  {"name": "pytest tests/ (suite completa)", "result": "131 passed, 1 failed"},
 ],
 "failed": [
  {"name": "tests/test_phase36_4_glmnet_solver.py::test_a4_weighted_centering_and_scaling_invariants",
   "error": "assert 2.2620794126737565e-15 <= 1e-15",
   "verdict": "PRE-EXISTING, NO introducido por C22",
   "proof": ("se restauro temporalmente el archivo pre-edit desde el backup y el test fallo de forma "
             "identica (mismo valor 2.2620794126737565e-15). Es el redondeo acumulado ya documentado "
             "en phase36_4_glmnet_solver.json; la tolerancia no se altero."),
   "related_audit": ".audit_jsonl/phase36_4_glmnet_solver.json (test_a4 invariante 2.262e-15 > 1e-15)"},
 ],
 "blocked": [],
 "not_performed": [
  "rejillas R con standardize=TRUE: las 22 referencias de C17 se generaron con standardize=FALSE; no hay referencia R para el otro modo.",
  "alpha<1: fuera del alcance de la correccion (la formula /max(alpha,1e-3) se preserva sin cambio).",
  "otras familias (poisson, cox, multinomial): no implementadas en el solver Python.",
  "early-stop de glmnet (K<100): make_lambda_sequence sigue devolviendo nlambda; diferencia estructural PRE-EXISTENTE (C17/F8), no abordada.",
  "correccion de penalty_factor=Inf: brecha PRE-EXISTENTE, fuera del defecto de lambda_max.",
  "cableado de compute_lambda_max_post_m0 en una ruta de produccion: NO hecho (no existe ruta auto lambdas=None; ver limitaciones).",
 ],
}

r["limitations_and_pending_discrepancies"] = [
 {"id": "L1", "severity": "MEDIA",
  "issue": ("compute_lambda_max_post_m0 es una primitiva CORRECTA pero NO cableada en produccion. "
   "C17/F1 confirmo que GlmnetL1CD.fit exige lambdas explicitos y MaxNetModel solo auto-genera la "
   "rejilla maxnet 0.1.4 (que no usa lambda_max). Por tanto la correccion no altera ningun fit existente."),
  "consequence": "el defecto queda corregido a nivel de primitiva; la ruta auto glmnet-style sigue sin existir (por diseno, contrato 36.5-A)."},
 {"id": "L2", "severity": "MEDIA",
  "issue": "trayectoria H/C diverge de R: d_beta=7.33, d_a0=0.248 sobre la rejilla R exacta.",
  "verdict": "PRE-EXISTENTE, demostrado bitwise identico pre vs post edit. NO es una regresion de C22 y NO esta resuelto por C22 (esta fuera del alcance de lambda_max)."},
 {"id": "L3", "severity": "BAJA",
  "issue": "test_a4 falla (2.262e-15 > 1e-15).",
  "verdict": "PRE-EXISTENTE desde phase36_4; tolerancia preservada a proposito."},
 {"id": "L4", "severity": "MEDIA",
  "issue": "penalty_factor=Inf produce [nan,0,0,0] en normalize_penalty_factors en vez de raise.",
  "verdict": "PRE-EXISTENTE y NO alterado por C22 (verificado identico). El requisito 6 pide comprobar que NO aparecen NaN silenciosos por accidente: sigue siendo el comportamiento previo, no un dano nuevo."},
 {"id": "L5", "severity": "BAJA",
  "issue": "GlmnetL1CD.fit(None) no lanza ValueError (np.asarray(None) -> array(nan), size 1).",
  "verdict": "PRE-EXISTENTE, identico pre y post edit. No se volvio silenciosamente valido por accidente."},
 {"id": "L6", "severity": "BAJA",
  "issue": "make_lambda_sequence no implementa el early-stop de glmnet (K<100 en 15/22 casos).",
  "verdict": "estructura PRE-EXISTENTE (C17/F8); la secuencia completa coincide en rel<=6.9e-15 en los 22 casos."},
 {"id": "L7", "severity": "INFORMATIVA",
  "issue": "solo (intercept=True, standardize=False) tiene referencia R; las otras 3 variantes se ejecutan sin referencia."},
 {"id": "L8", "severity": "INFORMATIVA",
  "issue": ("el paso m=0 usa la lambda big 9.9e35 de glmnet; con penalty.factor=0 en columnas casi "
   "colineales el CD puede necesitar muchas pasadas (H/C: 4276). Coste aceptable y convergentes en los 22 casos.")},
]

r["residual_risks"] = [
 "Si una ruta auto futura cablea compute_lambda_max_post_m0, debera fijar standardize e intercept igual que el camino a ajustar (determinan la matriz interna del gradiente).",
 "La equivalencia local de lambda_max NO implica equivalencia de trayectoria (ver L2).",
 "No se afirma equivalencia global con glmnet, maxnet ni ENMevaluate.",
]

r["artifacts_prefix"] = "phase36_5_c22_"
r["artifacts"] = [
 "phase36_5_c22_a_baseline.json","phase36_5_c22_b_diagnosis.json",
 "phase36_5_c22_c_regression22.json","phase36_5_c22_c2_table.py",
 "phase36_5_c22_d_part1.json","phase36_5_c22_d2_noregression.json",
 "phase36_5_c22_d3_regress.json","phase36_5_c22_diff.txt",
 "phase36_5_c22_pre_edit_backup_glmnet_l1_cd.py",
 "phase36_5_c22_lambda_max_correction.json",
]
(O/"phase36_5_c22_lambda_max_correction.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
print("written bytes=", (O/"phase36_5_c22_lambda_max_correction.json").stat().st_size)
print("top keys=", list(r.keys()))
