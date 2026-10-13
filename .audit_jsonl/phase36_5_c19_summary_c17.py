 # Phase C19 baseline summary: reproduce C17/C18 comparison before any edit.
import json, hashlib
from pathlib import Path

ROOT = Path("c:/Users/gomez/PyENMeval_V1.0")
O = ROOT / ".audit_jsonl"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()

PROD_FILES = [
    "pyenmeval/_glmnet_l1_cd.py",
    "pyenmeval/maxnet_model.py",
    "pyenmeval/enmevaluate.py",
    "pyenmeval/feature_generation.py",
    "pyenmeval/metrics.py",
    "pyenmeval/data_split.py",
    "pyenmeval/run_kfold.py",
    "pyenmeval/run_jackknife.py",
    "pyenmeval/utils.py",
    "pyenmeval/maxent_wrapper.py",
    "pyenmeval/__init__.py",
]
now = {f: sha256(ROOT / f) for f in PROD_FILES}
c18 = json.loads((O / "phase36_5_c18_lambda_policy_spec.json").read_text(encoding="utf-8"))
after_c18 = c18["production_sha256_after"]
print("production hashes match C18-after:", all(now[k].upper() == v.upper() for k, v in after_c18.items()))

import numpy as np
R = json.loads((O / "_c17_compare.json").read_text(encoding="utf-8"))

baseline = {"datasets": {}}
for ds, d in R["datasets"].items():
    baseline["datasets"][ds] = {"cases": {}}
    for tag, c in d["cases"].items():
        pp = c.get("python_production", {})
        hyp = c.get("hypotheses", {})
        baseline["datasets"][ds]["cases"][tag] = {
            "R_lambda_max": c["R_reference"]["lambda_max_observed"],
            "python_lambda_max": pp.get("sequence_first"),
            "classification": pp.get("classification"),
            "rel_diff_vs_R": pp.get("rel_diff_vs_R_observed"),
            "first_divergence_index": pp.get("first_sequence_divergence_index"),
            "hypotheses": {k: hyp.get(k) for k in ("H_NULL_ALL","H_FREE","H_FREE_GLMNET")},
            "verdicts": hyp.get("verdicts"),
        }

print("")
print("--- Baseline reproduction (C17 comparison) ---")
cls = {}
for ds, d in baseline["datasets"].items():
    first = list(d["cases"])[0]
    print("== " + ds + " (p=" + repr(d["cases"][first]["R_lambda_max"]) + ")")
    for tag, b in d["cases"].items():
        print("    " + tag + ": R=%r py=%r rel=%r cls=%s" % (
            b["R_lambda_max"], b["python_lambda_max"], b["rel_diff_vs_R"], b["classification"]))
        key = b["classification"]
        cls[key] = cls.get(key, 0) + 1
print("")
print("classification counts:", cls)
print("")
print("--- DIVERGENT cases, hypotheses vs R ---")
for ds, d in baseline["datasets"].items():
    for tag, b in d["cases"].items():
        if b["classification"] == "DIVERGENT":
            print(ds, tag, "->", b["hypotheses"])
