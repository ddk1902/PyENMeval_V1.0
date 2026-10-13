# C21-Q thresh mas estricto (1e-10): original vs instrumentada = nuevas referencias experimentales
import subprocess, json, os
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
RSCRIPT = r"C:/Program Files/R/R-4.4.2/bin/x64/Rscript.exe"

RUN = r'''
suppressPackageStartupMessages(library(glmnet))
ROOT <- "C:/Users/gomez/PyENMeval_V1.0"
O <- file.path(ROOT, ".audit_jsonl"); F <- file.path(ROOT, "tests", "fixtures", "phase36_4")
w17 <- function(a, path) { m <- as.matrix(a); v <- sprintf("%.17g", t(m))
  s <- matrix(v, nrow=nrow(m), ncol=ncol(m), byrow=TRUE)
  writeLines(apply(s, 1, paste, collapse=","), con=path) }
load_ds <- function(ds) {
  if (ds=="H") list(X=as.matrix(read.csv(file.path(F,"H_mm.csv"),header=FALSE,check.names=FALSE)),
    y=as.factor(as.numeric(readLines(file.path(F,"H_p.csv")))),
    w=as.numeric(readLines(file.path(F,"H_w.csv"))))
  else list(X=as.matrix(read.csv(file.path(O,"_c15_X.csv"),header=FALSE,check.names=FALSE)),
    y=as.factor(as.numeric(readLines(file.path(O,"_c15_y.csv")))),
    w=as.numeric(readLines(file.path(O,"_c15_w.csv")))) }
thr <- as.numeric(Sys.getenv("C21_THRESH"))
tag <- Sys.getenv("C21_TAG", "c21")
for (cs in list(c("H","B"), c("H","C"), c("C15","E"))) {
  ds <- cs[1]; tg <- cs[2]; d <- load_ds(ds)
  pf <- as.numeric(readLines(file.path(O, paste0("_c17_",ds,"_pf_",tg,".csv"))))
  tr <- file.path(O, paste0("phase36_5_c21_trace_",ds,tg,"_",tag,".txt"))
  Sys.setenv(GLMNET_C21_TRACE=tr); if (file.exists(tr)) file.remove(tr)
  fit <- glmnet(x=d$X, y=d$y, weights=d$w, family="binomial", alpha=1, standardize=FALSE,
    penalty.factor=pf, intercept=TRUE, thresh=thr, pmin=1e-16, maxit=100000)
  w17(fit$lambda, file.path(O, paste0("phase36_5_c21_",ds,tg,"_",tag,"_lambda.csv")))
  w17(t(as.matrix(fit$beta)), file.path(O, paste0("phase36_5_c21_",ds,tg,"_",tag,"_beta.csv")))
  w17(fit$a0, file.path(O, paste0("phase36_5_c21_",ds,tg,"_",tag,"_a0.csv")))
  cat(sprintf("%s/%s thr=%g lam1=%.17g K=%d npasses=%d jerr=%d\n", ds, tg, thr,
    fit$lambda[1], length(fit$lambda), fit$npasses, fit$jerr))
}
cat("done\n")
'''
(O/"phase36_5_c21_q_run.R").write_text(RUN, encoding="utf-8")

def run(env_extra, tag):
    env = dict(os.environ); env.update(env_extra); env["C21_TAG"] = tag
    r = subprocess.run([RSCRIPT, str(O/"phase36_5_c21_q_run.R")], capture_output=True,
                       text=True, timeout=2400, env=env)
    (O/f"phase36_5_c21_run_{tag}.log").write_text("RC=%d\nOUT:\n%s\nERR:\n%s" % (r.returncode, r.stdout, r.stderr), encoding="utf-8")
    return r

base = {k: v for k, v in os.environ.items() if k != "R_LIBS"}
base["C21_THRESH"] = "1e-10"
r1 = run(base, "orig_t10")
print("orig_t10 RC=", r1.returncode); print((r1.stdout or "")[-900:])
r2 = run({**base, "R_LIBS": str(O/"phase36_5_c21_Rlib") + ";C:/Users/gomez/AppData/Local/R/win-library/4.4;C:/Program Files/R/R-4.4.2/library"}, "inst_t10")
print("inst_t10 RC=", r2.returncode); print((r2.stdout or "")[-900:])

comp = {}
for ds, tg in [("H", "B"), ("H", "C"), ("C15", "E")]:
    def L(tag):
        return (np.atleast_1d(np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_{tag}_lambda.csv"), delimiter=",")),
                np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_{tag}_beta.csv"), delimiter=",", ndmin=2),
                np.atleast_1d(np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_{tag}_a0.csv"), delimiter=",")))
    lo, bo, ao = L("orig_t10"); li, bi, ai = L("inst_t10")
    l7, _, _ = L("orig")
    comp[f"{ds}/{tg}"] = {
        "K_t10_orig": int(lo.size), "K_t10_inst": int(li.size),
        "lambda_bitwise": bool(np.array_equal(lo, li)),
        "beta_bitwise": bool(np.array_equal(bo, bi)),
        "a0_bitwise": bool(np.array_equal(ao, ai)),
        "maxdiff_lambda": float(np.max(np.abs(lo-li))),
        "maxdiff_beta": float(np.max(np.abs(bo-bi))),
        "maxdiff_a0": float(np.max(np.abs(ao-ai))),
        "lam1_t10": float(lo[0]), "lam1_t1e7": float(l7[0]),
        "lam1_rel_t10_vs_t1e7": abs(float(lo[0])-float(l7[0]))/abs(float(l7[0])),
        "K_t1e7": int(l7.size),
        "trace_lines_inst_t10": len((O/f"phase36_5_c21_trace_{ds}{tg}_inst_t10.txt").read_text().splitlines())
            if (O/f"phase36_5_c21_trace_{ds}{tg}_inst_t10.txt").exists() else 0,
    }
(O/"phase36_5_c21_thresh10_compare_raw.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
print(json.dumps(comp, indent=1))
