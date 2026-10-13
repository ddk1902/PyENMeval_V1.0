# C20-D: experimentos observables via glmnet instalado (lambda=user, sin recompilar)
# D1: m=0 con alm=big reproduce ajuste libre? D2: path lambda=fix.lam(R) vs Python
suppressPackageStartupMessages(library(glmnet))
ROOT <- "C:/Users/gomez/PyENMeval_V1.0"
O <- file.path(ROOT, ".audit_jsonl"); F <- file.path(ROOT, "tests", "fixtures", "phase36_4")
w17 <- function(a, path) {
  m <- as.matrix(a); v <- sprintf("%.17g", t(m))
  s <- matrix(v, nrow=nrow(m), ncol=ncol(m), byrow=TRUE)
  writeLines(apply(s, 1, paste, collapse=","), con=path)
}
X <- as.matrix(read.csv(file.path(F, "H_mm.csv"), header=FALSE, check.names=FALSE))
y <- as.factor(as.numeric(readLines(file.path(F, "H_p.csv"))))
w <- as.numeric(readLines(file.path(F, "H_w.csv")))
pfB <- as.numeric(readLines(file.path(O, "_c17_H_pf_B.csv")))
big <- 9.9e35
# D1: usuario lambda=big -> solo sobrevive ajuste libre (penalizadas a 0)
fit_big <- glmnet(x=X, y=y, weights=w, family="binomial", alpha=1, standardize=FALSE,
  penalty.factor=pfB, intercept=TRUE, thresh=1e-7, pmin=1e-16, maxit=100000, lambda=big)
w17(t(as.matrix(fit_big$beta)), file.path(O, "phase36_5_c20_HB_big_beta.csv"))
w17(fit_big$a0, file.path(O, "phase36_5_c20_HB_big_a0.csv"))
cat(sprintf("D1 big: K=%d lam=%.17g a0=%.17g beta0=%.17g npasses=%d jerr=%d\n",
  length(fit_big$lambda), fit_big$lambda[1], fit_big$a0[1], fit_big$beta[1,1],
  fit_big$npasses, fit_big$jerr))
# D2: usuario lambda = rejilla R auto exacta (fix.lam ya aplicada) -> reproduce path?
lamR <- as.numeric(readLines(file.path(O, "_c17_R_H_B_auto_lambda.csv")))
fit_exact <- glmnet(x=X, y=y, weights=w, family="binomial", alpha=1, standardize=FALSE,
  penalty.factor=pfB, intercept=TRUE, thresh=1e-7, pmin=1e-16, maxit=100000, lambda=lamR)
w17(t(as.matrix(fit_exact$beta)), file.path(O, "phase36_5_c20_HB_exact_beta.csv"))
w17(fit_exact$a0, file.path(O, "phase36_5_c20_HB_exact_a0.csv"))
cat(sprintf("D2 exact: K=%d lam1=%.17g npasses=%d jerr=%d\n",
  length(fit_exact$lambda), fit_exact$lambda[1], fit_exact$npasses, fit_exact$jerr))
# D3: thresh estricto solo si se puede ejecutar (referencia verificable nueva)
fit_t12 <- glmnet(x=X, y=y, weights=w, family="binomial", alpha=1, standardize=FALSE,
  penalty.factor=pfB, intercept=TRUE, thresh=1e-12, pmin=1e-16, maxit=100000)
w17(fit_t12$lambda, file.path(O, "phase36_5_c20_HB_t12_lambda.csv"))
cat(sprintf("D3 t12: K=%d lam1=%.17g npasses=%d jerr=%d\n",
  length(fit_t12$lambda), fit_t12$lambda[1], fit_t12$npasses, fit_t12$jerr))
cat("C20-D done\n")
