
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
