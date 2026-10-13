# .audit_jsonl/_c17_r_auto.R
# C17 step 2: R glmnet 4.1.10 AUTOMATIC lambda sequences for cases A-E on the
# three fixtures (H, C15, SYN), plus the discriminating variants.
#
# Discriminating variants:
#   auto      : default call, no user lambda  -> lambda.max = fit$lambda[1]
#   t12       : thresh = 1e-12 instead of 1e-7 (convergence-tolerance test)
#   a05       : alpha = 0.5 instead of 1 (alpha-divisor test)
#   inf       : penalty.factor[0] = Inf instead of 0 (exclusion test)
#   huge      : user lambda = 1e12, extracts glmnet's internal free-variable fit
#   dropfree  : the pf=0 column(s) removed from X entirely (SYN control)
#
# Every run also records the null-model lambda.max candidates computed in R
# (vp over ALL entries vs vp over POSITIVE entries only) so the normalisation
# convention can be discriminated without assuming it.
#
# Run with:  C:/Program Files/R/R-4.4.2/bin/x64/Rscript.exe
suppressPackageStartupMessages(library(glmnet))

ROOT <- "C:/Users/gomez/PyENMeval_V1.0"
O <- file.path(ROOT, ".audit_jsonl")
F <- file.path(ROOT, "tests", "fixtures", "phase36_4")

w17 <- function(a, path) {
  m <- as.matrix(a)
  v <- sprintf("%.17g", t(m))
  s <- matrix(v, nrow = nrow(m), ncol = ncol(m), byrow = TRUE)
  writeLines(apply(s, 1, paste, collapse = ","), con = path)
}

load_ds <- function(ds) {
  if (ds == "H") {
    list(X = as.matrix(read.csv(file.path(F, "H_mm.csv"), header = FALSE,
                                check.names = FALSE)),
         y = as.factor(as.numeric(readLines(file.path(F, "H_p.csv")))),
         w = as.numeric(readLines(file.path(F, "H_w.csv"))))
  } else if (ds == "C15") {
    list(X = as.matrix(read.csv(file.path(O, "_c15_X.csv"), header = FALSE,
                                check.names = FALSE)),
         y = as.factor(as.numeric(readLines(file.path(O, "_c15_y.csv")))),
         w = as.numeric(readLines(file.path(O, "_c15_w.csv"))))
  } else {
    list(X = as.matrix(read.csv(file.path(O, "_c17_SYN_X.csv"), header = FALSE,
                                check.names = FALSE)),
         y = as.factor(as.numeric(readLines(file.path(O, "_c17_SYN_y.csv")))),
         w = as.numeric(readLines(file.path(O, "_c17_SYN_w.csv"))))
  }
}

readpf <- function(ds, tag) {
  as.numeric(readLines(file.path(O, paste0("_c17_", ds, "_pf_", tag, ".csv"))))
}

cat(paste0("r_version=", as.character(R.version.string), "\n"))
cat(paste0("glmnet_version=", as.character(packageVersion("glmnet")), "\n"))

run_case <- function(ds, tag, variant, X, y, w, pf, alpha, thresh, lam_user) {
  p <- ncol(X)
  stopifnot(length(pf) == p)
  args <- list(x = X, y = y, weights = w, family = "binomial", alpha = alpha,
               standardize = FALSE, penalty.factor = pf, intercept = TRUE,
               thresh = thresh, pmin = 1e-16, maxit = 100000,
               lower.limits = rep(-Inf, p), upper.limits = rep(Inf, p))
  if (!is.null(lam_user)) args$lambda <- lam_user
  fit <- do.call(glmnet, args)
  L <- as.numeric(fit$lambda)
  base <- paste0("_c17_R_", ds, "_", tag, "_", variant, "_")
  for (suf in c("lambda.csv", "beta.csv", "a0.csv", "meta.txt")) {
    pth <- file.path(O, paste0(base, suf))
    if (file.exists(pth)) stop("REFUSING TO OVERWRITE existing artifact: ", pth)
  }
  B <- t(as.matrix(fit$beta))
  stopifnot(nrow(B) == length(L), ncol(B) == p)
  a0 <- as.numeric(fit$a0)
  w17(L, file.path(O, paste0(base, "lambda.csv")))
  w17(B, file.path(O, paste0(base, "beta.csv")))
  w17(a0, file.path(O, paste0(base, "a0.csv")))
  # null-model candidates for lambda.max (computed in R, both conventions)
  ynum <- as.numeric(as.character(y))
  pbar <- sum(w * ynum) / sum(w)
  g <- abs(as.numeric(crossprod(X, w * (ynum - pbar))))
  vp_all <- pf * p / sum(pf)
  vp_pos <- if (any(pf > 0)) pf / mean(pf[pf > 0]) else rep(Inf, p)
  cand_all <- g[vp_all > 0] / vp_all[vp_all > 0]
  cand_pos <- g[vp_pos > 0] / vp_pos[vp_pos > 0]
  lmax_null_all <- max(cand_all) / sum(w)
  lmax_null_pos <- max(cand_pos) / sum(w)
  lmax_null_all_n <- max(cand_all) / nrow(X)
  m <- c(
    paste0("dataset=", ds), paste0("case=", tag), paste0("variant=", variant),
    paste0("r_version=", as.character(R.version.string)),
    paste0("glmnet_version=", as.character(packageVersion("glmnet"))),
    paste0("n=", nrow(X)), paste0("p=", p),
    paste0("n_lambdas=", length(L)),
    paste0("alpha=", alpha), paste0("standardize=FALSE"),
    paste0("intercept=TRUE"), paste0("thresh=", thresh),
    "pmin=1e-16", "maxit=100000",
    paste0("lambda_user_supplied=", !is.null(lam_user)),
    paste0("npasses=", fit$npasses), paste0("jerr=", fit$jerr),
    paste0("lambda_first=", format(L[1], digits = 17)),
    paste0("lambda_last=", format(L[length(L)], digits = 17)),
    paste0("ratio_last_over_first=", format(L[length(L)] / L[1], digits = 17)),
    paste0("min_consecutive_ratio=",
           format(min(diff(L) / L[-1]), digits = 17)),
    paste0("max_consecutive_ratio=",
           format(max(diff(L) / L[-1]), digits = 17)),
    paste0("lambda_monotone_nonincreasing=", all(diff(L) <= 0)),
    paste0("n_zero_pf=", sum(pf == 0)),
    paste0("zero_pf_indices=", paste(which(pf == 0) - 1, collapse = ";")),
    paste0("sum_pf=", format(sum(pf), digits = 17)),
    paste0("mean_pf_all=", format(mean(pf), digits = 17)),
    paste0("mean_pf_positive=", format(mean(pf[pf > 0]), digits = 17)),
    paste0("null_grad_max=", format(max(g), digits = 17)),
    paste0("null_grad_argmax_index=", which.max(g) - 1),
    paste0("sum_w=", format(sum(w), digits = 17)),
    paste0("pred_lambda_max_null_vp_all=", format(lmax_null_all, digits = 17)),
    paste0("pred_lambda_max_null_vp_positive=",
           format(lmax_null_pos, digits = 17)),
    paste0("pred_lambda_max_null_vp_all_over_n=",
           format(lmax_null_all_n, digits = 17)),
    paste0("observed_lambda_max=", format(L[1], digits = 17)),
    paste0("observed_over_pred_vp_all=",
           format(L[1] / lmax_null_all, digits = 17)),
    paste0("observed_over_pred_vp_positive=",
           format(L[1] / lmax_null_pos, digits = 17)),
    paste0("df_first=", fit$df[1]),
    paste0("df_last=", fit$df[length(fit$df)]),
    paste0("a0_first=", format(a0[1], digits = 17)),
    paste0("nnz_first=", sum(B[1, ] != 0)),
    paste0("nnz_last=", sum(B[length(L), ] != 0))
  )
  writeLines(m, con = file.path(O, paste0(base, "meta.txt")))
  msg <- paste0(ds, "/", tag, "/", variant, ": p=", p, " K=", length(L),
                " lam1=", format(L[1], digits = 17),
                " ratio_last=", format(L[length(L)] / L[1], digits = 10),
                " npasses=", fit$npasses, " jerr=", fit$jerr,
                " pred_null_vp_all=", format(lmax_null_all, digits = 10),
                " pred_null_vp_pos=", format(lmax_null_pos, digits = 10))
  cat(msg, "\n", sep = "")
  invisible(fit)
}


## ---------------------------------------------------------------- main matrix
for (ds in c("H", "C15", "SYN")) {
  d <- load_ds(ds)
  tags <- if (ds == "SYN") c("A", "B", "C", "D", "E", "E2") else
    c("A", "B", "C", "D", "E")
  for (tg in tags) {
    run_case(ds, tg, "auto", d$X, d$y, d$w, readpf(ds, tg), 1, 1e-7, NULL)
  }
}

## ------------------------------------------------- discriminating variants
# (1) convergence tolerance: does lambda.max move when thresh is tightened?
d <- load_ds("SYN")
for (tg in c("A", "B", "C", "E", "E2")) {
  run_case("SYN", tg, "t12", d$X, d$y, d$w, readpf("SYN", tg), 1, 1e-12, NULL)
}
run_case("H", "B", "t12", load_ds("H")$X, load_ds("H")$y, load_ds("H")$w,
         readpf("H", "B"), 1, 1e-12, NULL)
run_case("C15", "B", "t12", load_ds("C15")$X, load_ds("C15")$y,
         load_ds("C15")$w, readpf("C15", "B"), 1, 1e-12, NULL)

# (2) alpha divisor
for (ds in c("SYN", "H")) {
  dd <- load_ds(ds)
  run_case(ds, "A", "a05", dd$X, dd$y, dd$w, readpf(ds, "A"), 0.5, 1e-7, NULL)
  run_case(ds, "B", "a05", dd$X, dd$y, dd$w, readpf(ds, "B"), 0.5, 1e-7, NULL)
}

# (3) pf = Inf (exclusion) instead of 0, on the SYN fixture
d <- load_ds("SYN")
pf_inf1 <- readpf("SYN", "B"); pf_inf1[1] <- Inf
run_case("SYN", "B", "inf", d$X, d$y, d$w, pf_inf1, 1, 1e-7, NULL)
pf_inf2 <- readpf("SYN", "C"); pf_inf2[1:2] <- Inf
run_case("SYN", "C", "inf", d$X, d$y, d$w, pf_inf2, 1, 1e-7, NULL)
# exclude= argument must give the same answer as pf=Inf
pf_chk <- readpf("SYN", "B"); pf_chk[1] <- Inf
fit_inf <- glmnet(x = d$X, y = d$y, weights = d$w, family = "binomial",
                  alpha = 1, standardize = FALSE, penalty.factor = pf_chk,
                  intercept = TRUE, thresh = 1e-7, pmin = 1e-16, maxit = 100000)
fit_exc <- glmnet(x = d$X, y = d$y, weights = d$w, family = "binomial",
                  alpha = 1, standardize = FALSE, exclude = 1, intercept = TRUE,
                  thresh = 1e-7, pmin = 1e-16, maxit = 100000)
cat(paste0("SYN/inf_vs_exclude: lam1_inf=",
           format(fit_inf$lambda[1], digits = 17),
           " lam1_exclude=", format(fit_exc$lambda[1], digits = 17),
           " lambda_identical=", isTRUE(all.equal(fit_inf$lambda, fit_exc$lambda)),
           " beta_identical=",
           isTRUE(all.equal(as.matrix(fit_inf$beta), as.matrix(fit_exc$beta))),
           "\n"))

# (4) huge user lambda: all penalized coords shrink to 0, so the returned
#     model IS glmnet's internal free-variable fit
for (ds in c("H", "C15", "SYN")) {
  dd <- load_ds(ds)
  for (tg in if (ds == "SYN") c("B", "C", "E", "E2") else c("B", "C")) {
    run_case(ds, tg, "huge", dd$X, dd$y, dd$w, readpf(ds, tg), 1, 1e-7, 1e12)
  }
}

# (5) SYN control: drop the pf=0 column(s) from X entirely
d <- load_ds("SYN")
run_case("SYN", "B", "dropfree", d$X[, -1, drop = FALSE], d$y, d$w,
         readpf("SYN", "B")[-1], 1, 1e-7, NULL)
run_case("SYN", "C", "dropfree", d$X[, -c(1, 2), drop = FALSE], d$y, d$w,
         readpf("SYN", "C")[-c(1, 2)], 1, 1e-7, NULL)

cat("C17 R auto-grid references complete.\n")

