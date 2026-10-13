# .audit_jsonl/_c17_r_auto2.R
# C17: R glmnet 4.1.10 AUTOMATIC lambda sequences for the spec-exact cases
# Dpos (all pf positive, non-uniform) and Epos (one pf=0 + non-uniform) on the
# three fixtures (H, C15, SYN). X, y, w are the unchanged original inputs.
# Epos additionally gets a `huge` run (user lambda = 1e12) that extracts
# glmnet's internal free-variable fit for the lambda.max discrimination.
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

run_case <- function(ds, tag, variant, X, y, w, pf, lam_user) {
  p <- ncol(X)
  stopifnot(length(pf) == p)
  args <- list(x = X, y = y, weights = w, family = "binomial", alpha = 1.0,
               standardize = FALSE, penalty.factor = pf, intercept = TRUE,
               thresh = 1e-7, pmin = 1e-16, maxit = 100000,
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
  ynum <- as.numeric(as.character(y))
  pbar <- sum(w * ynum) / sum(w)
  g <- abs(as.numeric(crossprod(X, w * (ynum - pbar))))
  vp_all <- pf * p / sum(pf)
  vp_pos <- if (any(pf > 0)) pf / mean(pf[pf > 0]) else rep(Inf, p)
  cand_all <- g[vp_all > 0] / vp_all[vp_all > 0]
  cand_pos <- g[vp_pos > 0] / vp_pos[vp_pos > 0]
  m <- c(
    paste0("dataset=", ds), paste0("case=", tag), paste0("variant=", variant),
    paste0("r_version=", as.character(R.version.string)),
    paste0("glmnet_version=", as.character(packageVersion("glmnet"))),
    paste0("n=", nrow(X)), paste0("p=", p),
    paste0("n_lambdas=", length(L)),
    "alpha=1", "standardize=FALSE", "intercept=TRUE", "thresh=1e-7",
    "pmin=1e-16", "maxit=100000",
    paste0("lambda_user_supplied=", !is.null(lam_user)),
    paste0("npasses=", fit$npasses), paste0("jerr=", fit$jerr),
    paste0("lambda_first=", format(L[1], digits = 17)),
    paste0("lambda_last=", format(L[length(L)], digits = 17)),
    paste0("pred_lambda_max_null_vp_all=", format(max(cand_all) / sum(w), digits = 17)),
    paste0("pred_lambda_max_null_vp_positive=", format(max(cand_pos) / sum(w), digits = 17)),
    paste0("observed_lambda_max=", format(L[1], digits = 17)),
    paste0("n_zero_pf=", sum(pf == 0)),
    paste0("df_first=", fit$df[1]), paste0("df_last=", fit$df[length(fit$df)]),
    paste0("nnz_first=", sum(B[1, ] != 0)),
    paste0("nnz_last=", sum(B[length(L), ] != 0))
  )
  writeLines(m, con = file.path(O, paste0(base, "meta.txt")))
  cat(paste0(ds, "/", tag, "/", variant, ": p=", p, " K=", length(L),
             " lam1=", format(L[1], digits = 17),
             " npasses=", fit$npasses, " jerr=", fit$jerr, "\n"))
}

cat(paste0("r_version=", as.character(R.version.string), "\n"))
cat(paste0("glmnet_version=", as.character(packageVersion("glmnet")), "\n"))

for (ds in c("H", "C15", "SYN")) {
  d <- load_ds(ds)
  for (tag in c("Dpos", "Epos")) {
    pf <- readpf(ds, tag)
    run_case(ds, tag, "auto", d$X, d$y, d$w, pf, NULL)
    if (tag == "Epos") {
      run_case(ds, tag, "huge", d$X, d$y, d$w, pf, c(1e12))
    }
  }
}
