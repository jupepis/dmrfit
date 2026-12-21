# Tests for dmrfit(): input checks, the point estimates, constrained estimation and the Savage-Dickey Bayes factors
# computed by sampling importance resampling.

data(rads2, package = "dmrfit")
X <- rads2[, c("D3", "D6", "D7", "D8")]

# --- input checks
expect_error(dmrfit(X, savage_dickey = TRUE), "requires with_prior = TRUE")
expect_error(dmrfit(-as.matrix(X)), "non-negative integers")
expect_error(dmrfit(as.matrix(X) + 0.5), "non-negative integers")
expect_error(dmrfit(X, parinit = rep(0, 3)), "Length of parinit")
expect_error(dmrfit(X, structure = diag(3)), "square matrix")
S_asym <- matrix(1, 4, 4); S_asym[1, 2] <- 0
expect_error(dmrfit(X, structure = S_asym), "symmetric")
expect_error(dmrfit(X, structure = matrix(2, 4, 4)), "only 0s and 1s")
# constant columns stop with an error that names them (or numbers them when they have no name)
X_const <- cbind(as.matrix(X), C1 = 1L, C2 = 0L)
expect_error(dmrfit(X_const), "Constant column\\(s\\) in data: 'C1', 'C2'\\.")
expect_error(dmrfit(unname(X_const)), "Constant column\\(s\\) in data: column 5, column 6\\.")
expect_error(dmrfit(as.data.frame(X_const)), "Constant column\\(s\\) in data: 'C1', 'C2'\\.")
# a column that becomes constant after the listwise deletion of the rows with NAs
X_na <- cbind(as.matrix(X), C1 = c(2L, rep(1L, nrow(X) - 1L)))
X_na[1, 1] <- NA
expect_error(dmrfit(X_na), "Constant column\\(s\\) in data: 'C1'\\.")
expect_error(dmrfit(X_na[1, , drop = FALSE]), "No rows are left")
# factor and character variables
X_text <- as.data.frame(X)
X_text$D6 <- factor(X_text$D6)
X_text$D8 <- as.character(X_text$D8)
expect_error(dmrfit(X_text), "Non-numeric column\\(s\\): 'D6' \\(factor\\), 'D8' \\(character\\)\\.")
expect_error(dmrfit(matrix(as.character(as.matrix(X)), nrow(X))), "data is of type character")
# logical variables are accepted as binary data
expect_inherits(dmrfit(as.matrix(X) > 1), "dmrfit")
expect_inherits(dmrfit(as.data.frame(as.matrix(X) > 1)), "dmrfit")

# --- point estimates: named vector, thresholds first, then the interactions in lower-triangle order
fit <- dmrfit(X, with_prior = TRUE)
expect_inherits(fit, "dmrfit")
expect_equal(length(fit$argument), 12 + 6)
expect_equal(names(fit$argument)[c(1, 13, 18)], c("mu[1,1]", "theta[2,1]", "theta[4,3]"))
expect_true(all(is.finite(fit$argument)))
# data coded from 1 (as in rads2) and from 0 give the same fit (the baseline category is the minimum)
expect_equal(as.vector(dmrfit(as.matrix(X) - 1L, with_prior = TRUE)$argument), as.vector(fit$argument))

# --- parallel computation (OpenMP): two cores give the same estimates, Hessian and GHW covariance as one
fit_1 <- dmrfit(X, with_prior = TRUE, ncores = 1)
fit_2 <- dmrfit(X, with_prior = TRUE, ncores = 2)
expect_identical(fit_2$argument, fit_1$argument)
expect_identical(fit_2$utils, fit_1$utils)

# --- constrained estimation: absent edges stay at zero
S <- matrix(1, 4, 4); diag(S) <- 0; S[1, 2] <- S[2, 1] <- 0
fit_s <- dmrfit(X, structure = S)
expect_equal(unname(fit_s$argument["theta[2,1]"]), 0)
# Savage-Dickey Bayes factors only for the free interactions
fit_s_sd <- dmrfit(X, structure = S, with_prior = TRUE, savage_dickey = TRUE, M = 500)
expect_equal(names(fit_s_sd$savage_dickey$bf_01), setdiff(names(fit_s$argument)[-(1:12)], "theta[2,1]"))
expect_stdout(print(summary(fit_s_sd)), "constrained")

# --- constrained fit: the GHW covariance comes from the free parameters only, zero for the absent edges
free <- c(rep(TRUE, 12), S[lower.tri(S)] == 1)
fit_s_model <- dmrfit(X, structure = S)
expect_equal(fit_s_model$ghw, "model")
expect_true(all(fit_s_model$utils$HW[!free, ] == 0) && all(fit_s_model$utils$HW[, !free] == 0))
expect_true(all(diag(fit_s_model$utils$HW)[free] > 0))
fit_s <- dmrfit(X, structure = S, ghw = "sample")
Hf_inv <- solve(fit_s$utils$hessian[free, free])
expect_equal(fit_s$utils$HW[free, free], Hf_inv %*% fit_s$utils$FisherInfo[free, free] %*% Hf_inv)
expect_true(all(fit_s$utils$HW[!free, ] == 0) && all(fit_s$utils$HW[, !free] == 0))
# with every edge present, the constrained construction gives the GHW covariance of the unconstrained fit (with and without
# the prior)
S_all <- matrix(1, 4, 4); diag(S_all) <- 0
for (pr in c(FALSE, TRUE)) {
    for (g in c("model", "sample")) {
        expect_equal(dmrfit(X, structure = S_all, with_prior = pr, ghw = g)$utils$HW,
                     dmrfit(X, with_prior = pr, ghw = g)$utils$HW, tolerance = 1e-4, info = paste(g, pr))
    }
}

# --- ghw: model-based (simulated, default) or sample-based GHW covariance
fit_sample <- dmrfit(X, ghw = "sample")
expect_equal(fit_sample$ghw, "sample")
H_inv <- solve(fit_sample$utils$hessian)
expect_equal(fit_sample$utils$HW, H_inv %*% fit_sample$utils$FisherInfo %*% H_inv)
fit_model <- dmrfit(X)
expect_equal(fit_model$ghw, "model")
expect_equal(fit_model$argument, fit_sample$argument) # only the covariance differs
# with many observations and few variables the two estimators are close
ratio <- sqrt(diag(fit_model$utils$HW) / diag(fit_sample$utils$HW))
expect_true(abs(median(ratio) - 1) < 0.15)
# the simulation is reproducible through seed, and the caller's random state is left untouched
set.seed(11)
before <- .Random.seed
expect_identical(dmrfit(X, seed = 7)$utils$HW, dmrfit(X, seed = 7)$utils$HW)
expect_false(identical(dmrfit(X, seed = 7)$utils$HW, dmrfit(X, seed = 8)$utils$HW))
expect_identical(.Random.seed, before)
expect_error(dmrfit(X, ghw = "hessian"), "should be")
expect_error(dmrfit(X, control = list(dmh_aux = 1)), "Unknown 'control' settings: dmh_aux")
expect_stdout(print(summary(fit_model)), "model-based Godambe-Huber-White")
expect_stdout(print(summary(fit_sample)), "sample-based Godambe-Huber-White")

# --- no more unique response patterns than free parameters: ghw = "sample" stops, the default still gives standard errors
X_few <- as.matrix(X)[!duplicated(X), ][1:15, ]
expect_error(dmrfit(X_few, with_prior = TRUE, ghw = "sample"), "15 patterns for 18 parameters")
expect_warning(fit_few <- dmrfit(X_few, with_prior = TRUE), "small relative")
expect_true(all(is.finite(diag(fit_few$utils$HW))) && all(diag(fit_few$utils$HW) > 0))
# with every edge present, the constrained trust-region steps are those of the unconstrained fit
expect_identical(dmrfit(X, structure = S_all)$argument, dmrfit(X)$argument)

# --- constrained fits whose start gave a NaN trust-region step (exact zero eigenvalues of the absent edges in the masked
# Hessian), and returned NULL
for (s in c(1, 22, 30)) {
    set.seed(s); P <- sample(4:8, 1)
    X_s <- matrix(rbinom(300 * P, 1, 0.4), 300, P)
    A <- matrix(rbinom(P * P, 1, 0.4), P, P); A[upper.tri(A, TRUE)] <- 0; A <- A + t(A)
    fit_ns <- dmrfit(X_s, structure = A)
    expect_false(is.null(fit_ns))
    # the gradient vanishes on the free parameters, and the absent edges stay at zero
    free_ns <- c(rep(TRUE, P), A[lower.tri(A)] == 1)
    expect_true(max(abs(fit_ns$utils$gradient[free_ns])) < 1e-4)
    expect_true(all(fit_ns$argument[!free_ns] == 0))
}
set.seed(1)
X_s <- matrix(rbinom(800, 1, 0.4), 100, 8)
A <- matrix(0, 8, 8); A[2, 1] <- A[1, 2] <- 1
expect_false(is.null(dmrfit(X_s, structure = A)))

# --- profile likelihood-ratio intervals: the adjusted profile statistic equals the chi-square quantile at both bounds
fit_lrt <- dmrfit(X, with_prior = TRUE, lrt_intervals = TRUE, level = 0.9)
li <- fit_lrt$lrt_intervals
expect_equal(rownames(li), names(fit_lrt$argument))
expect_equal(li$C, diag(solve(fit_lrt$utils$hessian)) / diag(fit_lrt$utils$HW))
expect_true(all(li$lower < li$estimate & li$estimate < li$upper))
Xs <- cbind(as.matrix(X) - 1, 2 * t(apply(as.matrix(X) - 1, 1, function(x) { M <- x %*% t(x); M[lower.tri(M)] })))
profile_nll <- function(k, value) {
    dmrfit:::cpp_optimize_profile(data = Xs, parinit = fit_lrt$argument, which_parconstr = k - 1, parconstr = value,
                                  n_categories = rep(4, 4), P = 4, f_term = sqrt(.Machine$double.eps),
                                  m_term = sqrt(.Machine$double.eps), n_iter_max = 100, rinit = 1, rmax = 10,
                                  with_prior = TRUE, epsilon = 1e-6, ncores = 1L, thresholds_alpha = 0.5,
                                  thresholds_beta = 0.5, interactions_location = 0, interactions_scale = 2.5)$utils$value
}
stat <- function(k, value) li$C[k] * 2 * (profile_nll(k, value) - fit_lrt$utils$value)
for (k in c(1, 12, 13, 18)) {
    expect_equal(c(stat(k, li$lower[k]), stat(k, li$upper[k])), rep(qchisq(0.9, 1), 2), tolerance = 1e-3)
}
# the profile fixes theta_k and optimizes the other parameters: their gradient is close to zero
prof <- dmrfit:::cpp_optimize_profile(data = Xs, parinit = fit_lrt$argument, which_parconstr = 12, parconstr = li$upper[13],
                                      n_categories = rep(4, 4), P = 4, f_term = sqrt(.Machine$double.eps),
                                      m_term = sqrt(.Machine$double.eps), n_iter_max = 100, rinit = 1, rmax = 10,
                                      with_prior = TRUE, epsilon = 1e-6, ncores = 1L, thresholds_alpha = 0.5,
                                      thresholds_beta = 0.5, interactions_location = 0, interactions_scale = 2.5)
expect_equal(prof$argument[13], li$upper[13])
expect_true(max(abs(prof$utils$gradient[-13])) < 1)
# a subset of parameters by name
expect_equal(rownames(dmrfit(X, lrt_intervals = c("theta[2,1]", "mu[1,1]"))$lrt_intervals), c("theta[2,1]", "mu[1,1]"))
expect_error(dmrfit(X, lrt_intervals = "theta[9,1]"), "unknown parameter")
expect_true(is.null(dmrfit(X)$lrt_intervals))
# fewer than 10 observations per free parameter: a warning suggests the likelihood-ratio intervals
expect_warning(dmrfit(X[1:100, ]), "lrt_intervals = TRUE")
expect_silent(dmrfit(X[1:100, ], lrt_intervals = "theta[2,1]"))
expect_silent(dmrfit(X))
# constrained fit: intervals for the free parameters only
expect_equal(rownames(dmrfit(X, structure = S, lrt_intervals = TRUE)$lrt_intervals), names(fit_s$argument)[free])
expect_error(dmrfit(X, lrt_intervals = NA), "TRUE, FALSE or a vector")
expect_error(dmrfit(X, level = 1), "between 0 and 1")

# --- confint(): stored likelihood-ratio intervals, or Wald intervals from the GHW covariance
expect_equal(unname(confint(fit_lrt, level = 0.9)), unname(as.matrix(li[, c("lower", "upper")])))
expect_equal(colnames(confint(fit_lrt, level = 0.9)), c("5 %", "95 %"))
wald <- confint(fit_lrt, parm = "theta[2,1]", method = "wald")  # at the level of the fit, 0.9
expect_equal(unname(wald[1, ]), unname(fit_lrt$argument["theta[2,1]"] + c(-1, 1) * qnorm(0.95) * sqrt(fit_lrt$utils$HW[13, 13])))
expect_equal(rownames(confint(fit_lrt, parm = c(1, 13), level = 0.9)), names(fit_lrt$argument)[c(1, 13)])
expect_equal(confint(fit_lrt), confint(fit_lrt, level = 0.9))  # default: the level of the fit
expect_error(confint(fit_lrt, level = 0.95), "computed at level 0.9")
# summary(): Wald and likelihood-ratio intervals next to each other, at the level of the fit
sm <- summary(fit_lrt)
expect_equal(sm$level, 0.9)
expect_equal(colnames(sm$intervals), c("Wald lower", "Wald upper", "LRT lower", "LRT upper"))
expect_equal(unname(sm$intervals[, 3:4]), unname(as.matrix(li[, c("lower", "upper")])))
expect_equal(unname(sm$intervals[, 1:2]), unname(confint(fit_lrt, method = "wald")))
expect_equal(colnames(summary(dmrfit(X))$intervals), c("Wald lower", "Wald upper"))
expect_stdout(print(sm), "Intervals \\(90%\\)")
expect_error(confint(dmrfit(X)), "lrt_intervals = TRUE")
expect_error(confint(fit_lrt, parm = "theta[9,1]", level = 0.9), "unknown parameter")
expect_error(confint(fit_s, parm = "theta[2,1]", method = "wald"), "absent edges")

# --- Savage-Dickey Bayes factors
set.seed(10)
before <- .Random.seed
fit_sd <- dmrfit(X, with_prior = TRUE, savage_dickey = TRUE, M = 500, oversampling = 10)
# the caller's random state is left untouched
expect_identical(.Random.seed, before)
sd <- fit_sd$savage_dickey
expect_equal(length(sd$bf_01), 6L)
expect_true(all(sd$bf_01 > 0))
expect_equal(sd$pr_null, sd$bf_01 / (1 + sd$bf_01))
expect_true(is.logical(sd$zero_beyond_draws))
# the density at zero is a kernel estimate, or a normal approximation when few resampled draws lie near zero
expect_true(all(sd$density_at_zero %in% c("kernel", "normal")))
expect_true(all(sd$density_at_zero[sd$zero_beyond_draws] == "normal"))
# the importance sample is not degenerate
expect_true(sd$ess > 500 && sd$ess <= sd$n_proposals)
# the same seed gives the same Bayes factors
expect_identical(dmrfit(X, with_prior = TRUE, savage_dickey = TRUE, M = 500, oversampling = 10)$savage_dickey$bf_01, sd$bf_01)

# --- print and summary
expect_stdout(print(fit_sd))
expect_stdout(print(summary(fit_sd)), "Savage-Dickey")

# --- the Savage-Dickey Bayes factors come from the CoRe posterior of dmrfit_bayes(): same anchor, and close Bayes factors
# (three items and few observations, so that zero lies within the draws)
X_small <- X[1:60, 1:3]
quiet_bsir <- function(...) suppressWarnings(dmrfit(X_small, with_prior = TRUE, savage_dickey = TRUE, ...)) # small sample warning
fit_bsir <- quiet_bsir(M = 2000)
fit_mcmc <- suppressWarnings(dmrfit_bayes(X_small, nsim = 10000, burnin = 1000, progress = FALSE))
expect_equal(fit_bsir$anchor, "MPLE")
expect_true(max(abs(log(fit_bsir$savage_dickey$bf_01) - log(fit_mcmc$savage_dickey$bf_01))) < 0.4)
expect_true(fit_bsir$savage_dickey$ess > 2000) # out of 20000 proposal draws: the proposal is close to the target
# ghw = "sample" and a constrained fit with every edge present
fit_bsir_sample <- quiet_bsir(ghw = "sample")
expect_true(all(is.finite(fit_bsir_sample$savage_dickey$bf_01)))
S_all <- matrix(1, 3, 3); diag(S_all) <- 0
fit_bsir_s <- quiet_bsir(structure = S_all, M = 2000)
expect_equal(log(fit_bsir_s$savage_dickey$bf_01), log(fit_bsir$savage_dickey$bf_01), tolerance = 0.05)

# without a maximum pseudo-likelihood estimate the rescaling is anchored at the pseudo-posterior mode, with a warning
A <- as.integer(X$D3 > 1)
X_sep <- cbind(A = A, B = A * as.integer(X$D6 > 1), C = as.integer(X$D7 > 1))
warned <- character(0)
fit_sep <- withCallingHandlers(dmrfit(X_sep, with_prior = TRUE, savage_dickey = TRUE), warning = function(w) {
    warned <<- c(warned, conditionMessage(w))
    invokeRestart("muffleWarning")
})
expect_true(any(grepl("does not exist or is unstable", warned)))
expect_equal(fit_sep$anchor, "pseudo-posterior mode")
expect_true(all(is.finite(fit_sep$savage_dickey$bf_01[c("theta[3,1]", "theta[3,2]")])))

# --- two variables: one interaction, also with a prior, Bayes factor and lrt intervals
two <- dmrfit(X[, 1:2], with_prior = TRUE, savage_dickey = TRUE, lrt_intervals = TRUE)
expect_equal(names(two$argument), c(paste0("mu[1,", 1:3, "]"), paste0("mu[2,", 1:3, "]"), "theta[2,1]"))
expect_true(all(is.finite(two$argument)) && all(diag(two$utils$HW) > 0))
expect_equal(length(two$savage_dickey$bf_01), 1L)
expect_stdout(print(summary(two)))
expect_equal(dim(confint(two)), c(7L, 2L))
# the estimates of two binary variables are those of the logistic regression of one on the other
B <- (as.matrix(X[, 1:2]) > 1) * 1L
logistic <- glm(B[, 1] ~ B[, 2], family = binomial)
expect_equal(unname(dmrfit(B)$argument["theta[2,1]"]), unname(coef(logistic)[2]), tolerance = 1e-4)

# --- one variable and too few simulated observations stop with a clear message
expect_error(dmrfit(X[, 1, drop = FALSE]), "at least two variables")
expect_error(dmrfit(X, control = list(mc_draws = 5)), "larger than the number of free parameters \\(18\\)")
expect_inherits(dmrfit(X, control = list(mc_draws = 5), ghw = "sample"), "dmrfit") # not used

