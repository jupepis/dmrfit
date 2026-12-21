# Tests for dmrfit_bayes(): argument checks, every sampler, the stored output, the
# Savage-Dickey Bayes factors and the effective sample sizes. Short chains on three items keep the tests fast.

data(rads2, package = "dmrfit")
X <- rads2[, c("D3", "D6", "D7")]
quiet_fit <- function(...) suppressWarnings(dmrfit_bayes(X, nsim = 600, burnin = 300, progress = FALSE, ...))

# --- argument checks
expect_error(dmrfit_bayes(X, method = "pseudo"))
expect_error(dmrfit_bayes(X, method = "adacore"), "was removed in dmrfit 0.2.0")
expect_error(dmrfit_bayes(X, scale = "ghw"), "'scale' was removed in dmrfit 0.2.0")
expect_error(dmrfit_bayes(X, control = list(rm_iter = 5)), "Unknown 'control' settings: rm_iter")
expect_error(dmrfit_bayes(X, control = list(foo = 1)), "Unknown 'control' settings: foo")
expect_error(dmrfit_bayes(as.matrix(X) + 0.5), "non-negative integers")
expect_error(dmrfit_bayes(cbind(as.matrix(X), C1 = 1L)), "Constant column\\(s\\) in data: 'C1'\\.")
expect_error(dmrfit_bayes(unname(cbind(as.matrix(X), 1L, 0L))), "Constant column\\(s\\) in data: column 4, column 5\\.")
X_na <- cbind(as.matrix(X), C1 = c(2L, rep(1L, nrow(X) - 1L)))
X_na[1, 1] <- NA
expect_error(dmrfit_bayes(X_na), "Constant column\\(s\\) in data: 'C1'\\.")
expect_error(dmrfit_bayes(X_na[1, , drop = FALSE]), "No rows are left")
X_text <- as.data.frame(X)
X_text$D6 <- factor(X_text$D6)
expect_error(dmrfit_bayes(X_text), "Non-numeric column\\(s\\): 'D6' \\(factor\\)\\.")
expect_error(dmrfit_bayes(matrix(as.character(as.matrix(X)), nrow(X))), "data is of type character")
expect_error(dmrfit_bayes(X, parinit = rep(0, 3)), "Length of parinit")
expect_error(dmrfit_bayes(rads2[, 1:12], method = "exact"), "control\\$max_states")
expect_warning(dmrfit_bayes(X, sigma2 = 2, nsim = 50, burnin = 50, progress = FALSE), "greater than 1.0")

# --- every method runs and returns finite draws (parameters by rows)
fits <- list(core = quiet_fit(), exact = quiet_fit(method = "exact"),
             dmh = quiet_fit(method = "dmh", control = list(dmh_aux = 300)))
for (k in names(fits)) {
    f <- fits[[k]]
    expect_inherits(f, "dmrfit_bayes", info = k)
    expect_equal(dim(f$draws), c(9L + 3L, 600L), info = k)
    expect_true(all(is.finite(f$draws)), info = k)
    expect_equal(rownames(f$draws)[10], "theta[2,1]", info = k)
}
expect_equal(fits$core$method, "core")
expect_equal(fits$core$anchor, "MPLE")
expect_null(fits$exact$anchor)

# --- ghw: model-based (default) or sample-based target covariance, only used by method = "core"
expect_equal(fits$core$ghw, "model")
expect_null(fits$exact$ghw)
fit_sample <- quiet_fit(ghw = "sample")
expect_equal(fit_sample$ghw, "sample")
expect_false(identical(fit_sample$draws, fits$core$draws))
expect_stdout(print(fit_sample), "sample-based Godambe-Huber-White")
expect_stdout(print(summary(fits$core)), "model-based Godambe-Huber-White")
expect_warning(dmrfit_bayes(X, method = "exact", ghw = "sample", nsim = 50, burnin = 50, progress = FALSE), "'ghw' is only used")
X_few <- as.matrix(X)[!duplicated(X), ][1:10, ]
expect_error(dmrfit_bayes(X_few, ghw = "sample"), "Use ghw = \\\"model\\\"")
expect_inherits(suppressWarnings(dmrfit_bayes(X_few, nsim = 50, burnin = 50, progress = FALSE)), "dmrfit_bayes")

# --- no maximum pseudo-likelihood estimate (B = 1 only when A = 1): anchor at the pseudo-posterior mode, with a warning
A <- as.integer(X$D3 > 1)
X_sep <- cbind(A = A, B = A * as.integer(X$D6 > 1), C = as.integer(X$D7 > 1))
expect_warning(dmrfit_bayes(X_sep, nsim = 50, progress = FALSE), "does not exist or is unstable")
fit_sep <- suppressWarnings(dmrfit_bayes(X_sep, nsim = 50, progress = FALSE))
expect_equal(fit_sep$anchor, "pseudo-posterior mode")

# --- the progress bar (written to the error stream) is shown by default and not with progress = FALSE
bar_with <- capture.output(invisible(suppressWarnings(dmrfit_bayes(X, nsim = 600, burnin = 300))), type = "message")
bar_without <- capture.output(invisible(suppressWarnings(dmrfit_bayes(X, nsim = 600, burnin = 300, progress = FALSE))), type = "message")
expect_true(any(grepl("%", bar_with)))
expect_equal(length(bar_without), 0L)

# --- very short chains: a warning, not an error, when the effective sample size cannot be computed or is small
warnings_of <- function(expr) {
    messages <- character(0)
    withCallingHandlers(expr, warning = function(w) {
        messages <<- c(messages, conditionMessage(w))
        invokeRestart("muffleWarning")
    })
    messages
}
short <- warnings_of(dmrfit_bayes(X, nsim = 20, burnin = 10, progress = FALSE, control = list(adaptive_stage = 10)))
expect_true(any(grepl("Savage-Dickey", short)))
# chain lengths: burnin below the recommended number and an acceptance rate far from the target each give a warning
expect_true(any(grepl("smaller than the 1000 iterations recommended for 12 parameters", short)))
expect_true(any(grepl("acceptance rate after burn-in", short)))
# the defaults give neither, with 5000 draws and max(1000, 15 * number of parameters) burn-in iterations
defaults <- warnings_of(fit_default <- dmrfit_bayes(X, progress = FALSE))
expect_false(any(grepl("burnin|acceptance rate", defaults)))
expect_equal(ncol(fit_default$draws), 5000L)
expect_equal(fit_default$burnin, 1000)
fit_12 <- suppressWarnings(dmrfit_bayes(rads2[, 1:12], nsim = 100, progress = FALSE))
expect_equal(fit_12$burnin, 15 * length(fit_12$argument))

# --- the posterior targeted by the fit is stated by print() and summary()
expect_stdout(print(fits$exact), "full-likelihood posterior")
expect_stdout(print(summary(fits$core)), "coordinate-rescaled pseudo-posterior")
# labels of the methods and scales not run above
expect_true(grepl("double Metropolis-Hastings", dmrfit:::.method_label("dmh", "ghw")))
expect_true(grepl("adapted during burn-in", dmrfit:::.method_label("adacore", "ghw")))
expect_true(grepl("Robbins-Monro", dmrfit:::.method_label("core", "rm")))
expect_true(grepl("Godambe-Huber-White covariance", dmrfit:::.method_label(NULL, NULL)))

# --- Savage-Dickey Bayes factors and effective sample sizes
sd <- fits$core$savage_dickey
expect_equal(length(sd$bf_01), 3L)
expect_true(all(sd$bf_01 > 0))
expect_true(all(sd$density_at_zero %in% c("kernel", "normal")))
expect_true(all(sd$density_at_zero[sd$zero_beyond_draws] == "normal"))
# density at zero: kernel estimate when many draws lie near zero, normal approximation in the tail of the draws
set.seed(1)
x_bulk <- rnorm(5000, 0.1, 0.2)
d_bulk <- dmrfit:::.log_density_at_zero(x_bulk, ess = 5000)
expect_equal(d_bulk$method, "kernel")
expect_equal(d_bulk$log_density, dnorm(0, 0.1, 0.2, log = TRUE), tolerance = 0.05)
x_tail <- rnorm(5000, 0.2, 0.06)
d_tail <- dmrfit:::.log_density_at_zero(x_tail, ess = 500)
expect_equal(d_tail$method, "normal")
expect_equal(d_tail$log_density, dnorm(0, mean(x_tail), sd(x_tail), log = TRUE))
expect_equal(dmrfit:::.log_density_at_zero(x_tail + 1, ess = 500)$method, "normal") # zero beyond all draws
expect_equal(length(sd$ess), 12L)
expect_true(all(sd$ess > 0))
expect_true(is.finite(fits$core$mess))
# too few batches of floor(sqrt(nsim)) draws for the number of parameters: no multivariate effective sample size
expect_true(is.na(suppressWarnings(dmrfit_bayes(rads2[, 1:6], nsim = 100, burnin = 100, progress = FALSE))$mess))

# --- the same seed gives the same draws; the caller's random state is left untouched
set.seed(20)
before <- .Random.seed
f1 <- quiet_fit(seed = 7)
expect_identical(.Random.seed, before)
expect_identical(quiet_fit(seed = 7)$draws, f1$draws)
expect_false(identical(quiet_fit(seed = 8)$draws, f1$draws))

# --- confint(): highest posterior density intervals of the draws
ci <- confint(fits$core, parm = c("mu[1,1]", "theta[2,1]"), level = 0.9)
expect_equal(unname(ci[2, ]), dmrfit:::.hdi(fits$core$draws["theta[2,1]", ], 0.9))
expect_equal(nrow(confint(fits$core)), nrow(fits$core$draws))

# --- two variables, with every method, and the plots
two <- list(core = suppressWarnings(dmrfit_bayes(X[, 1:2], nsim = 600, progress = FALSE)),
            exact = suppressWarnings(dmrfit_bayes(X[, 1:2], method = "exact", nsim = 600, progress = FALSE)),
            dmh = suppressWarnings(dmrfit_bayes(X[, 1:2], method = "dmh", nsim = 100, control = list(dmh_aux = 300),
                                                progress = FALSE)))
for (k in names(two)) {
    expect_equal(nrow(two[[k]]$draws), 7L, info = k)
    expect_equal(length(two[[k]]$savage_dickey$bf_01), 1L, info = k)
}
pdf(NULL)
for (type in c("network", "bf", "trace", "density", "intervals", "centrality")) {
    expect_silent(plot(two$core, type = type), info = type)
}
dev.off()

# --- one variable and too few simulated observations stop with a clear message
expect_error(dmrfit_bayes(X[, 1, drop = FALSE]), "at least two variables")
expect_error(dmrfit_bayes(X, control = list(mc_draws = 12)), "larger than the number of free parameters \\(12\\)")

