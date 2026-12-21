# Agreement checks: sample-based results against dmrfit 0.1.1, model-based against sample-based standard errors, and the
# CoRe posterior against the exact posterior.

data(rads2, package = "dmrfit")
X <- rads2[, c("D3", "D6", "D7")]

# --- ghw = "sample" gives the estimates and standard errors of dmrfit 0.1.1
reference <- list(
    "FALSE" = list(
        estimate = c(-0.80529860, -1.58563884, -4.01779124, -1.29865910, -2.71802492, -4.88096105, -0.75632467, -1.84509319,
                     -4.63491497, 0.35637513, 0.54003777, 0.37115344),
        se = c(0.09610419, 0.14273840, 0.27231797, 0.09867533, 0.18962511, 0.32878662, 0.09460924, 0.15910815, 0.29873209,
               0.04788974, 0.05384746, 0.04938490)),
    "TRUE" = list(
        estimate = c(-0.79482376, -1.56138014, -3.96797677, -1.28475851, -2.68541922, -4.82121860, -0.74500705, -1.81726759,
                     -4.57776881, 0.35173153, 0.53393592, 0.36613917),
        se = c(0.09592967, 0.14134550, 0.26844827, 0.09814521, 0.18705630, 0.32352127, 0.09438620, 0.15729868, 0.29425654,
               0.04736334, 0.05315830, 0.04883797)))
for (prior in c(FALSE, TRUE)) {
    fit <- dmrfit(X, with_prior = prior, ghw = "sample")
    ref <- reference[[as.character(prior)]]
    expect_equal(as.vector(fit$argument), ref$estimate, tolerance = 1e-6, info = prior)
    expect_equal(unname(sqrt(diag(fit$utils$HW))), ref$se, tolerance = 1e-6, info = prior)
}

# --- data from a chain network with different numbers of categories
simulate_chain <- function(n, n_categories, seed) {
    set.seed(seed)
    P <- length(n_categories)
    thresholds <- matrix(0, P, max(n_categories) - 1)
    for (p in seq_len(P)) thresholds[p, seq_len(n_categories[p] - 1)] <- -0.3 * seq_len(n_categories[p] - 1)
    interactions <- matrix(0, P, P)
    for (i in seq_len(P - 1)) interactions[i, i + 1] <- interactions[i + 1, i] <- 0.6 / (max(n_categories) - 1)
    dmrfit:::cpp_gibbs_sampler_omrf(mu = thresholds, sigma = interactions, n_categories = n_categories, N = n, P = P,
                                    iter = 100, X_start = NULL, save_iter = FALSE)$X
}

# --- with many observations the model-based and the sample-based standard errors agree, also in a constrained fit
Y <- simulate_chain(5000, c(2, 3, 4, 2), seed = 1)
S <- matrix(0, 4, 4)
for (i in 1:3) S[i, i + 1] <- S[i + 1, i] <- 1
for (structure in list(NULL, S)) {
    model <- dmrfit(Y, structure = structure)
    sample <- dmrfit(Y, structure = structure, ghw = "sample")
    free <- diag(sample$utils$HW) > 0
    expect_true(all(abs(sqrt(diag(model$utils$HW)[free] / diag(sample$utils$HW)[free]) - 1) < 0.05))
}

# --- CoRe approximates the exact posterior (mixed numbers of categories)
Z <- simulate_chain(500, c(2, 3, 4), seed = 3)
core <- suppressWarnings(dmrfit_bayes(Z, progress = FALSE))
exact <- suppressWarnings(dmrfit_bayes(Z, method = "exact", progress = FALSE))
sd_exact <- apply(exact$draws, 1, sd)
expect_true(abs(median(apply(core$draws, 1, sd) / sd_exact) - 1) < 0.1)
expect_true(max(abs(rowMeans(core$draws) - rowMeans(exact$draws)) / sd_exact) < 0.3)

# --- an empty network (no free interaction) runs, with no Bayes factor
empty <- dmrfit(X, structure = matrix(0, 3, 3), with_prior = TRUE, savage_dickey = TRUE)
expect_equal(unname(empty$argument[10:12]), c(0, 0, 0))
expect_equal(length(empty$savage_dickey$bf_01), 0L)
