# Edge selection with spike-and-slab priors (paper code): data preparation, the CoRe ingredients, and a wrapper for
# the pseudo-likelihood, CoRe, exact-likelihood and DMH-MoMS edge-selection samplers (src/paper-pseudo-edge.cpp,
# src/paper-core-edge.cpp, src/paper-exact-edge.cpp, src/paper-dmh-edge.cpp).

#' Prepare data for the edge-selection samplers
#'
#' Removes rows with missing values, checks that the values are non-negative integers (as \code{dmrfit()}) and that no
#' variable is constant, shifts each variable to the categories 0, ..., C - 1 (baseline: its minimum), and collapses
#' the data to its unique response patterns (in order of first occurrence) with their frequencies.
#'
#' @param data matrix or data frame of non-negative integer responses (rows: observations, columns: variables)
#' @return a list with the shifted data, the unique patterns \code{X}, their frequencies \code{freq}, and the number
#'   of categories per variable \code{n_categories}
#' @noRd
.paper_edge_prep <- function(data) {
    data <- as.matrix(data)
    data <- data[!is.na(rowSums(data)), , drop = FALSE]
    if (nrow(data) == 0)
        stop("No rows are left in data after removing the rows with missing values.")
    if (any(data < 0) || any(data != floor(data)))
        stop("All values in data must be non-negative integers.")
    # a constant variable has no threshold parameter and would crash the compiled code
    constant <- which(apply(data, 2, function(x) length(unique(x)) < 2))
    if (length(constant)) {
        nm <- if (is.null(colnames(data))) character(length(constant)) else colnames(data)[constant]
        labels <- ifelse(is.na(nm) | !nzchar(nm), paste("column", constant), nm)
        stop("Constant column(s) in data after removing incomplete rows: ", paste(labels, collapse = ", "),
             ". Remove them before sampling.")
    }
    for (i in seq_len(ncol(data))) data[, i] <- data[, i] - min(data[, i])
    key <- apply(data, 1, paste, collapse = "_")
    first <- !duplicated(key)
    list(data = data,
         X = data[first, , drop = FALSE],
         freq = as.numeric(table(factor(key, levels = key[first]))),
         n_categories = apply(data, 2, max) + 1)
}

#' Data with the cross-product columns used by the optimizer and dmrf_deriv
#'
#' @param data matrix of responses coded 0, ..., C - 1
#' @return \code{data} with the columns 2 x_i x_j appended, in dmrfit's interaction order (column-major lower triangle)
#' @noRd
.paper_crossproducts <- function(data) {
    idx <- which(lower.tri(diag(ncol(data))), arr.ind = TRUE)
    cbind(data, 2.0 * data[, idx[, 1], drop = FALSE] * data[, idx[, 2], drop = FALSE])
}

#' Sufficient statistics of the full likelihood
#'
#' @param data matrix of responses coded 0, ..., C - 1
#' @param n_categories number of categories per variable
#' @return the sufficient statistics of the data in dmrfit's parameter order: the count of each category h > 0 of
#'   each variable, then the sums of x_i x_j over the observations (column-major lower triangle)
#' @noRd
.paper_data_statistics <- function(data, n_categories) {
    P <- ncol(data)
    S_thr <- unlist(lapply(seq_len(P), function(p) vapply(seq_len(n_categories[p] - 1),
                                                           function(h) sum(data[, p] == h), numeric(1))))
    idx <- which(lower.tri(diag(P)), arr.ind = TRUE)
    S_int <- colSums(data[, idx[, 1], drop = FALSE] * data[, idx[, 2], drop = FALSE])
    as.numeric(c(S_thr, S_int))
}

#' All response patterns and the sufficient statistics of the exact likelihood
#'
#' @param data matrix of responses coded 0, ..., C - 1
#' @param n_categories number of categories per variable
#' @return a list with \code{Y}, all response patterns (integer matrix), and \code{S}, the sufficient statistics of
#'   the data (\code{.paper_data_statistics()})
#' @noRd
.paper_exact_statistics <- function(data, n_categories) {
    Y <- as.matrix(expand.grid(lapply(n_categories, function(m) 0:(m - 1))))
    storage.mode(Y) <- "integer"
    dimnames(Y) <- NULL
    list(Y = Y, S = .paper_data_statistics(data, n_categories))
}

#' Anchor and rescaling matrix of the CoRe edge-selection sampler
#'
#' The anchor \code{eta_star} is the maximum pseudo-likelihood estimate of the full model, without the prior. The
#' rescaling matrix is \code{A = Gamma L'}, with \code{L L' = -H} (\code{H} the Hessian of the log pseudo-likelihood at
#' \code{eta_star}) and \code{Gamma Gamma' = V}, so that the adjusted pseudo-likelihood
#' \code{l_PL(eta_star + A^{-1} (beta - eta_star))} has its maximum at \code{eta_star} with curvature \code{V^{-1}}. All
#' quantities are likelihood-only: the prior of the edge-selection model is placed on \code{beta}, so a pseudo-posterior
#' mode as anchor would count the prior twice. When the estimate without the prior does not exist (non-finite or
#' larger than 20 in absolute value), the anchor falls back to the pseudo-posterior mode with a warning.
#'
#' The model-based \code{V} is evaluated once, by default at \code{eta_mode}, the pseudo-posterior mode of the full
#' model, which lies where the posterior mass is. The anchor and \code{H} stay at \code{eta_star}.
#'
#' @param data matrix of responses coded 0, ..., C - 1 (as returned by \code{.paper_edge_prep()})
#' @param n_categories number of categories per variable
#' @param scale target covariance \code{V}: \code{"godambe_mc"} (default) the expected Godambe covariance
#'   \code{Hbar^{-1} J Hbar^{-1}} of the pseudo-likelihood estimator under the fitted model, with \code{Hbar} and the
#'   centered \code{J} from one simulation of \code{mc_draws} observations (\code{godambe_gibbs_iter} Gibbs iterations from
#'   resampled observed rows). \code{"ghw"}: the data-based Godambe-Huber-White covariance. \code{"mch"}: the inverse
#'   Fisher information of the full likelihood, by Monte Carlo (\code{mc_draws} observations, \code{mc_gibbs_iter}
#'   Gibbs iterations), without the prior curvature
#' @param v_at point at which the model-based \code{V} is evaluated (\code{"godambe_mc"}, \code{"mch"}). Default
#'   \code{NULL}: the pseudo-posterior mode \code{eta_mode} of the full model (beta-prime thresholds, Cauchy(0, 2.5)
#'   interactions). A vector fixes the point, e.g. the true parameter in a simulation study (oracle \code{V}).
#' @param seed seed of the Monte Carlo simulation
#' @param rescaling shape of the rescaling matrix. \code{"dense"} (default): \code{A = Gamma L'} as above, so that the
#'   adjusted pseudo-likelihood has curvature \code{V^{-1}}. \code{"diagonal"}: \code{A = D^{-1}} with diagonal
#'   \code{D} and \code{D_k = sqrt((H^{-1})_kk / V_kk)}, so that each parameter has the variance \code{V_kk} and the
#'   correlations of the pseudo-likelihood are kept
#' @return a list with \code{eta_star}, \code{eta_mode} (the pseudo-posterior mode of the full model), \code{A},
#'   \code{Ainv}, \code{H} (the negative Hessian), \code{V}, the scale, the rescaling, \code{anchor}
#'   (\code{"pseudo-likelihood"}, or \code{"pseudo-posterior"} after the fallback) and \code{v_at} (the point of
#'   \code{V})
#' @noRd
paper_edge_ingredients <- function(data, n_categories, scale = c("godambe_mc", "ghw", "mch"), parinit = NULL,
                                   mc_draws = 1e5, mc_gibbs_iter = 5, godambe_gibbs_iter = 5, v_at = NULL, seed = 1,
                                   rescaling = c("dense", "diagonal")) {
    scale <- match.arg(scale)
    rescaling <- match.arg(rescaling)
    P <- ncol(data)
    n_thr <- sum(n_categories - 1)
    n_pars <- n_thr + P * (P - 1) / 2
    if (is.null(parinit)) parinit <- rep(0, n_pars)
    data_cp <- .paper_crossproducts(data)

    # --- anchor: maximum pseudo-likelihood estimate of the full model, without the prior ---
    # Only the pseudo-likelihood is rescaled and the prior acts on beta, so the anchor must be likelihood-only: a
    # pseudo-posterior mode would count the prior twice. The pseudo-posterior mode is the starting value of the
    # optimization and the fallback when the estimate without the prior does not exist (e.g. sparse categories)
    pm_fit <- function(start, with_prior) {
        suppressWarnings(tryCatch(
            as.vector(cpp_optimize(data = data_cp, parinit = start, n_categories = n_categories, P = P,
                                   f_term = sqrt(.Machine$double.eps), m_term = sqrt(.Machine$double.eps),
                                   n_iter_max = 100, rinit = 1.0, rmax = 10.0, with_prior = with_prior, epsilon = 1e-06,
                                   ncores = 1, thresholds_alpha = 0.5, thresholds_beta = 0.5,
                                   interactions_location = 0.0, interactions_scale = 2.5)$argument),
            error = function(e) NULL))
    }
    eta_mode <- pm_fit(parinit, TRUE)
    if (is.null(eta_mode) || any(!is.finite(eta_mode)))
        stop("The pseudo-posterior mode was not found from parinit: pass a better parinit (e.g. the mode stored with ",
             "the simulated data set).")
    eta_star <- pm_fit(eta_mode, FALSE)
    anchor <- "pseudo-likelihood"
    if (is.null(eta_star) || any(!is.finite(eta_star)) || max(abs(eta_star)) > 20) {
        warning("The maximum pseudo-likelihood estimate without the prior does not exist: the anchor is the ",
                "pseudo-posterior mode, which counts the prior twice.")
        eta_star <- eta_mode
        anchor <- "pseudo-posterior"
    }

    # --- negative Hessian of the log pseudo-likelihood at the anchor (likelihood only) ---
    d <- dmrf_deriv(pars = eta_star, data = data_cp, P = P, n_categories = n_categories, with_prior = FALSE,
                    ncores = 1, thresholds_alpha = 0.5, thresholds_beta = 0.5,
                    interactions_location = 0.0, interactions_scale = 2.5)
    H <- d$hessian

    # --- target covariance V at a point (model-based scales) ---
    model_V <- function(at) {
        set.seed(seed)
        if (scale == "godambe_mc") {
            n <- nrow(data)
            mu <- matrix(0, P, max(n_categories) - 1)
            pos <- 0
            for (p in seq_len(P)) for (h in seq_len(n_categories[p] - 1)) { pos <- pos + 1; mu[p, h] <- at[pos] }
            sigma <- matrix(0, P, P)
            sigma[lower.tri(sigma)] <- at[-seq_len(n_thr)]
            sigma <- sigma + t(sigma)
            start <- data[sample.int(n, mc_draws, replace = TRUE), , drop = FALSE] # warm start at observed rows
            storage.mode(start) <- "integer"
            Xs <- cpp_gibbs_sampler_omrf(mu = mu, sigma = sigma, n_categories = n_categories, N = mc_draws, P = P,
                                         iter = godambe_gibbs_iter, X_start = start, save_iter = FALSE)$X
            ds <- dmrf_deriv(pars = at, data = .paper_crossproducts(Xs), P = P, n_categories = n_categories,
                             with_prior = FALSE, ncores = 1, thresholds_alpha = 0.5, thresholds_beta = 0.5,
                             interactions_location = 0.0, interactions_scale = 2.5)
            H_bar <- ds$hessian * n / mc_draws
            g_bar <- ds$gradient / mc_draws # mean score (its sign is irrelevant below)
            J <- (ds$FisherInfo - mc_draws * tcrossprod(g_bar)) * n / mc_draws # centered outer product of the score
            H_bar_inv <- solve(H_bar)
            V <- H_bar_inv %*% J %*% H_bar_inv
        } else {
            H_mc <- cpp_compute_mc_hessian(data = data, pars = at, n_categories = n_categories, L = mc_draws,
                                           sampler_n_iter = mc_gibbs_iter, thresholds_alpha = 0.5,
                                           thresholds_beta = 0.5, interactions_location = 0.0,
                                           interactions_scale = 2.5)
            # cpp_compute_mc_hessian adds the log-prior curvature on the diagonal: remove it (likelihood only)
            thr <- at[seq_len(n_thr)]
            s <- stats::plogis(thr)
            int <- at[-seq_len(n_thr)]
            prior_d2 <- c(-(0.5 + 0.5) * s * (1 - s), 2 * (int^2 - 2.5^2) / (2.5^2 + int^2)^2)
            V <- solve(-(H_mc - diag(prior_d2)))
        }
        (V + t(V)) / 2
    }

    # the model-based V is evaluated once, at the pseudo-posterior mode (the sample-based V is at the anchor)
    if (scale == "ghw") {
        if (!is.null(v_at)) stop("v_at applies only to the model-based scales.")
        V <- (d$HW + t(d$HW)) / 2
        at <- eta_star
    } else {
        at <- if (is.null(v_at)) eta_mode else v_at
        V <- model_V(at)
    }
    if (rescaling == "dense") {
        A <- t(chol(V)) %*% chol(H)
        Ainv <- solve(A)
    } else {
        D <- sqrt(diag(solve(H)) / diag(V))
        A <- diag(1 / D)
        Ainv <- diag(D)
    }
    list(eta_star = eta_star, eta_mode = eta_mode, A = A, Ainv = Ainv, H = H, V = V, scale = scale,
         rescaling = rescaling, anchor = anchor, v_at = at)
}

#' Spike-and-slab edge selection with the pseudo-likelihood, CoRe, exact-likelihood or DMH-MoMS sampler
#'
#' @param data matrix or data frame of integer responses
#' @param method \code{"core"} (CoRe sampler), \code{"pseudo"} (pseudo-likelihood sampler), \code{"exact"}
#'   (exact likelihood, normalizing constant by enumerating all response patterns, at most \code{max_states}
#'   patterns) or \code{"dmh"} (DMH-MoMS: full likelihood, ratio of normalizing constants estimated from auxiliary
#'   draws as in dmrfit's DMH sampler)
#' @param nsim number of kept iterations. \code{burnin}: burn-in iterations (phases 1-3, edge selection from
#'   \code{burnin / 2}). \code{adaptive_stage}: iterations of phase 1. \code{thin}: thinning
#' @param edge_prior \code{"beta-bernoulli"} (\code{beta_alpha}, \code{beta_beta}) or \code{"bernoulli"}
#'   (\code{inclusion_prob})
#' @param slab \code{"cauchy"} or \code{"normal"}, with scale \code{slab_scale}
#' @param threshold_prior \code{"betaprime"} or \code{"normal"} (\code{threshold_mean}, \code{threshold_sd})
#' @param ingredients output of \code{paper_edge_ingredients()} (computed with \code{scale} and \code{rescaling} if
#'   \code{NULL})
#' @param pars initial parameters (default: the pseudo-posterior mode \code{eta_mode} for all samplers, for CoRe as the
#'   starting value of \code{beta}, which is anchored at \code{eta_star})
#' @param max_states largest number of response patterns for \code{method = "exact"} (default 2^20, i.e. 10
#'   variables with 4 categories)
#' @param dmh_c for \code{method = "dmh"}, the number of auxiliary draws per observation: \code{L = dmh_c * n}.
#'   \code{dmh_L}: the number of auxiliary draws, which overrides \code{dmh_c}. \code{dmh_gibbs_iter}: the number of
#'   Gibbs iterations per auxiliary draw
#' @param seed seed of the sampler
#' @param rescaling for \code{method = "core"}, the shape of the rescaling matrix, \code{"dense"} (default) or
#'   \code{"diagonal"}, see \code{paper_edge_ingredients()}. With \code{ingredients} given, it must match theirs
#' @return the sampler output with the draws (iterations by rows), the inclusion probabilities (\code{inclusion},
#'   frequency of presence, and \code{inclusion_rb}, Rao-Blackwellized) and the edge indicators \code{gamma}
#' @noRd
paper_edge_sampler <- function(data, method = c("core", "pseudo", "exact", "dmh"), nsim = 2000, burnin = 5000, adaptive_stage = 500,
                               thin = 1, sigma2 = 0.1, edge_prior = c("beta-bernoulli", "bernoulli"),
                               beta_alpha = 1, beta_beta = 1, inclusion_prob = 0.5,
                               slab = c("cauchy", "normal"), slab_scale = 2.5,
                               threshold_prior = c("betaprime", "normal"), threshold_mean = NULL, threshold_sd = 1,
                               scale = c("godambe_mc", "ghw", "mch"), ingredients = NULL, pars = NULL,
                               use_likelihood = TRUE, max_states = 2^20, dmh_c = 50, dmh_L = NULL, dmh_gibbs_iter = 5,
                               seed = NULL, progress = TRUE, rescaling = c("dense", "diagonal")) {
    # with ingredients given, their rescaling is used: an explicit argument that differs from it is an error
    if (method[1] == "core" && !is.null(ingredients) && !missing(rescaling)) {
        used <- if (is.null(ingredients$rescaling)) "dense" else ingredients$rescaling
        if (match.arg(rescaling) != used)
            stop("rescaling = \"", match.arg(rescaling), "\" does not match the ingredients, which are \"", used, "\".")
    }
    method <- match.arg(method)
    rescaling <- match.arg(rescaling)
    edge_prior <- match.arg(edge_prior)
    slab <- match.arg(slab)
    threshold_prior <- match.arg(threshold_prior)
    scale <- match.arg(scale)
    d <- .paper_edge_prep(data)
    P <- ncol(d$X)
    if (P < 2) stop("edge selection needs at least 2 variables.")
    n_thr <- sum(d$n_categories - 1)
    n_int <- P * (P - 1) / 2
    if (method == "exact" && prod(as.numeric(d$n_categories)) > max_states)
        stop("method = \"exact\" enumerates ", prod(as.numeric(d$n_categories)), " response patterns, more than max_states.")
    if (is.null(ingredients)) {
        # the full-likelihood samplers need only the starting values. "ghw" avoids the Monte Carlo simulation
        ingredients <- paper_edge_ingredients(d$data, d$n_categories,
                                              scale = if (method %in% c("exact", "dmh")) "ghw" else scale,
                                              rescaling = rescaling)
    }
    # starting values: the pseudo-posterior mode for all samplers (CoRe: starting value of beta, anchored at eta_star). It
    # is closer to the mode of each target than the likelihood-only anchor and keeps the starting values of the pseudo,
    # exact and DMH samplers unchanged
    if (is.null(pars)) pars <- if (is.null(ingredients$eta_mode)) ingredients$eta_star else ingredients$eta_mode
    if (!is.null(seed)) set.seed(seed)
    args <- list(X = d$X, freq = d$freq, n_categories = d$n_categories, pars = pars, nsim = nsim, burnin = burnin,
                 adaptive_stage_n_iter = adaptive_stage, thin = thin, sigma2 = sigma2,
                 edge_prior = edge_prior, inclusion_prob = inclusion_prob, beta_alpha = beta_alpha,
                 beta_beta = beta_beta, slab = slab, interactions_location = 0, interactions_scale = slab_scale,
                 threshold_prior = threshold_prior, thresholds_alpha = 0.5, thresholds_beta = 0.5,
                 threshold_mean = threshold_mean, threshold_sd = threshold_sd,
                 use_likelihood = use_likelihood, progress = progress)
    out <- if (method == "core") {
        do.call(cpp_core_edge_sampler, c(args, list(eta_star = ingredients$eta_star, Ainv = ingredients$Ainv)))
    } else if (method == "pseudo") {
        do.call(cpp_pseudo_edge_sampler, args)
    } else if (method == "exact") {
        ex <- .paper_exact_statistics(d$data, d$n_categories)
        args$freq <- NULL
        do.call(cpp_exact_edge_sampler, c(args, list(Y = ex$Y, S = ex$S, n = nrow(d$data))))
    } else {
        L <- if (is.null(dmh_L)) ceiling(dmh_c * nrow(d$data)) else dmh_L
        do.call(cpp_dmh_edge_sampler, c(args, list(S = .paper_data_statistics(d$data, d$n_categories), data = d$data,
                                                   n = nrow(d$data), L = L, inner_sampler_n_iter = dmh_gibbs_iter)))
    }
    colnames(out$edge_counts) <- c("add_try", "add_acc", "del_try", "del_acc", "within_try", "within_acc")
    gamma <- out$draws[, n_thr + seq_len(n_int), drop = FALSE] != 0
    out$inclusion <- colMeans(gamma)
    out$inclusion_rb <- as.vector(out$inclusion_rb)
    out$gamma <- gamma
    out$method <- method
    out$n_thresholds <- n_thr
    out$n_categories <- d$n_categories
    out
}
