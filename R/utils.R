#' hdi (internal)
#' @description Highest posterior density interval of a set of draws: the shortest interval that contains
#'   \code{ceiling(prob * n)} of the \code{n} sorted draws (as \code{coda::HPDinterval}). Among intervals of equal
#'   length, the first one is returned. Missing values are dropped.
#' @param y numeric vector, the draws of one parameter
#' @param prob probability mass of the interval (default 0.95)
#' @return a vector with the lower and upper bounds (NA when there are fewer than 3 draws)
#' @noRd
.hdi <- function(y, prob = 0.95) {
    y <- sort.int(as.numeric(y), method = "quick") # sorting also drops NAs
    n <- length(y)
    window <- ceiling(prob * n) - 1 # an interval y[k], ..., y[k + window] contains window + 1 draws
    if (n < 3 || window < 1 || window >= n) return(c(NA_real_, NA_real_))

    # --- shortest interval among the n - window candidates ---
    lower <- y[seq_len(n - window)]
    upper <- y[(window + 1):n]
    k <- which.min(upper - lower)
    return(c(lower[k], upper[k]))
}


#' posterior_mode (internal)
#' @description Marginal posterior mode of a set of draws: the maximum of their kernel density estimate
#'   (stats::density with its default bandwidth), as in Arena and Marsman (2026). Missing values are dropped.
#' @param y numeric vector, the draws of one parameter
#' @return the mode (NA when there are fewer than 2 distinct draws)
#' @noRd
.posterior_mode <- function(y) {
    y <- y[!is.na(y)]
    if (length(unique(y)) < 2) return(NA_real_)
    d <- stats::density(y)
    return(d$x[which.max(d$y)])
}


#' column_labels (internal)
#' @description Labels of the columns of the data used in error messages: the quoted column name, or the column number
#'   when the column has no name.
#' @param data data matrix or data frame
#' @param idx indices of the columns to label
#' @return a character vector with one label for each index
#' @noRd
.column_labels <- function(data, idx) {
    nm <- if (is.null(colnames(data))) character(length(idx)) else colnames(data)[idx]
    return(ifelse(is.na(nm) | !nzchar(nm), paste("column", idx), paste0("'", nm, "'")))
}


#' as_numeric_matrix (internal)
#' @description Converts the data to a matrix and stops when a variable is not numeric (or logical). Data frames are
#'   checked column by column before the conversion, where a single factor or character column would turn the whole
#'   matrix into text.
#' @param data data matrix or data frame, as given by the user
#' @return a numeric or logical matrix
#' @noRd
.as_numeric_matrix <- function(data) {
    is_valid <- function(x) is.numeric(x) || is.logical(x)
    if (is.data.frame(data)) {
        bad <- which(!vapply(data, is_valid, logical(1)))
        if (length(bad)) {
            classes <- vapply(bad, function(j) class(data[[j]])[1], character(1))
            stop("All variables in data must be numeric. Non-numeric column(s): ",
                 paste0(.column_labels(data, bad), " (", classes, ")", collapse = ", "),
                 ". Recode their categories as non-negative integers, following the order of the categories.", call. = FALSE)
        }
    }
    if (!is.matrix(data)) data <- as.matrix(data)
    if (!is_valid(data))
        stop("All variables in data must be numeric, but data is of type ", typeof(data),
             ". Recode the categories as non-negative integers, following the order of the categories.", call. = FALSE)
    return(data)
}


#' check_categories (internal)
#' @description Stops when data has fewer than two variables (the model describes associations between variables), when
#'   no rows are left after the listwise deletion, or when a variable is constant: each variable needs at least two
#'   observed categories (a constant column would abort the R session in the C++ code).
#' @param data numeric data matrix without missing values
#' @return NULL, invisibly
#' @noRd
.check_categories <- function(data) {
    if (ncol(data) < 2)
        stop("data must have at least two variables (columns).", call. = FALSE)
    if (nrow(data) == 0)
        stop("No rows are left in data after removing the rows with missing values.", call. = FALSE)
    constant <- which(apply(data, 2, function(x) min(x) == max(x)))
    if (length(constant))
        stop("Constant column(s) in data: ", paste(.column_labels(data, constant), collapse = ", "),
             ". Each variable needs at least two observed categories after removing the rows with missing values.",
             call. = FALSE)
    return(invisible(NULL))
}


#' cross_products (internal)
#' @description Products x_i x_j of all pairs of variables, one column per pair in lower-triangle order (column-major),
#'   the order of the interaction parameters.
#' @param data numeric data matrix
#' @return a matrix with one row per row of data and P (P - 1) / 2 columns
#' @noRd
.cross_products <- function(data) {
    P <- ncol(data)
    pairs <- which(lower.tri(matrix(0, P, P)), arr.ind = TRUE)
    unname(data[, pairs[, 1], drop = FALSE] * data[, pairs[, 2], drop = FALSE])
}


#' check_mc_draws (internal)
#' @description The model-based GHW covariance needs more simulated observations than free parameters.
#' @param mc_draws number of simulated observations
#' @param n_free number of free parameters
#' @return NULL, invisibly
#' @noRd
.check_mc_draws <- function(mc_draws, n_free) {
    if (!is.numeric(mc_draws) || length(mc_draws) != 1 || is.na(mc_draws) || mc_draws <= n_free)
        stop("control$mc_draws must be a number larger than the number of free parameters (", n_free, ").", call. = FALSE)
    return(invisible(NULL))
}


#' sigma_mb (internal)
#' @description Model-based Godambe-Huber-White (GHW) covariance of the pseudo-likelihood at \code{at}, without the prior.
#'   The expected negative Hessian H and the score covariance J are estimated from \code{mc_draws} response patterns
#'   simulated at \code{at} (\code{mc_gibbs_iter} Gibbs iterations from randomly chosen observed patterns) and scaled to the
#'   n observations. Returns H^-1 J H^-1 over the free parameters. It uses the current random number stream.
#' @param at parameter vector [thresholds, interactions] at which the model is simulated and evaluated
#' @param data data matrix whose first P columns are the responses (categories 0, ..., m-1)
#' @param free_idx indices of the free parameters (all of them, except the absent edges of a constrained fit)
#' @return a symmetric matrix of size length(free_idx)
#' @noRd
.sigma_mb <- function(at, data, n_categories, P, free_idx, mc_draws, mc_gibbs_iter, ncores) {
    n <- nrow(data)
    n_thresholds <- sum(n_categories - 1)

    # --- thresholds [P x (m - 1)] and symmetric interactions [P x P] of the simulating model ---
    thresholds <- matrix(0, P, max(n_categories) - 1)
    position <- 0
    for (p in seq_len(P)) {
        for (h in seq_len(n_categories[p] - 1)) {
            position <- position + 1
            thresholds[p, h] <- at[position]
        }
    }
    interactions <- matrix(0, P, P)
    interactions[lower.tri(interactions)] <- at[-seq_len(n_thresholds)]
    interactions <- interactions + t(interactions)

    # --- simulated response patterns, started at observed ones ---
    start <- data[sample.int(n, mc_draws, replace = TRUE), seq_len(P), drop = FALSE]
    storage.mode(start) <- "integer"
    patterns <- cpp_gibbs_sampler_omrf(mu = thresholds, sigma = interactions, n_categories = n_categories, N = mc_draws,
                                       P = P, iter = mc_gibbs_iter, X_start = start, save_iter = FALSE)$X
    d <- dmrf_deriv(pars = at, data = patterns, P = P, n_categories = n_categories, with_prior = FALSE, ncores = ncores,
                    thresholds_alpha = 0.5, thresholds_beta = 0.5, interactions_location = 0, interactions_scale = 2.5)

    # --- curvature and (centred) score covariance, scaled to the n observations ---
    H <- d$hessian[free_idx, free_idx, drop = FALSE] * n / mc_draws
    mean_score <- as.vector(d$gradient)[free_idx] / mc_draws # its sign is irrelevant below
    J <- (d$FisherInfo[free_idx, free_idx, drop = FALSE] - mc_draws * tcrossprod(mean_score)) * n / mc_draws
    H_inverse <- solve(H)
    V <- H_inverse %*% J %*% H_inverse
    (V + t(V)) / 2
}


#' check_sample_ghw (internal)
#' @description The sample-based GHW covariance is singular when the data have no more unique response patterns than free
#'   parameters.
#' @param data data matrix whose first P columns are the responses
#' @param n_free number of free parameters
#' @return NULL, invisibly
#' @noRd
.check_sample_ghw <- function(data, P, n_free) {
    n_unique <- nrow(unique(data[, seq_len(P), drop = FALSE]))
    if (n_unique <= n_free)
        stop("ghw = \"sample\" needs more unique response patterns than free parameters, but data has ", n_unique,
             " patterns for ", n_free, " parameters. Use ghw = \"model\" (the default).", call. = FALSE)
    return(invisible(NULL))
}


#' core_scales (internal)
#' @description Anchor and rescaling factors of the coordinate-rescaled (CoRe) pseudo-posterior, whose target is the
#'   pseudo-likelihood at eta(beta) = eta_star + A^-1 (beta - eta_star), A = new_scale %*% current_scale, times the prior
#'   on beta. Both factors use the likelihood only. The anchor eta_star is the maximum pseudo-likelihood estimate,
#'   computed without the prior from the pseudo-posterior mode. When it does not exist (optimizer error, non-finite
#'   values or values larger than 20 in absolute value) the pseudo-posterior mode is used instead, with a warning.
#'   Used by dmrfit_bayes() and, for the Savage-Dickey Bayes factors, by dmrfit().
#' @param data data matrix with the responses and the cross-product columns, as passed to cpp_optimize()
#' @param mode pseudo-posterior mode, where the Godambe-Huber-White (GHW) covariance is evaluated
#' @param ghw estimator of the GHW covariance, "model" (simulated at the mode, see .sigma_mb()) or "sample"
#' @param free_idx indices of the free parameters (all of them, except the absent edges of a constrained fit)
#' @param Sigma likelihood-only GHW covariance of the free parameters at the mode, when already computed (ghw, mc_draws
#'   and mc_gibbs_iter are then not used)
#' @return a list with eta_star, anchor ("MPLE" or "pseudo-posterior mode"), current_scale (upper Cholesky factor of the
#'   negative Hessian of the log pseudo-likelihood at eta_star) and new_scale (lower Cholesky factor of the GHW
#'   covariance). eta_star has one value per parameter (zero for absent edges), the factors cover the free parameters.
#' @noRd
.core_scales <- function(data, mode, n_categories, P, ncores, thresholds_alpha, thresholds_beta, interactions_location,
                         interactions_scale, ghw, mc_draws, mc_gibbs_iter, free_idx = seq_along(mode), Sigma = NULL) {
    deriv <- function(pars) {
        dmrf_deriv(pars = pars, data = data, P = P, n_categories = n_categories, with_prior = FALSE, ncores = ncores,
                   thresholds_alpha = thresholds_alpha, thresholds_beta = thresholds_beta,
                   interactions_location = interactions_location, interactions_scale = interactions_scale)
    }

    # --- Anchor: the maximum pseudo-likelihood estimate ---
    optimizer <- list(data = data, parinit = mode, n_categories = n_categories, P = P,
                      f_term = sqrt(.Machine$double.eps), m_term = sqrt(.Machine$double.eps), n_iter_max = 100,
                      rinit = 1.0, rmax = 10.0, with_prior = FALSE, epsilon = 1e-06, ncores = ncores,
                      thresholds_alpha = thresholds_alpha, thresholds_beta = thresholds_beta,
                      interactions_location = interactions_location, interactions_scale = interactions_scale)
    constrained <- length(free_idx) < length(mode)
    if (constrained) optimizer$structure <- as.numeric(seq_along(mode) %in% free_idx)
    eta_star <- suppressWarnings(tryCatch(
        as.vector(do.call(if (constrained) cpp_optimize_with_structure else cpp_optimize, optimizer)$argument),
        error = function(e) NULL))
    anchor <- "MPLE"
    if (is.null(eta_star) || any(!is.finite(eta_star)) || max(abs(eta_star)) > 20) {
        warning("The maximum pseudo-likelihood estimate without the prior does not exist or is unstable for these data ",
                "(for example, when a combination of categories is never observed). The rescaling is anchored at the ",
                "pseudo-posterior mode instead.", call. = FALSE)
        eta_star <- mode
        anchor <- "pseudo-posterior mode"
    }

    # --- Current scale from the curvature at the anchor, new scale from the GHW covariance at the mode ---
    if (is.null(Sigma)) {
        Sigma <- if (ghw == "model") {
            .sigma_mb(at = mode, data = data, n_categories = n_categories, P = P, free_idx = free_idx,
                      mc_draws = mc_draws, mc_gibbs_iter = mc_gibbs_iter, ncores = ncores)
        } else {
            deriv(mode)$HW[free_idx, free_idx, drop = FALSE]
        }
    }
    list(eta_star = eta_star, anchor = anchor,
         current_scale = chol(deriv(eta_star)$hessian[free_idx, free_idx, drop = FALSE]),
         new_scale = t(chol((Sigma + t(Sigma)) / 2)))
}


#' log_prior (internal)
#' @description Log prior density of one or more parameter vectors: beta-prime on the thresholds (on the scale of
#'   exp(mu)) and Cauchy on the interactions, as in the C++ code (log_beta_prime(), log_dcauchy()).
#' @param pars matrix with one parameter vector per column
#' @param threshold logical vector marking the rows of pars that are thresholds (the others are interactions)
#' @return a numeric vector with one value per column of pars
#' @noRd
.log_prior <- function(pars, threshold, thresholds_alpha, thresholds_beta, interactions_location, interactions_scale) {
    mu <- pars[threshold, , drop = FALSE]
    theta <- pars[!threshold, , drop = FALSE]
    colSums(thresholds_alpha * mu + (thresholds_alpha + thresholds_beta) * stats::plogis(-mu, log.p = TRUE) -
                lbeta(thresholds_alpha, thresholds_beta)) +
        colSums(stats::dcauchy(theta, location = interactions_location, scale = interactions_scale, log = TRUE))
}


#' core_laplace (internal)
#' @description Mode and covariance of the Laplace approximation of the CoRe pseudo-posterior of the free parameters,
#'   found by Newton steps (with step halving) from the anchor, where the rescaled pseudo-likelihood has its maximum. The
#'   curvature of the prior is set to zero where the Cauchy log density is convex, so that the precision stays positive
#'   definite. Used as the proposal of the importance sampling step of dmrfit().
#' @param core anchor and rescaling factors, from .core_scales()
#' @return a list with the mode (\code{mean}) and the covariance (\code{covariance}) of the free parameters
#' @noRd
.core_laplace <- function(core, data, n_categories, P, ncores, thresholds_alpha, thresholds_beta, interactions_location,
                          interactions_scale, free_idx, max_iter = 50) {
    threshold <- free_idx <= sum(n_categories - 1)
    A_inverse <- backsolve(core$current_scale, forwardsolve(core$new_scale, diag(length(free_idx))))
    anchor <- core$eta_star[free_idx]

    # log CoRe pseudo-posterior at beta, its gradient and its precision (minus the Hessian)
    evaluate <- function(beta) {
        eta <- core$eta_star
        eta[free_idx] <- anchor + drop(A_inverse %*% (beta - anchor))
        d <- dmrf_deriv(pars = eta, data = data, P = P, n_categories = n_categories, with_prior = FALSE, ncores = ncores,
                        thresholds_alpha = thresholds_alpha, thresholds_beta = thresholds_beta,
                        interactions_location = interactions_location, interactions_scale = interactions_scale)

        # derivatives of the log prior at beta
        z <- beta - interactions_location
        prob <- stats::plogis(beta)
        prior_gradient <- ifelse(threshold, thresholds_alpha - (thresholds_alpha + thresholds_beta) * prob,
                                 -2 * z / (interactions_scale^2 + z^2))
        prior_precision <- ifelse(threshold, (thresholds_alpha + thresholds_beta) * prob * (1 - prob),
                                  pmax(2 * (interactions_scale^2 - z^2) / (interactions_scale^2 + z^2)^2, 0))

        list(value = -d$value + .log_prior(as.matrix(beta), threshold, thresholds_alpha, thresholds_beta,
                                           interactions_location, interactions_scale),
             gradient = prior_gradient - drop(crossprod(A_inverse, as.vector(d$gradient)[free_idx])),
             precision = crossprod(A_inverse, d$hessian[free_idx, free_idx, drop = FALSE] %*% A_inverse) +
                 diag(prior_precision, length(beta)))
    }

    beta <- anchor
    current <- evaluate(beta)
    for (iter in seq_len(max_iter)) {
        step <- drop(solve(current$precision, current$gradient))
        if (sum(step * current$gradient) < 0.01) break # squared Newton decrement: within 0.1 SDs of the mode
        fraction <- 1
        proposed <- NULL
        while (is.null(proposed) && fraction > 0.01) {
            candidate <- tryCatch(evaluate(beta + fraction * step), error = function(e) NULL)
            if (!is.null(candidate) && is.finite(candidate$value) && candidate$value >= current$value) {
                proposed <- candidate
            } else {
                fraction <- fraction / 2
            }
        }
        if (is.null(proposed)) break
        beta <- beta + fraction * step
        current <- proposed
    }
    covariance <- solve(current$precision)
    list(mean = beta, covariance = (covariance + t(covariance)) / 2)
}
