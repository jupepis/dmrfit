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
#' @description Stops when no rows are left after the listwise deletion, or when a variable is constant: each variable
#'   needs at least two observed categories (a constant column would abort the R session in the C++ code).
#' @param data numeric data matrix without missing values
#' @return NULL, invisibly
#' @noRd
.check_categories <- function(data) {
    if (nrow(data) == 0)
        stop("No rows are left in data after removing the rows with missing values.", call. = FALSE)
    constant <- which(apply(data, 2, function(x) min(x) == max(x)))
    if (length(constant))
        stop("Constant column(s) in data: ", paste(.column_labels(data, constant), collapse = ", "),
             ". Each variable needs at least two observed categories after removing the rows with missing values.",
             call. = FALSE)
    return(invisible(NULL))
}


#' core_scales (internal)
#' @description Anchor and rescaling factors of the coordinate-rescaled (CoRe) pseudo-posterior, whose target is the
#'   pseudo-likelihood at eta(beta) = eta_star + A^-1 (beta - eta_star), A = new_scale %*% current_scale, times the prior
#'   on beta. Both factors use the likelihood only. The anchor eta_star is the maximum pseudo-likelihood estimate,
#'   computed without the prior from the pseudo-posterior mode. When it does not exist (optimizer error, non-finite
#'   values or values larger than 20 in absolute value) the pseudo-posterior mode is used instead, with a warning.
#' @param data data matrix with the responses and the cross-product columns, as passed to cpp_optimize()
#' @param mode pseudo-posterior mode, where the Godambe-Huber-White (GHW) covariance is evaluated
#' @return a list with eta_star, anchor ("MPLE" or "pseudo-posterior mode"), current_scale (upper Cholesky factor of the
#'   negative Hessian of the log pseudo-likelihood at eta_star) and new_scale (lower Cholesky factor of the GHW
#'   covariance)
#' @noRd
.core_scales <- function(data, mode, n_categories, P, ncores, thresholds_alpha, thresholds_beta, interactions_location,
                         interactions_scale) {
    deriv <- function(pars) {
        dmrf_deriv(pars = pars, data = data, P = P, n_categories = n_categories, with_prior = FALSE, ncores = ncores,
                   thresholds_alpha = thresholds_alpha, thresholds_beta = thresholds_beta,
                   interactions_location = interactions_location, interactions_scale = interactions_scale)
    }

    # --- Anchor: the maximum pseudo-likelihood estimate ---
    eta_star <- suppressWarnings(tryCatch(as.vector(
        cpp_optimize(data = data, parinit = mode, n_categories = n_categories, P = P,
                     f_term = sqrt(.Machine$double.eps), m_term = sqrt(.Machine$double.eps), n_iter_max = 100,
                     rinit = 1.0, rmax = 10.0, with_prior = FALSE, epsilon = 1e-06, ncores = ncores,
                     thresholds_alpha = thresholds_alpha, thresholds_beta = thresholds_beta,
                     interactions_location = interactions_location, interactions_scale = interactions_scale)$argument),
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
    Sigma <- deriv(mode)$HW
    list(eta_star = eta_star, anchor = anchor, current_scale = chol(deriv(eta_star)$hessian),
         new_scale = t(chol((Sigma + t(Sigma)) / 2)))
}
