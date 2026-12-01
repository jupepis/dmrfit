#include <string>
#include <RcppArmadillo.h>
#include "utils.h"
#include "priors.h"
#include "paper-utils.h"
#include <progress.hpp>
#include <progress_bar.hpp>

// [[Rcpp::depends(RcppArmadillo, RcppProgress)]]

// Compute exact gradient and logZ
struct ExactGradient {
    arma::vec   gradient;   // gradient evaluated at 'pars' (length is n_pars)
    double      logZ;       // logarithm of the normalizing constant evaluated at 'pars'
};

// Scratch buffers for compute_exact_gradient, sized once (M^P rows) and reused across every
// call within a single cpp_exact_sampler() run, instead of each call allocating (and freeing)
// fresh M^P-length vectors. These buffers are large (tens to low hundreds of MB), so repeated
// allocation/deallocation of them every iteration is not free; reusing pre-sized memory avoids
// that churn without changing any of the arithmetic.
struct ExactGradientWorkspace {
    arma::fvec pars_f;           // size n_pars
    arma::fvec scores_f;         // size M^P -- holds X * pars_f (float)
    arma::vec  probabilities;    // size M^P -- widened + normalized scores (double)
    arma::fvec probabilities_f;  // size M^P -- downcast of probabilities, for the second matvec
    arma::fvec grad_contrib_f;   // size n_pars -- holds X.t() * probabilities_f (float)

    ExactGradientWorkspace(arma::uword n_rows, arma::uword n_pars)
        : pars_f(n_pars), scores_f(n_rows), probabilities(n_rows),
          probabilities_f(n_rows), grad_contrib_f(n_pars) {}
};

inline ExactGradient compute_exact_gradient(const arma::fmat &X,
                                        const arma::vec &stats,
                                        const arma::vec &pars,
                                        arma::uword n_thresholds,
                                        arma::uword N,
                                        arma::uword n_pars,
                                        bool log,
                                        double thresholds_alpha,
                                        double thresholds_beta,
                                        double interactions_location,
                                        double interactions_scale,
                                        ExactGradientWorkspace &ws)
{
    ExactGradient out;
    out.gradient.set_size(n_pars);

    // --- Compute gradient of the log-prior ---
    out.gradient(arma::span(0, n_thresholds - 1)) = log_beta_prime_first_derivative(pars(arma::span(0, n_thresholds - 1)), thresholds_alpha, thresholds_beta);
    out.gradient(arma::span(n_thresholds, n_pars - 1)) = log_dcauchy_first_derivative(pars(arma::span(n_thresholds, n_pars - 1)), interactions_location, interactions_scale);

    // --- Compute log-sum-exp over all states (numerically stable) ---
    // X is stored in single precision to halve the memory bandwidth of the two matrix-vector
    // products below, which dominate the cost of this function (X has M^P rows, with M assumed as the number of possible values for each variable).
    // Everything downstream of the first matvec (the softmax normalization: max-shift, exp, sum, normalize)
    // runs at full double precision as before; only the two big matvecs run in float.
    // All large (M^P-length) intermediates below are written into pre-sized buffers in `ws`
    // (see ExactGradientWorkspace) rather than freshly allocated on every call.
    ws.pars_f = arma::conv_to<arma::fvec>::from(pars);           // this is cheap (n_pars is small)
    ws.scores_f = X * ws.pars_f;                                 // float matvec, written into a reused buffer
    ws.probabilities = arma::conv_to<arma::vec>::from(ws.scores_f); // widen to double (lossless), into a reused buffer
    double m = ws.probabilities.max();
    ws.probabilities -= m;                 // shift
    ws.probabilities = arma::exp(ws.probabilities); // exponentiate
    double sum_ex = arma::accu(ws.probabilities);
    double inv_sum_ex = 1.0 / sum_ex;
    ws.probabilities *= inv_sum_ex; // probabilities
    double log_sum_all_states = m + std::log(sum_ex);
    if (log) {
        out.logZ = static_cast<double>(N) * log_sum_all_states;
    } else {
        out.logZ = std::exp(static_cast<double>(N) * log_sum_all_states);
    }

    // --- Compute gradient of the log-likelihood: stats - N * E[s(X)] ---
    out.gradient += stats;
    ws.probabilities_f = arma::conv_to<arma::fvec>::from(ws.probabilities); // downcasting only for this matvec, into a reused buffer
    ws.grad_contrib_f = X.t() * ws.probabilities_f;                        // float matvec, written into a reused buffer
    out.gradient -= static_cast<double>(N) * arma::conv_to<arma::vec>::from(ws.grad_contrib_f); // still small because of n_pars' size

    return out;
}

// FisherMALA exact log-acceptance ratio
double fishermala_exact_log_acceptance_ratio(const arma::vec& current_pars,
                                        const arma::vec& proposed_pars,
                                        const arma::vec& exact_gradient_current,
                                        const arma::vec& exact_gradient_proposed,
                                        const arma::mat& R_n,
                                        const arma::vec& obs_stats,
                                        double logZ_current,
                                        double logZ_proposed,
                                        double sigma2_R,
                                        arma::uword n_thresholds,
                                        arma::uword n_pars,
                                        double thresholds_alpha,
                                        double thresholds_beta,
                                        double interactions_location,
                                        double interactions_scale) {

    // --- Calculate log-proposal --- (fast way to calculate without inverting vcov matrix - Proposition 1 from Michalis Titsias)
    arma::vec step_current = current_pars - proposed_pars - ((sigma2_R / 4.0) * (R_n * (R_n.t() * exact_gradient_proposed)));
    double h_current_pars = arma::dot(step_current, exact_gradient_proposed);
    arma::vec step_proposed = proposed_pars - current_pars - ((sigma2_R / 4.0) * (R_n * (R_n.t() * exact_gradient_current)));
    double h_proposed_pars = arma::dot(step_proposed, exact_gradient_current);
    double log_proposal = 0.5 * (h_current_pars - h_proposed_pars);

    // --- Calculate log-likelihood difference between current and proposed parameters ---
    double loglik_data = arma::accu((proposed_pars - current_pars) % obs_stats) + logZ_current - logZ_proposed; // loglik_proposed - loglik_current

    // --- Calculate log-prior ---
    double log_prior = arma::accu(
                        log_beta_prime(proposed_pars(arma::span(0,n_thresholds - 1)), thresholds_alpha, thresholds_beta) -
                        log_beta_prime(current_pars(arma::span(0,n_thresholds - 1)), thresholds_alpha, thresholds_beta)
                        ) + 
                        arma::accu(
                            log_dcauchy(proposed_pars(arma::span(n_thresholds,n_pars - 1)), interactions_location, interactions_scale) -
                            log_dcauchy(current_pars(arma::span(n_thresholds,n_pars - 1)), interactions_location, interactions_scale)
                        );

    // --- Calculate log-acceptance ratio ---
    double log_a = log_prior + loglik_data + log_proposal;

    if(log_a > 0.0){ 
        log_a = 0.0; // This is equivalent to log min{1,acceptance_ratio}
    }

    // NaN guard: a non-finite target (e.g. exp overflow at extreme proposals) is treated as a rejection
    if(std::isnan(log_a)){
        log_a = -arma::datum::inf;
    }

    return log_a;
}

// Exact posterior sampler
// @param data matrix of size [N x P] with the observed data
// @param pars vector of size [n_pars] with the initial values of the parameters, in order [thresholds,interactions]
// @param n_categories vector of size [P] with the number of categories for each node
// @param X matrix of size [nperms x n_pars] with the sufficient statistics for the permutations of the data
// @param nsim number of iterations after burnin
// @param burnin number of burnin iterations
// @param adaptive_stage_n_iter number of iterations for the initial adaptive stage (simple MALA)
// @param sigma2 initial value for the step size (default 1.0, adapted during the adaptive stage and burn-in, then fixed) --> for OMRF is set to 0.01 (still needed?)
// @param thresholds_alpha hyperparameter for the beta prior on the thresholds (default is 0.5)
// @param thresholds_beta hyperparameter for the beta prior on the thresholds (default is 0.5)
// @param interactions_location location parameter for the cauchy prior on the interactions (default is 0.0)
// @param interactions_scale scale parameter for the cauchy prior on the interactions (default is 2.5)
// @param verbose whether to print out the progress of each iteration (default is false). Also, verbose = true only if progress = false
// @param progress whether to show a progress bar (default is true)
// @return a list with the draws
// [[Rcpp::export]]
Rcpp::List cpp_exact_sampler(const arma::mat &data,
                                const arma::vec &pars, 
                                const arma::uvec &n_categories, 
                                const arma::mat &X,
                                arma::uword nsim, 
                                arma::uword burnin, 
                                arma::uword adaptive_stage_n_iter = 500, 
                                double sigma2 = 1.0,
                                double thresholds_alpha = 0.5, 
                                double thresholds_beta = 0.5, 
                                double interactions_location = 0.0, 
                                double interactions_scale = 2.5,
                                bool verbose = false,
                                bool progress = true) {

    // --- Number of observations, variables, categories, and parameters ---
    arma::uword N = data.n_rows;
    arma::uword P = data.n_cols;
    arma::uword n_thresholds = arma::accu(n_categories - 1);
    arma::uword n_pars = pars.n_elem;

    // --- Number of total iterations (including burnin and adaptive stage) ---
    nsim += burnin + adaptive_stage_n_iter;
    arma::uword past_burnin = burnin + adaptive_stage_n_iter;
    arma::uword n_keep = nsim - past_burnin;

    // --- Compute sufficient statistics for the observed data ---
    arma::vec obs_stats;
    sufficient_statistics_omrf(obs_stats, data, n_categories, P, n_thresholds, n_pars, 1.0);

    // --- Convert X to single precision once (X's entries are small integers, so this is exact) ---
    arma::fmat Xf = arma::conv_to<arma::fmat>::from(X);

    // --- Scratch buffers for compute_exact_gradient, sized once and reused across every iteration ---
    ExactGradientWorkspace ws(Xf.n_rows, n_pars);

    // --- Preallocate draws and sigma2_vec ---
    arma::mat draws(n_pars, n_keep, arma::fill::zeros);
    arma::vec sigma2_vec(nsim, arma::fill::zeros);

    // --- Parameters of adaptive proposal (FisherMALA) ---
    arma::mat R_n(n_pars, n_pars, arma::fill::eye);
    const arma::mat I_d(n_pars, n_pars, arma::fill::eye);   // diagonal matrix used in the adaptation of R_n
    double target_ar        = 0.574;   // optimal acceptance rate for MALA-type proposals (vs. 0.234 for RWM)
    double lambda           = 10.0;    // default value, Algorithm 1 in Fisher-adaptive MALA
    double learning_rate    = 0.015;   // default adaptation learning rate
    double sigma2_R         = sigma2; // this is  sigma2 / ((1/n_pars) * trace(R_n * R_n.t())), so sigma2_R = sigma2 at initial values

    // --- Initialize counters ---
    arma::uword s           = 1,
                rejected    = 0,
                accepted    = 0;
                                    
    // --- Setting starting values ---
    arma::vec current_pars = pars;
    sigma2_vec(s-1) = sigma2;

    // --- Calculate exact gradient and normalizing constant at current parameters ---
    ExactGradient exact_current = compute_exact_gradient(Xf, obs_stats, current_pars, n_thresholds, N, n_pars, true,
                                                        thresholds_alpha, thresholds_beta, interactions_location, interactions_scale, ws);

    // --- Start timer for the chain ---
    arma::wall_clock timer_chain;
    timer_chain.tic();

    // --- Progress bar setup (only if progress == true) ---
    arma::uword print_every = 0;
    Progress p(nsim, progress);
    if (progress) {
        print_every = std::max<arma::uword>(1, nsim / 100);
    }

    // --- Start sampling ---
    while(s < nsim){

        if (progress && Progress::check_abort()) {
            Rcpp::stop("Sampler aborted by user.");
        }

        // (1) Propose new parameters 
        arma::vec proposed_pars = fishermala_propose(current_pars, exact_current.gradient, R_n, sigma2_R);

        // (2) Exact gradient and logZ at new parameters
        ExactGradient exact_proposed = compute_exact_gradient(Xf, obs_stats, proposed_pars, n_thresholds, N, n_pars, true,
                                                            thresholds_alpha, thresholds_beta, interactions_location, interactions_scale, ws);

        // (3) Compute acceptance ratio
        double log_a = fishermala_exact_log_acceptance_ratio(current_pars, proposed_pars, exact_current.gradient, exact_proposed.gradient, 
                                                                R_n, obs_stats, exact_current.logZ, exact_proposed.logZ, sigma2_R, n_thresholds, n_pars,
                                                                thresholds_alpha, thresholds_beta, interactions_location, interactions_scale);

        // (4)-(5) Adapt R_n and the step size sigma2 (FisherMALA) during the adaptive stage and burn-in only. Both are
        // frozen for the kept iterations, so these use a fixed Markov kernel that leaves the target invariant
        if(s < past_burnin){
            fishermala_update_preconditioner(R_n, log_a, exact_current.gradient, exact_proposed.gradient, I_d, lambda, s, adaptive_stage_n_iter);
            fishermala_update_step_size(sigma2, sigma2_R, R_n, n_pars,log_a, target_ar, learning_rate);
        }
        // save the step size sigma2 (constant after burn-in)
        sigma2_vec(s) = sigma2;   

        // (6) MH step: accept or reject the proposed parameters
        double u = R::runif(0.0, 1.0);

        // if(u < std::exp(log_a)) then set current_pars = proposed_pars update counter s++
        if(u < std::exp(log_a)){
            current_pars                        = proposed_pars; 
            exact_current.gradient              = exact_proposed.gradient;
            exact_current.logZ                  = exact_proposed.logZ;
            if(s >= past_burnin){
                draws.col(s - past_burnin) = proposed_pars;
                accepted++;
            }
        }
        else{
            if(s >= past_burnin){
                draws.col(s - past_burnin) = current_pars; 
                rejected++;
            }
        }

        // --- Print progress if verbose == true ---
        if (verbose && !progress) {
            Rcpp::Rcout << "(" << accepted << " of " << (accepted + rejected) << ") || iteration " << s
                        << " || acceptance = " << std::exp(log_a)
                        << " || sigma2 (" << sigma2 << ") with (de)increment = "
                        << learning_rate * (std::exp(log_a) - target_ar) << "\n";
        }

        if (progress && s % print_every == 0) p.increment(print_every); // Update progress bar

        s++; // Increment counter
    }

    if (progress) {
        Rcpp::Rcout << "\n";
    }

    double time = timer_chain.toc(); // time elapsed (in seconds)

    // --- Calculate acceptance probability --- s / (s + rejected)
    double acceptance_probability = static_cast<double>(accepted)/(static_cast<double>(accepted) + static_cast<double>(rejected)); //static_cast<double>(n_iter)/(static_cast<double>(n_iter)+static_cast<double>(rejected));

    Rcpp::List out = Rcpp::List::create(
        Rcpp::Named("draws") = draws.t(),
        Rcpp::Named("acceptance") = acceptance_probability,
        Rcpp::Named("seconds_elapsed") = time,
        Rcpp::Named("sigma2") = sigma2_vec
    );

    return out;
}
