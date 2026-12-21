#include <string>
#include <RcppArmadillo.h>
#include "utils.h"
#include "priors.h"
#include "paper-utils.h"
#include <progress.hpp>
#include <progress_bar.hpp>

// [[Rcpp::depends(RcppArmadillo, RcppProgress)]]

// Edge selection with a continuous spike-and-slab prior.
// Parameters beta = (thresholds, interactions), one indicator gamma per interaction. Prior: beta-prime on the thresholds,
// beta_int | gamma ~ N(0, tau2_slab) if gamma = 1 and N(0, tau2_spike) if gamma = 0, gamma ~ Bernoulli(inclusion_prob).
// All samplers share the loop below: an exact draw of the indicators given beta, followed by one FisherMALA transition of
// beta given the indicators, with one preconditioner for all structures. The likelihood enters through a small class
// that holds it and is specific to each sampler.
// Phases, with the iteration index s of the estimation samplers (s = 1, ..., nsim + burnin + adaptive_stage_n_iter - 1,
// past_burnin = burnin + adaptive_stage_n_iter): (1) s < adaptive_stage_n_iter, simple MALA; (2) until past_burnin / 2,
// FisherMALA; in (1) and (2) all indicators are 1. (3) until past_burnin, the indicators are drawn and R and sigma2
// keep adapting. (4) retained, nothing adapts.

// Spike-and-slab prior of the parameters given the indicators
struct SpikeSlabPrior {
    arma::uword n_thresholds;
    arma::uword n_interactions;
    arma::vec   tau2_spike;     // size n_interactions
    arma::vec   tau2_slab;      // size n_interactions
    double      logit_w;        // prior log odds of inclusion (+-Inf for inclusion_prob = 1 or 0)
    double      thresholds_alpha;
    double      thresholds_beta;

    // variances of the interactions under the structure gamma
    arma::vec variances(const arma::uvec &gamma) const {
        arma::vec tau2 = tau2_spike;
        const arma::uvec included = arma::find(gamma == 1);
        tau2.elem(included) = tau2_slab.elem(included);
        return tau2;
    }
    // log prior of x given the structure, without the normalizing constants -0.5 log(2 pi tau2) of the interactions: they
    // do not depend on x, and the function only compares values of x under the same structure (acceptance ratio), where
    // they cancel. The draw of the indicators compares structures and keeps them, see inclusion()
    double log_density(const arma::vec &x, const arma::vec &tau2) const {
        const arma::vec interactions = x.tail(n_interactions);
        return arma::accu(log_beta_prime(x.head(n_thresholds), thresholds_alpha, thresholds_beta)) -
               0.5 * arma::accu(arma::square(interactions) / tau2);
    }
    arma::vec gradient(const arma::vec &x, const arma::vec &tau2) const {
        const arma::vec interactions = x.tail(n_interactions);
        return arma::join_cols(log_beta_prime_first_derivative(x.head(n_thresholds), thresholds_alpha, thresholds_beta),
                               -interactions / tau2);
    }
    // probability of inclusion q given each interaction, and 1 - q (both computed directly, for the Bayes factors)
    // With b = beta_ij, w = inclusion_prob (prior inclusion probability), tau^2_0 = tau2_spike and tau^2_1 = tau2_slab:
    //     q_ij = w N(b; 0, tau^2_1) / [ w N(b; 0, tau^2_1) + (1 - w) N(b; 0, tau^2_0) ] --> probability the edge is included given the current value of beta_ij
    // and on the log odds scale, as computed below:
    //     log[q_ij / (1 - q_ij)] = logit(w) + 0.5 log(tau^2_0 / tau^2_1) + 0.5 b^2 (1 / tau^2_0 - 1 / tau^2_1)
    // The data do not enter: given beta, the likelihood does not depend on the indicators
    void inclusion(const arma::vec &x, arma::vec &q, arma::vec &one_minus_q) const {
        const arma::vec interactions = x.tail(n_interactions);
        const arma::vec log_odds = logit_w + 0.5 * arma::log(tau2_spike / tau2_slab) +
                                   0.5 * arma::square(interactions) % (1.0 / tau2_spike - 1.0 / tau2_slab);
        q = 1.0 / (1.0 + arma::exp(-log_odds));
        one_minus_q = 1.0 / (1.0 + arma::exp(log_odds));
    }
};

// Likelihood evaluated at a proposal: gradient with respect to beta and log likelihood ratio proposal / current
struct LikelihoodEval {
    arma::vec   gradient;
    double      log_ratio;
};

// Pseudo-likelihood at eta(beta) = anchor + Ainv (beta - anchor). The pseudo-likelihood sampler is the case of an
// identity map and a zero anchor
struct PseudoLikelihood {
    arma::mat   unique_data;
    arma::vec   frequency;
    arma::vec   obs_stats;
    arma::uvec  n_categories, which_stats, lower_indices, category_offsets;
    arma::vec   category_stats;
    arma::uword P, H, n_pars, n_thresholds;
    const arma::mat &Ainv;
    const arma::mat &AinvT;
    const arma::vec &anchor;
    arma::vec   eta_current, eta_proposed;

    PseudoLikelihood(const arma::mat &data, const arma::uvec &n_categories_, const arma::mat &Ainv_,
                     const arma::mat &AinvT_, const arma::vec &anchor_)
        : n_categories(n_categories_), Ainv(Ainv_), AinvT(AinvT_), anchor(anchor_) {
        P = data.n_cols;
        H = arma::max(n_categories - 1);
        n_thresholds = arma::accu(n_categories - 1);
        n_pars = n_thresholds + P * (P - 1) / 2;
        sufficient_statistics_omrf(obs_stats, data, n_categories, P, n_thresholds, n_pars, 2.0);
        get_data_unique(unique_data, frequency, data);
        lower_indices = arma::trimatl_ind(arma::size(P, P), -1);
        threshold_stat_index_map(which_stats, category_stats, n_categories, n_thresholds, P);
        category_offset_map(category_offsets, n_categories, P);
    }
    PseudoGradient pseudo(const arma::vec &eta, const arma::vec &eta_from) {
        // thresholds_alpha, ... are not used: the prior is not included
        return compute_pseudo_gradient(obs_stats, unique_data, frequency, eta, eta_from, n_categories, which_stats,
                                       lower_indices, category_offsets, P, unique_data.n_rows, H, n_pars, n_thresholds,
                                       0.5, 0.5, 0.0, 2.5, false);
    }
    arma::vec start(const arma::vec &beta) {
        eta_current = anchor + Ainv * (beta - anchor);
        return AinvT * pseudo(eta_current, eta_current).gradient;
    }
    LikelihoodEval propose(const arma::vec &beta_proposed) {
        eta_proposed = anchor + Ainv * (beta_proposed - anchor);
        const PseudoGradient g = pseudo(eta_proposed, eta_current);
        LikelihoodEval out;
        out.gradient = AinvT * g.gradient;
        out.log_ratio = arma::dot(eta_proposed - eta_current, obs_stats) + g.logZ_ratio;
        return out;
    }
    void accept() { eta_current = eta_proposed; }
};

// Full likelihood by enumeration of the response patterns; X [patterns x n_pars] holds their sufficient statistics
struct ExactLikelihood {
    arma::fmat  X;
    arma::vec   obs_stats;
    arma::uword N, n_pars, n_thresholds;
    ExactGradientWorkspace ws;
    arma::vec   beta_current, beta_proposed;
    double      logZ_current, logZ_proposed;

    ExactLikelihood(const arma::mat &data, const arma::uvec &n_categories, const arma::mat &X_)
        : X(arma::conv_to<arma::fmat>::from(X_)), N(data.n_rows), n_pars(X_.n_cols),
          n_thresholds(arma::accu(n_categories - 1)), ws(X_.n_rows, X_.n_cols) {
        sufficient_statistics_omrf(obs_stats, data, n_categories, data.n_cols, n_thresholds, n_pars, 1.0);
    }
    ExactGradient exact(const arma::vec &beta) {
        // thresholds_alpha, ... are not used: the prior is not included
        return compute_exact_gradient(X, obs_stats, beta, n_thresholds, N, n_pars, true, 0.5, 0.5, 0.0, 2.5, ws, false);
    }
    arma::vec start(const arma::vec &beta) {
        const ExactGradient g = exact(beta);
        beta_current = beta;
        logZ_current = g.logZ;
        return g.gradient;
    }
    LikelihoodEval propose(const arma::vec &beta) {
        const ExactGradient g = exact(beta);
        beta_proposed = beta;
        logZ_proposed = g.logZ;
        LikelihoodEval out;
        out.gradient = g.gradient;
        out.log_ratio = arma::dot(beta_proposed - beta_current, obs_stats) + logZ_current - logZ_proposed;
        return out;
    }
    void accept() {
        beta_current = beta_proposed;
        logZ_current = logZ_proposed;
    }
};

// Full likelihood approximated by Monte Carlo (DMH): L network samples at the proposed value give both
// the gradient and the ratio of normalizing constants
struct DMHLikelihood {
    arma::mat   data;
    arma::uvec  n_categories, which_stats, lower_indices;
    arma::vec   category_stats, obs_stats;
    arma::uword L, inner_iter, N, P, H, n_pars, n_thresholds;
    arma::vec   beta_current, beta_proposed;

    DMHLikelihood(const arma::mat &data_, const arma::uvec &n_categories_, arma::uword n_pars_,
                  arma::uword L_, arma::uword inner_iter_)
        : data(data_), n_categories(n_categories_), L(L_), inner_iter(inner_iter_), N(data_.n_rows), P(data_.n_cols),
          H(arma::max(n_categories_ - 1)), n_pars(n_pars_), n_thresholds(arma::accu(n_categories_ - 1)) {
        sufficient_statistics_omrf(obs_stats, data, n_categories, P, n_thresholds, n_pars, 1.0);
        lower_indices = arma::trimatl_ind(arma::size(P, P), -1);
        threshold_stat_index_map(which_stats, category_stats, n_categories, n_thresholds, P);
    }
    ApproximateGradient approximate(const arma::vec &beta, const arma::vec &current) {
        // thresholds_alpha, ... are not used: the prior is not included
        return compute_approximate_gradient(obs_stats, data, beta, current, n_categories, which_stats, lower_indices,
                                            category_stats, L, P, N, H, n_pars, n_thresholds, inner_iter,
                                            0.5, 0.5, 0.0, 2.5, false);
    }
    arma::vec start(const arma::vec &beta) {
        beta_current = beta;
        return approximate(beta, beta).gradient;
    }
    LikelihoodEval propose(const arma::vec &beta) {
        const ApproximateGradient g = approximate(beta, beta_current);
        beta_proposed = beta;
        LikelihoodEval out;
        out.gradient = g.gradient;
        out.log_ratio = arma::dot(beta_proposed - beta_current, obs_stats) + g.logZ_ratio;
        return out;
    }
    void accept() {
        beta_current = beta_proposed;
    }
};

// Settings shared by the selection samplers
struct SelectionSettings {
    arma::uword nsim, burnin, adaptive_stage_n_iter, hold_excluded_iter;
    double      sigma2;
    bool        prior_on_eta;   // test only: prior and indicators on eta(beta) instead of beta
    bool        verbose, progress;
};

// Sampling loop. The prior and the indicators are on beta, or, with prior_on_eta, on eta(beta) = anchor + Ainv (beta -
// anchor) (the pseudo-posterior in other coordinates; used to test the invariance of the inclusion probabilities)
template <typename Likelihood>
Rcpp::List selection_loop(Likelihood &likelihood, const SpikeSlabPrior &prior, const arma::vec &beta_start,
                          const arma::mat &Ainv, const arma::mat &AinvT, const arma::vec &anchor,
                          const SelectionSettings &settings) {

    const arma::uword n_pars = beta_start.n_elem;
    const arma::uword K = prior.n_interactions;
    const arma::uword past_burnin = settings.burnin + settings.adaptive_stage_n_iter;
    const arma::uword n_iter = settings.nsim + past_burnin;
    const arma::uword selection_start = past_burnin / 2;    // first iteration with drawn indicators (phase 3)
    if(settings.adaptive_stage_n_iter >= selection_start){
        Rcpp::stop("adaptive_stage_n_iter must be smaller than (burnin + adaptive_stage_n_iter) / 2.");
    }

    // --- Prior terms at beta ---
    auto prior_point = [&](const arma::vec &beta) -> arma::vec {
        if(settings.prior_on_eta) return anchor + Ainv * (beta - anchor);
        return beta;
    };
    auto prior_gradient = [&](const arma::vec &beta, const arma::vec &tau2) -> arma::vec {
        if(settings.prior_on_eta) return AinvT * prior.gradient(prior_point(beta), tau2);
        return prior.gradient(beta, tau2);
    };

    // --- Output ---
    arma::mat draws(n_pars, settings.nsim, arma::fill::zeros);
    arma::vec sigma2_vec(n_iter, arma::fill::zeros);
    arma::vec q_sum(K, arma::fill::zeros), one_minus_q_sum(K, arma::fill::zeros), gamma_sum(K, arma::fill::zeros),
              switches(K, arma::fill::zeros), n_included(settings.nsim, arma::fill::zeros),
              accept_prob(settings.nsim, arma::fill::zeros);
    // R preconditioner at the start of phase 3, in the middle of phase 3 and at the end of phase 3 (to see whether it has settled)
    arma::cube R_snapshots(n_pars, n_pars, 3, arma::fill::zeros);
    const arma::uword mid_phase_3 = (selection_start + past_burnin) / 2;

    // --- Adaptive proposal (FisherMALA), as in the estimation samplers ---
    arma::mat R_n(n_pars, n_pars, arma::fill::eye);
    const arma::mat I_d(n_pars, n_pars, arma::fill::eye);
    const double target_ar      = 0.574;
    const double lambda         = 10.0;
    const double learning_rate  = 0.015;
    double sigma2               = settings.sigma2;
    double sigma2_R             = sigma2;

    // --- Starting state: full network ---
    arma::uvec gamma(K, arma::fill::ones), gamma_previous(K, arma::fill::ones);
    arma::vec tau2 = prior.variances(gamma);
    arma::vec beta_current = beta_start;
    arma::vec likelihood_gradient = likelihood.start(beta_current);     // likelihood gradient, which is cached until a proposal is accepted (start() also sets likelihood.eta_current)
    arma::vec gradient_current = likelihood_gradient + prior_gradient(beta_current, tau2);
    arma::vec q(K), one_minus_q(K);
    sigma2_vec(0) = sigma2;
    arma::uword accepted = 0;

    arma::wall_clock timer_chain;
    timer_chain.tic();
    Progress p(n_iter, settings.progress);
    const arma::uword print_every = std::max<arma::uword>(1, n_iter / 100);

    for(arma::uword s = 1; s < n_iter; s++){

        if (settings.progress && Progress::check_abort()) {
            Rcpp::stop("Sampler aborted by user.");
        }
        const bool keep = s >= past_burnin;
        if(s == selection_start) R_snapshots.slice(0) = R_n;
        if(s == mid_phase_3)     R_snapshots.slice(1) = R_n;
        if(s == past_burnin)     R_snapshots.slice(2) = R_n;

        // (1) Indicators given beta (phases 3 and 4), then the prior part of the gradient under the new structure
        if(s >= selection_start){
            if(s < selection_start + settings.hold_excluded_iter){      // test chains starting from the empty network
                gamma.zeros();
            }
            else{
                prior.inclusion(prior_point(beta_current), q, one_minus_q);
                for(arma::uword k = 0; k < K; k++){
                    gamma(k) = R::runif(0.0, 1.0) < q(k) ? 1 : 0; // sample the indicators given beta, with the conditional  inclusion probabilities q
                }
                if(keep){
                    q_sum += q;
                    one_minus_q_sum += one_minus_q;
                }
            }
            tau2 = prior.variances(gamma); // update the prior variances of the interactions under the new structure
            gradient_current = likelihood_gradient + prior_gradient(beta_current, tau2); // gradient under the new structure, for the proposal, the acceptance ratio and the adaptation of R
        }

        // (2) Proposal given the indicators
        const arma::vec beta_proposed = fishermala_propose(beta_current, gradient_current, R_n, sigma2_R);
        const LikelihoodEval proposed = likelihood.propose(beta_proposed);
        const arma::vec gradient_proposed = proposed.gradient + prior_gradient(beta_proposed, tau2);

        // (3) Acceptance ratio of the target given the indicators
        const arma::vec step_current = beta_current - beta_proposed - (sigma2_R / 4.0) * (R_n * (R_n.t() * gradient_proposed));
        const arma::vec step_proposed = beta_proposed - beta_current - (sigma2_R / 4.0) * (R_n * (R_n.t() * gradient_current));
        double log_a = proposed.log_ratio +
                       prior.log_density(prior_point(beta_proposed), tau2) - prior.log_density(prior_point(beta_current), tau2) +
                       0.5 * (arma::dot(step_current, gradient_proposed) - arma::dot(step_proposed, gradient_current));
        if(log_a > 0.0) log_a = 0.0;
        if(std::isnan(log_a)) log_a = -arma::datum::inf;   // non-finite target: rejection

        // (4) Adaptation during phases 1 to 3, with both gradients under the same structure
        if(s < past_burnin){
            fishermala_update_preconditioner(R_n, log_a, gradient_current, gradient_proposed, I_d, lambda, s, settings.adaptive_stage_n_iter);
            fishermala_update_step_size(sigma2, sigma2_R, R_n, n_pars, log_a, target_ar, learning_rate);
        }
        sigma2_vec(s) = sigma2;

        // (5) Accept or reject
        const double u = R::runif(0.0, 1.0);
        const bool accept = u < std::exp(log_a);
        if(accept){
            beta_current        = beta_proposed;
            likelihood_gradient = proposed.gradient;
            gradient_current    = gradient_proposed;
            likelihood.accept();
        }

        // (6) Retained iterations
        if(keep){
            const arma::uword r = s - past_burnin;
            draws.col(r) = beta_current;
            gamma_sum += arma::conv_to<arma::vec>::from(gamma);
            if(r > 0) switches += arma::conv_to<arma::vec>::from(gamma != gamma_previous);
            gamma_previous = gamma;
            n_included(r) = static_cast<double>(arma::accu(gamma));
            accept_prob(r) = std::exp(log_a);
            if(accept) accepted++;
        }

        if (settings.verbose && !settings.progress) {
            Rcpp::Rcout << "iteration " << s << " || acceptance = " << std::exp(log_a) << " || sigma2 = " << sigma2
                        << " || included = " << arma::accu(gamma) << " of " << K << "\n";
        }
        if (settings.progress && s % print_every == 0) p.increment(print_every);
    }

    if (settings.progress) {
        Rcpp::Rcout << "\n";
    }
    const double time = timer_chain.toc();

    return Rcpp::List::create(
        Rcpp::Named("draws") = draws.t(),
        Rcpp::Named("q_sum") = q_sum,
        Rcpp::Named("one_minus_q_sum") = one_minus_q_sum,
        Rcpp::Named("gamma_sum") = gamma_sum,
        Rcpp::Named("switches") = switches,
        Rcpp::Named("n_included") = n_included,
        Rcpp::Named("accept_prob") = accept_prob,
        Rcpp::Named("acceptance") = static_cast<double>(accepted) / static_cast<double>(settings.nsim),
        Rcpp::Named("sigma2") = sigma2_vec,
        Rcpp::Named("R_snapshots") = R_snapshots,
        Rcpp::Named("seconds_elapsed") = time
    );
}

// Checks and assembles the prior of the selection samplers
SpikeSlabPrior make_spike_slab_prior(const arma::uvec &n_categories, arma::uword n_pars, const arma::vec &tau2_spike,
                                     const arma::vec &tau2_slab, double inclusion_prob, double thresholds_alpha,
                                     double thresholds_beta) {
    SpikeSlabPrior prior;
    prior.n_thresholds = arma::accu(n_categories - 1);
    prior.n_interactions = n_categories.n_elem * (n_categories.n_elem - 1) / 2;
    if(n_pars != prior.n_thresholds + prior.n_interactions) Rcpp::stop("pars has the wrong length.");
    if(tau2_spike.n_elem != prior.n_interactions || tau2_slab.n_elem != prior.n_interactions){
        Rcpp::stop("tau2_spike and tau2_slab must have one element per interaction.");
    }
    if(tau2_spike.min() <= 0.0 || tau2_slab.min() <= 0.0) Rcpp::stop("tau2_spike and tau2_slab must be positive.");
    if(!(inclusion_prob >= 0.0 && inclusion_prob <= 1.0)) Rcpp::stop("inclusion_prob must be in [0, 1].");
    prior.tau2_spike = tau2_spike;
    prior.tau2_slab = tau2_slab;
    prior.logit_w = std::log(inclusion_prob) - std::log(1.0 - inclusion_prob);
    prior.thresholds_alpha = thresholds_alpha;
    prior.thresholds_beta = thresholds_beta;
    return prior;
}

// CoRe and pseudo-likelihood sampler with edge selection
// Target: pseudo-likelihood at eta(beta) = pmles + A^{-1} (beta - pmles), A = new_scale * current_scale, times the
// spike-and-slab prior of beta and the indicators. With identity scales and pmles = 0 this is the pseudo-posterior.
// @param data matrix of size [N x P] with the observed data
// @param pars vector of size [n_pars] with the initial values of eta, in order [thresholds,interactions] (mapped to beta)
// @param n_categories vector of size [P] with the number of categories for each node
// @param pmles anchor eta* of the map
// @param current_scale upper Cholesky factor L' of the negative Hessian of the log pseudo-likelihood at the anchor
// @param new_scale lower Cholesky factor Gamma of the target covariance
// @param tau2_spike, tau2_slab variances of the spike and the slab, one per interaction
// @param nsim number of retained iterations
// @param burnin number of burnin iterations
// @param adaptive_stage_n_iter number of iterations for the initial adaptive stage (simple MALA)
// @param sigma2 initial value for the step size
// @param inclusion_prob prior inclusion probability of an interaction
// @param hold_excluded_iter for test chains: all indicators are held at 0 for this many iterations at the start of
// phase 3 instead of being drawn
// @param prior_on_eta test only: places the prior and the indicators on eta(beta) instead of beta
// @return a list with the draws of beta, the sums over the retained iterations of q, 1 - q and the indicators, the
// switches of the indicators, the number of included edges and the acceptance probability per retained iteration, the
// acceptance rate, the step sizes, R at the start, middle and end of phase 3, and the runtime
// [[Rcpp::export]]
Rcpp::List cpp_core_selection_sampler(const arma::mat &data,
                                const arma::vec &pars,
                                const arma::uvec &n_categories,
                                const arma::vec &pmles,
                                const arma::mat &current_scale,
                                const arma::mat &new_scale,
                                const arma::vec &tau2_spike,
                                const arma::vec &tau2_slab,
                                arma::uword nsim,
                                arma::uword burnin,
                                arma::uword adaptive_stage_n_iter = 500,
                                double sigma2 = 1.0,
                                double inclusion_prob = 0.5,
                                double thresholds_alpha = 0.5,
                                double thresholds_beta = 0.5,
                                arma::uword hold_excluded_iter = 0,
                                bool prior_on_eta = false,
                                bool verbose = false,
                                bool progress = true) {

    const SpikeSlabPrior prior = make_spike_slab_prior(n_categories, pars.n_elem, tau2_spike, tau2_slab, inclusion_prob,
                                                       thresholds_alpha, thresholds_beta);

    // --- Coordinate map ---
    const arma::mat A = new_scale * current_scale;
    const arma::mat Ainv = arma::inv(A);
    const arma::mat AinvT = Ainv.t();

    PseudoLikelihood likelihood(data, n_categories, Ainv, AinvT, pmles);
    const arma::vec beta_start = A * (pars - pmles) + pmles;
    const SelectionSettings settings = {nsim, burnin, adaptive_stage_n_iter, hold_excluded_iter, sigma2, prior_on_eta,
                                        verbose, progress};
    return selection_loop(likelihood, prior, beta_start, Ainv, AinvT, pmles, settings);
}

// Exact sampler with edge selection: full likelihood by enumeration, spike-and-slab prior of the parameters
// @param data matrix of size [N x P] with the observed data
// @param pars vector of size [n_pars] with the initial values, in order [thresholds,interactions]
// @param n_categories vector of size [P] with the number of categories for each node
// @param X matrix of size [nperms x n_pars] with the sufficient statistics of all response patterns
// The other arguments and the returned list are those of cpp_core_selection_sampler
// [[Rcpp::export]]
Rcpp::List cpp_exact_selection_sampler(const arma::mat &data,
                                const arma::vec &pars,
                                const arma::uvec &n_categories,
                                const arma::mat &X,
                                const arma::vec &tau2_spike,
                                const arma::vec &tau2_slab,
                                arma::uword nsim,
                                arma::uword burnin,
                                arma::uword adaptive_stage_n_iter = 500,
                                double sigma2 = 1.0,
                                double inclusion_prob = 0.5,
                                double thresholds_alpha = 0.5,
                                double thresholds_beta = 0.5,
                                arma::uword hold_excluded_iter = 0,
                                bool verbose = false,
                                bool progress = true) {

    const SpikeSlabPrior prior = make_spike_slab_prior(n_categories, pars.n_elem, tau2_spike, tau2_slab, inclusion_prob,
                                                       thresholds_alpha, thresholds_beta);
    if(X.n_cols != pars.n_elem) Rcpp::stop("X must have one column per parameter.");

    ExactLikelihood likelihood(data, n_categories, X);
    const SelectionSettings settings = {nsim, burnin, adaptive_stage_n_iter, hold_excluded_iter, sigma2, false,
                                        verbose, progress};
    const arma::mat no_map;     // no coordinate map: only used with prior_on_eta
    const arma::vec no_anchor;
    return selection_loop(likelihood, prior, pars, no_map, no_map, no_anchor, settings);
}

// DMH sampler with edge selection: Monte Carlo approximation of the full likelihood, spike-and-slab prior of
// the parameters
// @param data matrix of size [N x P] with the observed data
// @param pars vector of size [n_pars] with the initial values, in order [thresholds,interactions]
// @param n_categories vector of size [P] with the number of categories for each node
// @param L number of network samples per iteration
// @param inner_sampler_n_iter number of Gibbs iterations per network sample
// The other arguments and the returned list are those of cpp_core_selection_sampler
// [[Rcpp::export]]
Rcpp::List cpp_dmh_selection_sampler(const arma::mat &data,
                                const arma::vec &pars,
                                const arma::uvec &n_categories,
                                const arma::vec &tau2_spike,
                                const arma::vec &tau2_slab,
                                arma::uword nsim,
                                arma::uword burnin,
                                arma::uword L = 25000,
                                arma::uword inner_sampler_n_iter = 5,
                                arma::uword adaptive_stage_n_iter = 500,
                                double sigma2 = 1.0,
                                double inclusion_prob = 0.5,
                                double thresholds_alpha = 0.5,
                                double thresholds_beta = 0.5,
                                arma::uword hold_excluded_iter = 0,
                                bool verbose = false,
                                bool progress = true) {

    const SpikeSlabPrior prior = make_spike_slab_prior(n_categories, pars.n_elem, tau2_spike, tau2_slab, inclusion_prob,
                                                       thresholds_alpha, thresholds_beta);

    DMHLikelihood likelihood(data, n_categories, pars.n_elem, L, inner_sampler_n_iter);
    const SelectionSettings settings = {nsim, burnin, adaptive_stage_n_iter, hold_excluded_iter, sigma2, false,
                                        verbose, progress};
    const arma::mat no_map;     // no coordinate map: only used with prior_on_eta
    const arma::vec no_anchor;
    return selection_loop(likelihood, prior, pars, no_map, no_map, no_anchor, settings);
}
