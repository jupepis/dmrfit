# dmrfit 0.2.0

* `dmrfit_bayes(method = "core")` now targets the CoRe posterior of the revised paper: only the
  pseudo-likelihood is rescaled, around the maximum pseudo-likelihood estimate, and the prior is placed on the
  rescaled parameters. Before, the whole pseudo-posterior was rescaled around its mode. Draws differ from 0.1.x.
* The `scale` argument of `dmrfit_bayes()` has been removed, together with `"mch"` and `"rm"`.
* New argument `ghw` of `dmrfit()` and `dmrfit_bayes()`. The default, `ghw = "model"`, estimates the
  Godambe-Huber-White covariance under the fitted model, from simulated observations (`control = list(mc_draws,
  mc_gibbs_iter)`); it replaces the estimate from the observed data, available with `ghw = "sample"`. Standard errors,
  intervals and Bayes factors of `dmrfit()` differ from 0.1.x, and now depend on `seed`.
* Fits with fewer unique response patterns than parameters no longer fail with "Optimization failed".
* `dmrfit()` and `dmrfit_bayes()` now fit networks of two variables, which failed with an error about the number of rows.
  A single variable and a `control$mc_draws` not larger than the number of parameters stop with a clear message.
* `dmrfit_bayes()` now keeps `nsim = 5000` draws by default (was 1000), and its default `burnin` grows with the number of
  parameters, `max(1000, 15 * d)` (was 1000). Since the adaptation stops after burn-in, a short burn-in leaves larger
  networks badly tuned. New warnings are given for a `burnin` below this value and for an acceptance rate after burn-in
  outside 0.4 to 0.8. With `method = "dmh"` the default run takes about three times longer.
* The Savage-Dickey Bayes factors of `dmrfit()` come from the new CoRe posterior, the one `dmrfit_bayes()` samples by
  default. The importance sampling proposal is centered at its Laplace approximation.
* The sampler of `dmrfit_bayes()` adapts its step size and preconditioner during burn-in only, and keeps them fixed for
  the draws that are kept. Before, the adaptation never stopped.
* `dmrfit_bayes(method = "adacore")` has been removed. Use `method = "core"`, the default.
* `dmrfit()` and `dmrfit_bayes()` now stop with an error naming the column(s) when a variable is constant after
  listwise deletion. Before, a constant column terminated the R session. They also stop with a clear message when no
  rows are left after listwise deletion.
* Factor, character and other non-numeric columns now give an error that names them, instead of
  `'x' must be numeric or complex`.

# dmrfit 0.1.1

* Constrained fits, `dmrfit(data, structure = )`, no longer fail and return NULL ("Optimization failed") for some
  network structures. The trust-region step is now computed on the free parameters only (the thresholds and the
  interactions present in the structure). Unconstrained fits are unchanged.
* `dmrfit_bayes()`: the default initial step size of the adaptive FisherMALA sampler is now `sigma2 = 1.0` (was 0.1),
  the value used in Arena and Marsman (2026). The step size adapts during the burn-in, so the target distribution is
  unchanged, but the draws for a given seed differ from version 0.1.0.
* The Savage-Dickey Bayes factors of `dmrfit()` and `dmrfit_bayes()` are now more stable across seeds: when few
  posterior draws lie near zero, the density at zero is estimated from a normal approximation of the draws, instead of
  a kernel estimate from those few draws or a floor. The estimator used for each
  interaction is in `savage_dickey$density_at_zero`, and `summary()` reports how many Bayes factors use the normal
  approximation.
* Fixes the compiler warnings (-Wself-assign-overloaded) reported on macOS.

# dmrfit 0.1.0

* First CRAN release.
