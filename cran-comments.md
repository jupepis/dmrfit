## Update

Version 0.2.0 brings the Bayesian methods in line with the revised accompanying paper.

* `dmrfit_bayes(method = "core")` samples a new posterior: the pseudo-likelihood alone is rescaled, and the prior is
  placed on the rescaled parameters.
* The Godambe-Huber-White covariance is estimated under the fitted model by default, with the new argument `ghw`
  (`ghw = "sample"` gives the estimate of version 0.1.x).
* The argument `scale` of `dmrfit_bayes()` and its method `"adacore"` are removed.
* Bug fixes: a constant column no longer terminates the R session, and networks of two variables or with fewer response
  patterns than parameters can be fitted.

## Test environments

* local: macOS 27.2 (aarch64), R 4.5.2
* GitHub Actions: Windows (R release), Ubuntu (R devel, release, oldrel-1)
* win-builder: R devel

## R CMD check results

0 errors | 0 warnings | 1 note

* Possibly invalid URL: https://orcid.org/0000-0001-5204-3326 (status 403). The link is correct, and the server refuses
  automated requests.

## Reverse dependencies

There are no reverse dependencies.
