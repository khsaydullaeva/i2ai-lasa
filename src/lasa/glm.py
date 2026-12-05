"""Sign-constrained, range-capped Poisson regression (scikit-learn compatible).

Why: host-level factors (trip cost, tourism, safety) are identified from very few
host cities. An ordinary GLM can give them the wrong sign or extrapolate wildly
for a candidate outside the training range (e.g. Madrid's safety score is above
every past host). Here:
  * coefficients obey domain-knowledge signs from the client documents
    (pilot doc Table 1): cost and visa burden can only lower attendance;
    tourism appeal, safety, host country and same region can only raise it;
  * at prediction time every feature is clipped to the range seen in in-person /
    hybrid training congresses, and the combined host-appeal effect is capped
    at the best / worst past host - so the model never promises more than
    LASA has actually experienced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin

SIGNS = {  # +1 can only raise attendance, -1 can only lower it, 0 free
    "log_dist_c": -1, "log_cost_c": -1, "log_travel_c": -1, "log_stay_c": -1, "visa_lvl_c": -1, "visa_x_onsite": -1, "stress": -1,
    "is_host_country": +1, "host_x_small": +1, "same_region_x_onsite": 0, "region_x_small": +1,
    "tourism_c": +1, "safety_c": +1,
    # public factors that vary by member country
    "stops_c": -1, "advisory_c": -1, "safety_gap": -1, "travel_x_lowinc": -1,
    "fx_shock": +1, "tourism_x_far": +1, "is_subm": 0,
}
# Host-level factors: same value for every member country at a congress, so they are
# learned only from the handful of past hosts -> stronger penalty and a combined cap.
HOST_APPEAL = ("tourism_c", "safety_c", "log_stay_c")


class ConstrainedPoisson(BaseEstimator, RegressorMixin):
    def __init__(self, alpha: float = 0.01, host_alpha: float | None = None,
                 onsite_col: str = "fmt_virtual"):
        self.alpha = alpha
        self.host_alpha = host_alpha
        self.onsite_col = onsite_col

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        self.cols_ = list(X.columns)
        A = X.values.astype(float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.mu_, self.sd_ = A.mean(0), A.std(0) + 1e-9
        Z = (A - self.mu_) / self.sd_
        n = w.sum()
        ha = self.alpha if self.host_alpha is None else self.host_alpha
        pen = np.array([ha if c in HOST_APPEAL else self.alpha for c in self.cols_])

        def f(theta):
            b0, b = theta[0], theta[1:]
            eta = b0 + Z @ b
            m = np.exp(eta)
            loss = (w * (m - y * eta)).sum() / n + 0.5 * (pen * b ** 2).sum()
            r = w * (m - y) / n
            return loss, np.concatenate([[r.sum()], Z.T @ r + pen * b])

        bounds = [(None, None)] + [(0, None) if SIGNS.get(c, 0) > 0 else (None, 0) if SIGNS.get(c, 0) < 0
                                   else (None, None) for c in self.cols_]
        res = minimize(f, np.zeros(len(self.cols_) + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 5000})
        self.intercept_, self.coef_std_ = res.x[0], res.x[1:]
        self.coef_ = self.coef_std_ / self.sd_          # per raw unit (for explanations)
        onsite = X[self.onsite_col].values == 0 if self.onsite_col in X else np.ones(len(X), bool)
        self.lo_, self.hi_ = A[onsite].min(0), A[onsite].max(0)
        h = self._appeal(Z)[onsite]
        self.appeal_lo_, self.appeal_hi_ = (h.min(), h.max()) if len(h) else (0.0, 0.0)
        return self

    def _appeal(self, Z):
        idx = [i for i, c in enumerate(self.cols_) if c in HOST_APPEAL]
        return Z[:, idx] @ self.coef_std_[idx] if idx else np.zeros(len(Z))

    def predict(self, X: pd.DataFrame):
        A = X[self.cols_].values.astype(float)
        onsite = X[self.onsite_col].values == 0 if self.onsite_col in X else np.ones(len(X), bool)
        A[onsite] = np.clip(A[onsite], self.lo_, self.hi_)
        Z = (A - self.mu_) / self.sd_
        eta = self.intercept_ + Z @ self.coef_std_
        h = self._appeal(Z)
        eta += np.where(onsite, np.clip(h, self.appeal_lo_, self.appeal_hi_) - h, 0.0)
        return np.exp(eta)
