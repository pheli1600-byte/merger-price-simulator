"""Estimating how sensitive consumers are to price (logit demand).

The model
---------
Each consumer picks the cereal that gives them the most utility, or buys
none at all (the "outside good"). Utility from product j in market t is

    u_ijt = delta_jt + e_ijt,   delta_jt = -alpha * price_jt + xi_j + xi_jt

where xi_j is a product fixed effect (everything about the brand that
does not change, like taste and advertising) and e_ijt is random taste
noise. With the logit assumption on e, market shares have a closed form,
and taking logs gives a straight-line regression (Berry, 1994):

    ln(s_jt) - ln(s_0t) = -alpha * price_jt + xi_j + xi_jt

Why instruments?
----------------
Brands that consumers like more for reasons we cannot see (xi_jt) can also
charge more. That makes price correlated with the error term, so ordinary
least squares underestimates how much consumers dislike high prices. We use
two-stage least squares (2SLS) with instruments that move price but are
unrelated to demand shocks (in this dataset: cost shifters and prices of the
same brand in other cities).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import INSTRUMENT_COLUMNS


@dataclass
class LogitDemand:
    alpha: float          # price sensitivity (positive number)
    alpha_se: float       # standard error of alpha
    alpha_ols: float      # the (biased) OLS estimate, for comparison
    n_obs: int


def _demean_within(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract each group's mean: this absorbs product fixed effects."""
    df = pd.DataFrame(values)
    return (df - df.groupby(groups).transform("mean")).to_numpy()


def mean_utility(df: pd.DataFrame) -> np.ndarray:
    """ln(s_j) - ln(s_0): the 'mean utility' implied by observed shares."""
    outside = 1.0 - df.groupby("market_ids")["shares"].transform("sum")
    return (np.log(df["shares"]) - np.log(outside)).to_numpy()


def estimate_logit(df: pd.DataFrame) -> LogitDemand:
    """Estimate alpha by 2SLS with product fixed effects."""
    groups = df["product_ids"].to_numpy()
    y = _demean_within(mean_utility(df).reshape(-1, 1), groups).ravel()
    x = _demean_within(df[["prices"]].to_numpy(), groups)            # n x 1
    z = _demean_within(df[INSTRUMENT_COLUMNS].to_numpy(), groups)    # n x 20

    # First stage: predict price from the instruments.
    gamma, *_ = np.linalg.lstsq(z, x, rcond=None)
    x_hat = z @ gamma
    # Second stage: regress y on predicted price.
    beta = float(np.linalg.lstsq(x_hat, y, rcond=None)[0][0])

    # Standard error (homoskedastic, with degrees-of-freedom correction
    # for the absorbed fixed effects).
    resid = y - x.ravel() * beta
    n_fe = len(np.unique(groups))
    dof = len(y) - n_fe - 1
    sigma2 = resid @ resid / dof
    se = float(np.sqrt(sigma2 / (x_hat.T @ x_hat)[0, 0]))

    beta_ols = float(np.linalg.lstsq(x, y, rcond=None)[0][0])

    return LogitDemand(alpha=-beta, alpha_se=se, alpha_ols=-beta_ols, n_obs=len(y))


def own_price_elasticities(alpha: float, prices: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Logit own-price elasticity: -alpha * p_j * (1 - s_j)."""
    return -alpha * prices * (1.0 - shares)
