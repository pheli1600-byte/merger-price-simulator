"""Simulating a merger: what happens to prices when two firms combine?

Supply side (Bertrand-Nash pricing)
-----------------------------------
Each firm sets the prices of all its products to maximize total profit.
The first-order conditions for all products stack into one vector equation:

    s(p) + Delta(p) (p - c) = 0,   Delta_jk = O_jk * ds_k/dp_j

O is the "ownership matrix": O_jk = 1 if products j and k have the same
owner. This is the key to merger simulation:

1. Before the merger, we see prices and shares, and we know alpha. So we
   can back out each product's marginal cost c from the equation above.
2. A merger only changes O (the merging firms' products now share an owner).
3. Holding costs and demand fixed, we solve the equation again for the new
   equilibrium prices.

Why prices go up: before the merger, if Firm A raised a price, some customers
switched to Firm B and A lost them. After the merger, those customers are
still "in the family," so raising prices is less costly.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import root


def logit_shares(delta: np.ndarray) -> np.ndarray:
    expd = np.exp(delta)
    return expd / (1.0 + expd.sum())


def share_jacobian(alpha: float, shares: np.ndarray) -> np.ndarray:
    """D[j, k] = d s_j / d p_k for logit demand."""
    jac = alpha * np.outer(shares, shares)
    np.fill_diagonal(jac, -alpha * shares * (1.0 - shares))
    return jac


def ownership_matrix(owners: np.ndarray) -> np.ndarray:
    return (owners[:, None] == owners[None, :]).astype(float)


def recover_costs(alpha: float, prices: np.ndarray, shares: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """Back out marginal costs from the pre-merger pricing conditions."""
    delta = ownership_matrix(owners) * share_jacobian(alpha, shares).T
    markups = -np.linalg.solve(delta, shares)
    return prices - markups


@dataclass
class MarketResult:
    pre_prices: np.ndarray
    post_prices: np.ndarray
    pre_shares: np.ndarray
    post_shares: np.ndarray
    costs: np.ndarray
    owners_pre: np.ndarray
    owners_post: np.ndarray
    consumer_surplus_change: float   # per potential consumer, $ per serving-equivalent
    converged: bool

    @property
    def pct_price_change(self) -> np.ndarray:
        return 100.0 * (self.post_prices / self.pre_prices - 1.0)


def simulate_market(
    alpha: float,
    prices: np.ndarray,
    shares: np.ndarray,
    owners: np.ndarray,
    merging_firms: tuple[int, int],
    cost_efficiency: float = 0.0,
) -> MarketResult:
    """Simulate a merger in one market.

    cost_efficiency: fraction by which the merged firm's marginal costs fall
    (e.g. 0.05 = 5% lower costs from combining operations). Efficiencies push
    prices back down and are the main argument merging parties make.
    """
    a, b = merging_firms
    costs = recover_costs(alpha, prices, shares, owners)

    owners_post = np.where(np.isin(owners, [a, b]), a, owners)
    merged = owners_post == a
    costs_post = np.where(merged, costs * (1.0 - cost_efficiency), costs)

    # Mean utility at current prices, so we can recompute shares at any price.
    outside = 1.0 - shares.sum()
    delta0 = np.log(shares) - np.log(outside)
    omega = ownership_matrix(owners_post)

    def shares_at(p):
        return logit_shares(delta0 - alpha * (p - prices))

    def foc(p):
        s = shares_at(p)
        return s + (omega * share_jacobian(alpha, s).T) @ (p - costs_post)

    sol = root(foc, prices, method="hybr")
    post_prices = sol.x
    post_shares = shares_at(post_prices)

    # Consumer surplus in the logit model is the "log-sum" of utilities.
    v_pre = delta0
    v_post = delta0 - alpha * (post_prices - prices)
    cs_change = (np.log1p(np.exp(v_post).sum()) - np.log1p(np.exp(v_pre).sum())) / alpha

    return MarketResult(
        pre_prices=prices,
        post_prices=post_prices,
        pre_shares=shares,
        post_shares=post_shares,
        costs=costs,
        owners_pre=owners,
        owners_post=owners_post,
        consumer_surplus_change=float(cs_change),
        converged=bool(sol.success),
    )
