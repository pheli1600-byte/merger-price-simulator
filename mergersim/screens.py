"""Quick screening tools that agencies use before a full simulation.

HHI looks only at market shares. Upward Pricing Pressure (UPP) and GUPPI,
introduced in the 2010 Horizontal Merger Guidelines and still used under
the 2023 Guidelines, look at how closely the two firms compete: how many
customers would switch from one to the other (diversion) and how
profitable those customers are (margins).
"""

import numpy as np


def hhi(firm_shares: dict[int, float]) -> float:
    """HHI on a 0-10,000 scale, with shares measured among inside goods."""
    total = sum(firm_shares.values())
    return sum((100.0 * s / total) ** 2 for s in firm_shares.values())


def firm_shares(shares: np.ndarray, owners: np.ndarray) -> dict[int, float]:
    return {int(f): float(shares[owners == f].sum()) for f in np.unique(owners)}


def hhi_change(shares: np.ndarray, owners: np.ndarray, merging: tuple[int, int]) -> tuple[float, float]:
    a, b = merging
    pre = firm_shares(shares, owners)
    post = firm_shares(shares, np.where(np.isin(owners, [a, b]), a, owners))
    return hhi(pre), hhi(post) - hhi(pre)


def logit_diversion(shares: np.ndarray, j: int, k: int) -> float:
    """Share of product j's lost sales that go to product k when j's price rises.

    Under logit, customers leaving j spread out in proportion to the other
    products' shares (including the outside good).
    """
    return shares[k] / (1.0 - shares[j])


def guppi(
    prices: np.ndarray,
    costs: np.ndarray,
    shares: np.ndarray,
    owners: np.ndarray,
    merging: tuple[int, int],
) -> np.ndarray:
    """GUPPI for each product of the merging firms (NaN for other products).

    GUPPI_j = sum over partner's products k of  D_jk * (p_k - c_k) / p_j

    Rule of thumb used in practice: GUPPI under about 5% rarely raises concern.
    """
    a, b = merging
    out = np.full(len(prices), np.nan)
    for j in range(len(prices)):
        if owners[j] not in (a, b):
            continue
        partner = b if owners[j] == a else a
        total = 0.0
        for k in np.where(owners == partner)[0]:
            total += logit_diversion(shares, j, k) * (prices[k] - costs[k])
        out[j] = total / prices[j]
    return out
