"""Run a merger across every market and summarize the results."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .demand import LogitDemand
from .merger import simulate_market
from .screens import guppi, hhi_change


@dataclass
class MergerSummary:
    products: pd.DataFrame   # one row per product per market
    markets: pd.DataFrame    # one row per market


def run_merger(
    df: pd.DataFrame,
    demand: LogitDemand,
    merging: tuple[int, int],
    cost_efficiency: float = 0.0,
) -> MergerSummary:
    product_rows, market_rows = [], []
    for market_id, m in df.groupby("market_ids", sort=True):
        prices = m["prices"].to_numpy()
        shares = m["shares"].to_numpy()
        owners = m["firm_ids"].to_numpy()

        res = simulate_market(demand.alpha, prices, shares, owners, merging, cost_efficiency)
        g = guppi(prices, res.costs, shares, owners, merging)
        hhi_pre, d_hhi = hhi_change(shares, owners, merging)

        product_rows.append(pd.DataFrame({
            "market_ids": market_id,
            "product_ids": m["product_ids"].to_numpy(),
            "firm_ids": owners,
            "merging": np.isin(owners, merging),
            "pre_price": prices,
            "post_price": res.post_prices,
            "pct_price_change": res.pct_price_change,
            "pre_share": shares,
            "post_share": res.post_shares,
            "margin": (prices - res.costs) / prices,
            "guppi": g,
        }))
        w = shares / shares.sum()
        market_rows.append({
            "market_ids": market_id,
            "hhi_pre": hhi_pre,
            "delta_hhi": d_hhi,
            "avg_pct_price_change": float(np.sum(w * res.pct_price_change)),
            "avg_pct_price_change_merging": float(
                np.average(res.pct_price_change[np.isin(owners, merging)],
                           weights=shares[np.isin(owners, merging)])
            ),
            "cs_change_pct_of_spending": 100.0 * res.consumer_surplus_change / float(prices @ shares),
            "converged": res.converged,
        })

    return MergerSummary(products=pd.concat(product_rows, ignore_index=True),
                         markets=pd.DataFrame(market_rows))


def compare_all_pairs(df: pd.DataFrame, demand: LogitDemand) -> pd.DataFrame:
    """Run every possible two-firm merger and rank them by predicted harm.

    This shows the main lesson of the project: the merger with the biggest
    HHI increase is not always the one with the biggest price increase.
    """
    firms = sorted(df["firm_ids"].unique())
    rows = []
    for i, a in enumerate(firms):
        for b in firms[i + 1:]:
            s = run_merger(df, demand, (a, b))
            rows.append({
                "merger": f"Firm {a} + Firm {b}",
                "avg_delta_hhi": s.markets["delta_hhi"].mean(),
                "avg_post_hhi": (s.markets["hhi_pre"] + s.markets["delta_hhi"]).mean(),
                "avg_price_change_merging_pct": s.markets["avg_pct_price_change_merging"].mean(),
                "avg_price_change_all_pct": s.markets["avg_pct_price_change"].mean(),
                "median_guppi_pct": 100 * s.products["guppi"].median(),
            })
    return pd.DataFrame(rows).sort_values("avg_price_change_all_pct", ascending=False).reset_index(drop=True)
