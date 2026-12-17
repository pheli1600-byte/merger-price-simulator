import numpy as np
import pytest

from mergersim import estimate_logit, load_cereal, run_merger
from mergersim.merger import recover_costs, share_jacobian, simulate_market
from mergersim.screens import hhi, hhi_change, logit_diversion


@pytest.fixture(scope="module")
def data():
    return load_cereal()


@pytest.fixture(scope="module")
def demand(data):
    return estimate_logit(data)


def test_alpha_matches_reference(demand):
    # Reference: pyblp's one-step 2SLS logit with product fixed effects on the
    # same data gives a price coefficient of -30.0978.
    assert demand.alpha == pytest.approx(30.0978, abs=1e-3)


def test_iv_corrects_ols_bias(demand):
    # Price is correlated with unobserved quality, so OLS understates alpha.
    assert demand.alpha > demand.alpha_ols


def test_jacobian_matches_finite_differences():
    alpha = 10.0
    delta = np.array([0.5, -0.2, 0.1])
    prices = np.array([1.0, 1.2, 0.9])

    def shares(p):
        e = np.exp(delta - alpha * (p - prices))
        return e / (1 + e.sum())

    s = shares(prices)
    numeric = np.zeros((3, 3))
    h = 1e-6
    for k in range(3):
        dp = np.zeros(3)
        dp[k] = h
        numeric[:, k] = (shares(prices + dp) - shares(prices - dp)) / (2 * h)
    np.testing.assert_allclose(share_jacobian(alpha, s), numeric, rtol=1e-5)


def test_single_product_markup_formula():
    # A single-product logit firm's markup is 1 / (alpha * (1 - s)).
    alpha, p, s = 20.0, np.array([0.15]), np.array([0.3])
    c = recover_costs(alpha, p, s, np.array([1]))
    assert p[0] - c[0] == pytest.approx(1 / (alpha * (1 - s[0])))


def test_multiproduct_firm_has_equal_markups():
    # Under logit, all products of one firm carry the same markup:
    # 1 / (alpha * (1 - firm's total share)).
    alpha = 25.0
    prices = np.array([0.10, 0.14, 0.12, 0.11])
    shares = np.array([0.10, 0.05, 0.08, 0.12])
    owners = np.array([1, 1, 2, 2])
    markups = prices - recover_costs(alpha, prices, shares, owners)
    assert markups[0] == pytest.approx(markups[1])
    assert markups[0] == pytest.approx(1 / (alpha * (1 - 0.15)))


def test_merger_raises_prices_and_lowers_consumer_surplus():
    alpha = 25.0
    prices = np.array([0.10, 0.14, 0.12, 0.11])
    shares = np.array([0.10, 0.05, 0.08, 0.12])
    owners = np.array([1, 2, 3, 4])
    res = simulate_market(alpha, prices, shares, owners, (1, 2))
    assert res.converged
    assert (res.post_prices[:2] > prices[:2]).all()       # merging firms raise prices
    assert (res.post_prices[2:] >= prices[2:] - 1e-12).all()  # rivals follow (prices are strategic complements)
    assert res.consumer_surplus_change < 0


def test_no_merger_means_no_change():
    alpha = 25.0
    prices = np.array([0.10, 0.14, 0.12])
    shares = np.array([0.10, 0.05, 0.08])
    owners = np.array([1, 2, 3])
    # "Merging" a firm with itself changes nothing.
    res = simulate_market(alpha, prices, shares, owners, (1, 1))
    np.testing.assert_allclose(res.post_prices, prices, rtol=1e-8)


def test_large_efficiency_can_offset_price_increase():
    alpha = 25.0
    prices = np.array([0.10, 0.14, 0.12])
    shares = np.array([0.10, 0.05, 0.08])
    owners = np.array([1, 2, 3])
    no_eff = simulate_market(alpha, prices, shares, owners, (1, 2))
    big_eff = simulate_market(alpha, prices, shares, owners, (1, 2), cost_efficiency=0.30)
    assert (big_eff.post_prices < no_eff.post_prices).all()
    assert big_eff.consumer_surplus_change > no_eff.consumer_surplus_change


def test_hhi_basics():
    assert hhi({1: 1.0}) == pytest.approx(10_000)
    assert hhi({1: 0.5, 2: 0.5}) == pytest.approx(5_000)
    # delta HHI from merging two firms equals 2 * a * b (shares in percent)
    shares = np.array([0.3, 0.2, 0.5])
    owners = np.array([1, 2, 3])
    _, d = hhi_change(shares, owners, (1, 2))
    assert d == pytest.approx(2 * 30 * 20)


def test_logit_diversion_sums_with_outside_good():
    shares = np.array([0.2, 0.3, 0.1])
    total_to_inside = sum(logit_diversion(shares, 0, k) for k in (1, 2))
    to_outside = (1 - shares.sum()) / (1 - shares[0])
    assert total_to_inside + to_outside == pytest.approx(1.0)


def test_full_run_converges_everywhere(data, demand):
    summary = run_merger(data, demand, (1, 2))
    assert summary.markets["converged"].all()
    assert len(summary.markets) == 94
    assert (summary.markets["avg_pct_price_change"] > 0).all()
