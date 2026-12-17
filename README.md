# Merger Price-Effects Simulator

[![CI](https://github.com/pheli1600-byte/merger-price-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/pheli1600-byte/merger-price-simulator/actions/workflows/ci.yml)

HHI tells you a market is concentrated. It doesn't tell you **how much prices will go up** if two
firms merge. This project answers that question the way antitrust economists do: estimate how
consumers respond to prices, infer each firm's costs, then re-solve the pricing game with the two
firms under one owner.

It is the follow-up to my [Antitrust Market Analysis Platform](https://github.com/pheli1600-byte/antitrust-market-analysis),
which screens mergers with HHI thresholds.

![HHI vs simulated price effect](docs/hhi_vs_price.png)

## What it does

1. **Estimates demand.** A logit demand model fit by two-stage least squares (2SLS) with product
   fixed effects on 2,256 product-market observations of ready-to-eat cereal.
2. **Recovers marginal costs** from each firm's profit-maximizing pricing condition.
3. **Simulates the merger** by changing who owns which brands and solving for the new
   Bertrand-Nash prices.
4. **Compares screens to simulation:** change in HHI, GUPPI (upward pricing pressure), predicted
   price increases, and the change in consumer surplus.
5. **Lets you test efficiencies:** how much would the merged firm's costs need to fall to offset
   the price increase?

## Results

| | |
|---|---|
| Price sensitivity (alpha), 2SLS | **30.10** (SE 1.00) |
| Price sensitivity, OLS | 28.95 (biased toward zero, as expected) |
| Firm 1 + Firm 2 merger: avg. ΔHHI | 2,584 |
| Firm 1 + Firm 2: price increase on merging brands | **+6.3%** |
| Firm 1 + Firm 2: consumer surplus | **−4.2%** of cereal spending |

Every two-firm combination is ranked in [`docs/sample_output.txt`](docs/sample_output.txt).

The 2SLS estimate matches the reference value from the open-source `pyblp` package on the same
data to four decimal places; a unit test checks this.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # interactive app
python run_analysis.py        # text report + chart
pytest -q                     # 11 tests
```

## Project layout

```
mergersim/
  data.py       load the cereal data
  demand.py     logit demand, 2SLS estimation
  merger.py     cost recovery and post-merger price equilibrium
  screens.py    HHI, diversion ratios, GUPPI
  analysis.py   run across all 94 markets, compare all firm pairs
app.py          Streamlit front end
run_analysis.py command-line report
tests/          unit tests (math checks + end-to-end)
docs/EXPLAINER.md  plain-English walkthrough of the economics and code
```

## Limitations

- **Logit substitution is restrictive.** It assumes a customer leaving one cereal switches to
  others in proportion to their market shares. That is why HHI and simulated price effects line up
  so closely here. A nested logit or random-coefficients (BLP) model would let close substitutes
  (say, two kids' cereals) matter more, and is the natural next step.
- Costs are inferred, not observed; one of 2,256 product-markets implies a slightly negative cost.
- Static model: no entry, repositioning, or coordinated effects.

## Data

Nevo (2000), *A Practitioner's Guide to Estimation of Random-Coefficients Logit Models of
Demand*, Journal of Economics & Management Strategy. This is a teaching dataset built to resemble
real supermarket scanner data, distributed with the MIT-licensed
[`pyblp`](https://github.com/jeffgortmaker/pyblp) package. Firm identities are anonymized.

## License

MIT
