"""Loading the cereal dataset.

The data is the teaching dataset from Nevo (2000), "A Practitioner's Guide to
Estimation of Random-Coefficients Logit Models of Demand." It was built to
look like real supermarket scanner data for ready-to-eat cereal: 24 brands
sold in 94 markets (a market is one city in one quarter). Firm names are
anonymized as numbers. It is distributed with the open-source `pyblp`
package (MIT license).
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "cereal_products.csv"

INSTRUMENT_COLUMNS = [f"demand_instruments{i}" for i in range(20)]


def load_cereal(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the product-level cereal data.

    Each row is one product (brand) in one market. Key columns:
      market_ids  - city + quarter, e.g. "C01Q1"
      firm_ids    - which company owns the brand
      product_ids - the brand
      shares      - share of the *whole* potential market buying this brand
                    (the rest of the market buys no cereal: the "outside good")
      prices      - price per serving, in dollars
    """
    df = pd.read_csv(path)
    df["firm_ids"] = df["firm_ids"].astype(int)
    return df


def firm_label(firm_id: int) -> str:
    return f"Firm {firm_id}"
