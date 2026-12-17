"""Command-line report: estimate demand, simulate every merger, save a chart.

Run with:  python run_analysis.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mergersim import compare_all_pairs, estimate_logit, load_cereal

OUT = Path(__file__).resolve().parent / "docs"


def main() -> None:
    df = load_cereal()
    demand = estimate_logit(df)
    print(f"Price sensitivity (alpha): 2SLS {demand.alpha:.2f} (SE {demand.alpha_se:.2f}), OLS {demand.alpha_ols:.2f}")

    table = compare_all_pairs(df, demand)
    print("\nAll two-firm mergers, ranked by predicted average price increase:\n")
    print(table.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(table["avg_delta_hhi"], table["avg_price_change_merging_pct"], color="#2563eb")
    for i, r in table.reset_index(drop=True).iterrows():
        ax.annotate(r["merger"].replace("Firm ", "F"), (r["avg_delta_hhi"], r["avg_price_change_merging_pct"]),
                    textcoords="offset points", xytext=(6, 4 if i % 2 == 0 else -11), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Average change in HHI (log scale)")
    ax.set_ylabel("Predicted price increase, merging brands (%)")
    ax.set_title("Concentration screen vs. simulated price effect")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "hhi_vs_price.png", dpi=150)
    print(f"\nSaved chart to {OUT / 'hhi_vs_price.png'}")


if __name__ == "__main__":
    main()
