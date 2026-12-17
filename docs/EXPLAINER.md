# How this project works (plain-English walkthrough)

## The question
If two cereal companies merge, how much will prices go up? HHI only looks at shares. Simulation
looks at *how consumers actually substitute* and *how firms set prices*.

## Step 1: Demand (`demand.py`)
- Every consumer either buys one cereal or buys none (the "outside good").
- Logit model trick (Berry 1994): `ln(share_j) − ln(share_outside) = −alpha × price_j + brand effect + error`.
  That's a linear regression, so we can estimate **alpha** = how much people dislike higher prices.
- **Why not just OLS?** Popular brands (high unobserved quality) can charge more. So price is
  correlated with the error, and OLS makes consumers look less price-sensitive than they are.
  We use **2SLS**: first predict price using instruments that affect price but not demand
  (cost shifters, prices of the same brand in other cities), then regress on predicted price.
- Result: alpha = 30.1 with 2SLS vs 28.9 with OLS. The direction of the change is what theory predicts.
- **Product fixed effects** are handled by subtracting each brand's average ("within" transformation).

## Step 2: Costs (`merger.py → recover_costs`)
- Firms choose prices to maximize profit across *all* their brands. The first-order condition is
  `shares + Delta × (price − cost) = 0`.
- We observe prices and shares and know alpha, so we can solve for **cost**. No cost data needed.
- Check you can explain: under logit, every brand a firm owns has the same markup,
  `1 / (alpha × (1 − firm's total share))`. A test verifies this.

## Step 3: The merger (`simulate_market`)
- A merger changes only the **ownership matrix** (which products are priced together).
- We re-solve the first-order conditions with the new ownership (scipy's `root` solver) to get new prices.
- Why prices rise: before, if Firm 1 raised a price, customers who switched to Firm 2 were lost.
  After merging, those sales are kept "in the family," so raising prices hurts less.
- Rivals raise prices a little too, because prices are *strategic complements*.
- **Efficiencies**: the slider lowers the merged firm's costs; big enough savings offset the price increase.

## Step 4: Screens (`screens.py`)
- **HHI**: sum of squared shares (same as your antitrust project).
- **Diversion ratio** (logit): when product j loses sales, the fraction going to k is `s_k / (1 − s_j)`.
- **GUPPI**: diversion to the partner's products × partner's margin ÷ own price. Around 5% is a
  common informal threshold for concern.
- **Consumer surplus**: in logit it's the "log-sum" formula, `ln(1 + Σ exp(utility)) / alpha`.

## Key finding to talk about
The ranking of mergers by HHI change and by simulated price increase is almost the same here, and
that's **because of logit's assumption**, not because HHI is always right. With logit, diversion is
proportional to share, so shares tell you everything. The one exception in the results (Firm 3 + 4 has
a smaller ΔHHI than Firm 1 + 6 but a larger price effect on the merging brands) comes from margins
and product counts. A richer model (nested logit / BLP) would break the HHI link further. That's the
next step.

## Questions an interviewer might ask
1. *Why do you need instruments?* Price is endogenous (correlated with unobserved quality).
2. *What are your instruments and why are they valid?* They shift price through cost or
   other-market conditions, but shouldn't be correlated with local demand shocks. Validity is an
   assumption you'd defend, not something you can fully test.
3. *What does IIA mean and why does it matter here?* Independence of irrelevant alternatives:
   logit forces substitution in proportion to share. It understates harm when the merging brands
   are especially close substitutes.
4. *How do you get costs without cost data?* From the pricing first-order conditions.
5. *Why did one product get a negative cost?* Logit can imply markups that are too large for
   low-price products; a symptom of the restrictive model.
6. *How would you defend this merger if you worked for the parties?* Efficiencies, a richer demand
   model, entry, or arguing the market definition is wrong.
7. *What would you do with more time?* Nested logit by cereal segment, or a random-coefficients
   model using `pyblp`; bootstrap confidence intervals on the price effects.
