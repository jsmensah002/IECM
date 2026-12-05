# Cost of CO2 Captured: varying reference plant

To compute the cost of CO2 captured, IECM needs a reference plant. A full simulation is run with capture, then the same configuration without capture, and the cost of capture is the capture plant's extra cost over that no-capture reference, per ton of CO2. For the power plants IECM holds the no-capture value on a Reference Plant screen; the 14.0-beta hydrogen plant cannot run without capture, so its reference comes from literature instead.

## Power plants (initial approach, fixed reference)

The cost of CO2 Captured (dollar/ton) can either be taken directly from the `Costs of CO2 Avoided & Captured: Cost of CO2 Captured ($/ton)` column, or derived. They produce the same result. Here `ref_coe` is the reference-plant Cost of Electricity (dollar/MWh) from IECM:

    ref_coe = 90.82   # NGCC reference-plant Cost of Electricity ($/MWh) from IECM
    ref_coe = 87.70   # PC   reference-plant Cost of Electricity ($/MWh) from IECM
    ref_coe = 94.24   # IGCC reference-plant Cost of Electricity ($/MWh) from IECM

    coe_ex = df['Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)']
    capt   = df['Costs of CO2 Avoided & Captured: CO2 Captured (lbs/kWh)']

    # units: ($/MWh / lb/kWh) x (1 MWh/1000 kWh) x (2000 lb/1 ton) = $/ton
    df['Derived Cost of CO2 Captured ($/ton)'] = ((coe_ex - ref_coe) / capt) * (1/1000) * 2000

## Hydrogen (initial approach, fixed reference)

For hydrogen, unlike the power plants, the export has no native Cost of CO2 Captured column, so it is derived:

    lev = df['Hydrogen Production Cost: Total Cost: Levelized Cost ($/lb H2)']
    ts  = df['Variable O&M Cost: CO2 T&S: O&M Cost ($/lb H2)']

    # 0.6505 $/lb H2 reference, from NETL (see note below)
    reference_plant_without_capture = 0.6505

    h2  = df['Performance Parameter: Annual H2 Production (million tonne/yr)']
    co2 = df['Performance Parameter: Annual CO2 Captured (million tonne/yr)']

    df['Cost of CO2 Captured ($/ton)'] = (lev - ts - reference_plant_without_capture) * (h2 / co2) * 2000

The 0.6505 dollar/lb H2 reference is from NETL, Comparison of Commercial State-of-Art Fossil-Based Hydrogen Production Technologies, Exhibit ES-5 (cost summary, report page 11): https://www.netl.doe.gov/projects/files/ComparisonofCommercialStateofArtFossilBasedHydrogenProductionTechnologies_041222.pdf . More detail in the hydrogen explanation.md.

### How the reference values came out

Power plants: the `ref_coe` values are the no-capture plant's Cost of Electricity. On the Reference Plant screen it is entered as `Cost of Electricity ($/MWh)`; in the Cost Summary the same quantity is reported as `Technology: Total: Revenue Required ($/MWh)`. Same value, two labels.

Verified from the export files: `Technology: Total: Revenue Required ($/MWh)` and `Costs of CO2 Avoided & Captured: Cost of Electricity ($/MWh)` are the same quantity: across the 200 rows the average difference is 0.0073 dollar/MWh. The reference is the no-capture value.

Hydrogen: 0.6505 dollar/lb H2 from NETL, since no no-capture run is possible in the 14.0 beta.

## The problem: a fixed reference creates negatives

Several inputs move the capture plant's COE, but `ref_coe` stays a single fixed value. Some of those inputs are shared with a no-capture plant (fuel, ambient temperature, cooling water rise); the rest are capture-only (removal efficiency, scrubber power). The capture-only ones belong only to the capture plant, so they correctly stay in the number. Among the shared inputs, SHAP shows fuel (gas or coal cost) as the most dominant driver across all four plants. A real no-capture plant also costs more or less with fuel, so `ref_coe` should rise and fall with fuel too, but a fixed `ref_coe` can't. So on the cheap-fuel rows the capture COE falls below `ref_coe` and the cost of capture turns negative. These negatives are a result of the fixed reference: allowing `ref_coe` to vary (next section) removes them.

## The fix: a reference that varies per row

After running the capture-configured plant, run the same plant with capture off and read its no-capture COE as `Technology: Total: Revenue Required ($/MWh)`. Fit that no-capture COE against the inputs, then recompute the cost per row.

The inputs to fit on are not fixed, they are **whatever that no-capture run actually varied**. Only varied inputs leave a shape in the data; a held-fixed input adds nothing. So the input set is per plant: a run that varied only fuel is fit on fuel alone; a run that also varied gross output or capacity factor needs those too. Rather than guess each input's transform by eye, let a search pick them (next section), then apply the chosen `feats` row by row:

    import pandas as pd
    import numpy as np
    from sklearn.linear_model import LinearRegression

    ref_df = pd.read_csv("no_capture.csv")   # the NO-CAPTURE export (inputs varied)

    # feats = the winning (column, transform) pairs from the search below
    feats = [
        ("<fuel column>",   lambda s: s),     # e.g. result of the automated search
        # ("<another input>", lambda s: 1/s),
    ]

    X   = np.column_stack([f(ref_df[c]) for c, f in feats])
    fit = LinearRegression().fit(X, ref_df["Technology: Total: Revenue Required ($/MWh)"])
    print("combined-fit R2:", fit.score(X, ref_df["Technology: Total: Revenue Required ($/MWh)"]))

    # varying reference, row by row (same features + transforms as the fit)
    df["Varying_Ref_COE $/MWh"] = fit.intercept_ + sum(
        coef * f(df[c]) for coef, (c, f) in zip(fit.coef_, feats))

    coe_ex = df["Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)"]
    capt   = df["Costs of CO2 Avoided & Captured: CO2 Captured (lbs/kWh)"]
    df["Cost of CO2 Captured, varying ref ($/ton)"] = ((coe_ex - df["Varying_Ref_COE $/MWh"]) / capt) * 2

Per plant, swap the fuel column: PC `As-Delivered Primary Fuel Cost ($/ton)`, IGCC `As-Delivered Coal Cost ($/ton)`, NGCC `Natural Gas Cost ($/mscf)`.

### Selecting inputs and transforms automatically

Picking each input's transform by eye is slow and misses the joint optimum (the best transform for one input depends on the others). The selection has two steps: (1) brute-force the transforms to get the best combined fit, then (2) decide which inputs to keep by cross-validation, not by training R-squared.

**Step 1 — search the transforms.** Try every transform combination and keep the best combined R-squared. Each fit is a 200-row regression, so even many inputs stay fast (10 inputs x 3 transforms is ~59,000 fits, a few seconds).

    import numpy as np
    from itertools import product
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_score

    transforms = {
        "s":   lambda s: s,          # linear
        "1/s": lambda s: 1.0 / s,    # economies of scale (gross output); capacity factor as 1/(s/100)
        "log": lambda s: np.log(s),  # compounding rise
    }

    inputs = [        # every input the no-capture run varied
        "<fuel column>",
        # "Gross Electrical Output (MWg)",
        # "Cooling Water Temperature Rise (°F)",
    ]
    target = "Technology: Total: Revenue Required ($/MWh)"   # no-capture COE
    y = ref_df[target].astype(float)

    def apply_tf(name, col):
        v = transforms[name](ref_df[col].astype(float))
        return v if np.all(np.isfinite(v)) else None   # skip log(neg) / div-by-0

    best = None
    for combo in product(transforms, repeat=len(inputs)):
        cols = [apply_tf(n, c) for n, c in zip(combo, inputs)]
        if any(v is None for v in cols):
            continue
        X = np.column_stack(cols)
        r2 = LinearRegression().fit(X, y).score(X, y)
        if best is None or r2 > best[0]:
            best = (r2, combo)

    r2, combo = best
    print(f"best combined (training) R2: {r2:.5f}")
    for n, c in zip(combo, inputs):
        print(f"   {c}  ->  {n}")

**Step 2 — decide inclusion by cross-validation.** Training R-squared never falls when a feature is added, so a higher combined R-squared is not evidence the feature belongs, it is arithmetic. The real test is whether an input improves the fit on rows it did not see. Compare 5-fold cross-validated R-squared with and without each input:

    cols = [apply_tf(n, c) for n, c in zip(combo, inputs)]
    full_cv = cross_val_score(LinearRegression(), np.column_stack(cols), y, cv=5, scoring="r2").mean()
    print(f"all inputs: 5-fold CV R2 = {full_cv:.5f}")
    for i, c in enumerate(inputs):
        X  = np.column_stack([v for j, v in enumerate(cols) if j != i])
        cv = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2").mean()
        print(f"   without {c:45s}: CV R2 {cv:.5f}  (change = {full_cv - cv:+.5f})")

**The rule:** keep an input if removing it lowers the cross-validated R-squared (it carries real out-of-sample signal); drop it if the CV R-squared is unchanged or rises (its training-R-squared gain was in-sample inflation only). Do not use an absolute training-R-squared cutoff: when the fit is already near 1.0 there is very little variance left, so even a genuinely useful input shows only a tiny absolute gain, the cutoff would wrongly reject it. Read the reduction in unexplained variance (1 − R-squared), or just the CV change.

Fuel always carries the fit (removing it collapses R-squared by ~0.9). The secondary inputs are plant-dependent, and this is exactly where cross-validation matters: an input whose removal costs ~0.001 of training R-squared can be real signal on one plant (CV improves, unexplained variance falls sharply) and pure in-sample inflation on another (CV flat). The CV check, not a fixed input list or an absolute threshold — makes the call, and makes it defensible: the model that generalizes best is the one kept, regardless of which has the highest in-sample R-squared.

## Verification

Put the input values from a row into IECM's no-capture plant and check the fitted `Varying_Ref_COE $/MWh` against IECM's `Technology: Total: Revenue Required ($/MWh)` for the same inputs. They should match to within a small tolerance.

## Status

The 14.0-beta hydrogen plant cannot run without capture (Absorber CO2 Removal Efficiency has a minimum of 90 percent and cannot be taken to 0), so no no-capture reference can be built and hydrogen keeps the fixed NETL baseline.

Because the hydrogen plant cannot run without capture but the power plants can, all plants' datasets keep IECM's native frozen column for consistency.

## Results: varying reference vs fixed reference

Three power plants were rebuilt with a per-row varying reference (NGCC, PC, IGCC); hydrogen keeps the fixed NETL baseline. For each, Target 3 (Cost of CO2 Captured) was trained twice on the same 200-row dataset. Once on IECM's native fixed-reference cost, once on the varying-reference cost, and SHAP was run on both. 

### 1. Negatives

Only NGCC produced negative costs under the fixed reference:

| Plant | Native (fixed) range, dollar/ton | Native negatives | Varying range, dollar/ton | Varying negatives |
|  ---- |     ------------------------     |     ----------   |    ----------------       |      ---------    |
|  NGCC |           -127 to 146            |      88 / 200    |        49 to 118          |      0 / 200      |
|  PC   |            15 to 646             |      0 / 200     |        25 to 455          |      0 / 200      |
|  IGCC |            29 to 67              |      0 / 200     |        34 to 53           |      0 / 200      |

NGCC's gas price swings wide enough that on cheap-gas rows the capture `Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)` falls below the fixed `ref_coe = 90.82`, turning the cost negative — 88 of 200 rows. PC and IGCC never go negative under the fixed reference. The varying reference removes NGCC's negatives entirely; all three plants are strictly positive.

### 2. Surrogate accuracy

Grouping the six models into **smooth** (Linear, SVR, Polynomial) and **tree** (Random Forest, XGBoost, Gradient Boost), and taking the best of each:

**Best smooth model — Polynomial (every plant):**

| Plant | Fixed Test R2 | Varying Test R2 | Fixed MAPE | Varying MAPE |
|---|---|---|---|---|
| NGCC | 0.9998 | 0.9985 | 47.8% | 0.48% |
| PC   | 0.9805 | 0.6613 | 6.66% | 23.43% |
| IGCC | 0.9995 | 0.9987 | 0.31% | 0.29% |

**Best tree model (Gradient Boost for NGCC and IGCC, XGBoost for PC):**

| Plant | Model | Fixed Test R2 | Varying Test R2 | Fixed MAPE | Varying MAPE |
|---|---|---|---|---|---|
| NGCC | Gradient Boost | 0.9841 | 0.9435 | 1352% | 2.86% |
| PC   | XGBoost        | 0.9687 | 0.5479 | 8.69% | 27.83% |
| IGCC | Gradient Boost | 0.9703 | 0.9724 | 2.59% | 1.30% |

Read per plant:

- **NGCC: a clear win on both model types.** R-squared barely moves (smooth 0.9998 to 0.9985; tree 0.9841 to 0.9435), but MAPE collapses from garbage to a few percent. The reason for the large MAPE for the fixed-reference is because the cost crosses zero (the 88 negatives): dividing the error by a near-zero true value sends MAPE to tens of percent for the smooth model (47.8%) and over a thousand for the tree model (1352%, and up to 2943% for Random Forest). Once the cost is all-positive, MAPE drops significantly (47.8% to 0.48% smooth, 1352% to 2.86% tree).
- **IGCC: neutral, both model types excellent.** R-squared holds (smooth 0.9995 to 0.9987; tree 0.9703 to 0.9724) and MAPE stays low throughout. There were no negatives to fix.
- **PC: the one plant where the varying reference costs accuracy, on both model types.** R-squared drops hard (smooth 0.98 to 0.66; tree 0.97 to 0.55) and MAPE worsens (smooth 6.7% to 23%; tree 8.7% to 28%). PC is the only plant whose no-capture run varied gross electrical output. NGCC and IGCC did not vary gross, so their varying targets stay smooth and learnable. For a fully fair comparison, gross electrical output should have been treated the same way across all three plants, so that the varying-reference targets differ only because of the plants, not because of which inputs were sampled.

Aligning the input sets in a future run would remove this confound. A fairer comparison would fix the same inputs across plants. For example, the three power plants (PC, NGCC, IGCC) share six available parameters: fuel cost, capacity factor, removal efficiency, cooling water, capture power, and gross electrical output, of which hydrogen can match three (fuel cost, capacity factor, removal efficiency), so sampling that common six for the power plants and that common three for hydrogen would make the comparison fair.

### 3. What drives the cost (SHAP)

The varying reference also changes what the cost is "about".

- **Fixed reference:** fuel dominates every plant: gas for NGCC, coal for IGCC, fuel for PC.
- **Varying reference:** the fuel driver recedes and the capture-specific drivers rise : `CO2 Removal Efficiency (%)` and `Power Requirement (% MWg)` (the Selexol / amine capture power).

For NGCC, gas stays the top driver but its dominance collapses. Its mean absolute SHAP drops about 8x and removal efficiency climbs to second. For IGCC the flip is complete: coal falls from first (mean absolute SHAP about 5.3) to third (about 0.6), and `CO2 Removal Efficiency (%)` (first) and `Power Requirement (% MWg)` (second) take over. The difference is how much each reference subtracts: IGCC's reference nets out three inputs (coal + ambient + cooling water), stripping almost all of the non-capture COE and leaving the capture block as the main signal, while NGCC's reference subtracts only gas's share, so gas stays on top.

The fixed-reference cost reads as a fuel story while the varying-reference cost reads as a capture story.
