# Cost of CO2 Captured: varying reference plant

To compute the cost of CO2 captured, IECM needs a reference plant. A full simulation is run with capture, then the same configuration without capture, and the cost of capture is the capture plant's extra cost over that no-capture reference, per ton of CO2. For the power plants IECM holds the no-capture value on a Reference Plant screen; the 14.0-beta hydrogen plant cannot run without capture, so its reference comes from literature instead.

## Power plants (initial approach, fixed reference)

The cost of CO2 Captured (dollar/ton) can either be taken directly from the `Costs of CO2 Avoided & Captured: Cost of CO2 Captured ($/ton)` column, or derived. They produce the same result. Here `ref_coe` is the reference-plant Cost of Electricity (dollar/MWh) from IECM:

    coe_ex = df['Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)']
    capt   = df['Costs of CO2 Avoided & Captured: CO2 Captured (lbs/kWh)']

    # units: ($/MWh / lb/kWh) x (1 MWh/1000 kWh) x (2000 lb/1 ton) = $/ton
    df['Derived Cost of CO2 Captured ($/ton)'] = ((coe_ex - ref_coe) / capt) * (1/1000) * 2000

`ref_coe` is the single no-capture Cost of Electricity (dollar/MWh) IECM reports for each plant's reference screen.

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

Several inputs move the capture plant's COE, but `ref_coe` stays a single fixed value. Some of those inputs are shared with a no-capture plant (fuel, cooling water); the rest are capture-only (removal efficiency, scrubber power). The capture-only ones belong only to the capture plant, so they correctly stay in the number. The trouble is the shared inputs: a real no-capture plant also costs more or less with fuel, so `ref_coe` should rise and fall with fuel too, but a fixed `ref_coe` can't.

How badly this bites depends on how fuel-driven each plant's COE is. SHAP on the fixed-reference cost shows NGCC is strongly gas-driven (natural gas about 62 percent of the attribution): its COE swings wide with gas price, so on cheap-gas rows the capture COE falls below the fixed `ref_coe` and the cost of capture turns negative. PC and IGCC are capacity-factor-driven, with fuel a secondary lever (about 12 percent and 19 percent), so their COE moves far less with fuel and they almost never cross below the fixed reference. Allowing `ref_coe` to vary per row (two sections down) removes the negatives where they occur.

### Why IECM's reference-plant uncertainty does not fix this

IECM does let you put uncertainty on the reference-plant Cost of Electricity. The Reference Plant screen has an uncertainty option, and the Uncertainty Editor offers the usual distributions (Normal, Lognormal, Triangular, Uniform, User-defined). But that only samples the reference COE from an independent distribution. It does not tie the reference to the capture plant's fuel or capacity factor, so in any given Monte Carlo row the sampled reference COE is unrelated to that row's operating point. The negatives come from the shared inputs failing to cancel, which is a correlation requirement: the reference has to move with fuel in the same row. An independently sampled reference cannot provide that, so it does not remove the negatives. A reference that tracks the operating conditions has to be built externally, which is what the next section does.

## The fix: a reference that varies per row

After running the capture-configured plant, run the same plant with capture off and read its no-capture COE as `Technology: Total: Revenue Required ($/MWh)`. Fit that no-capture COE against the inputs, then recompute the cost per row.

The inputs to fit on are whatever the no-capture run actually varied: only varied inputs leave a shape in the data, and a held-fixed input adds nothing. With the plants now sampled on a common input set (see Results), the no-capture runs for all three power plants vary the same three inputs: fuel cost, capacity factor, and cooling-water temperature drop (removal efficiency and scrubber power exist only with capture). The transform search below picks the same winning transforms on every plant, fuel linear, capacity factor as `1/s`, cooling-water temperature drop as `log`, giving combined-fit R-squared of 0.9996 to 0.9999:

    import pandas as pd
    import numpy as np
    from sklearn.linear_model import LinearRegression

    ref_df = pd.read_csv("no_capture.csv")   # the NO-CAPTURE export (inputs varied)

    feats = [
        ("<fuel column>",                       lambda s: s),      # linear
        ("Capacity Factor (%)",                 lambda s: 1/s),    # economies of scale
        ("Cooling Water Temperature Drop (°F)", lambda s: np.log(s)),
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

Per plant, swap the fuel column: PC and IGCC use `Total Delivered Cost (as-fired) ($/ton)`, NGCC uses `Natural Gas Cost ($/mscf)`.

### Selecting inputs and transforms automatically

Picking each input's transform by eye is slow and misses the joint optimum (the best transform for one input depends on the others). The selection has two steps: (1) brute-force the transforms to get the best combined fit, then (2) decide which inputs to keep by cross-validation, not by training R-squared.

**Step 1: search the transforms.** Try every transform combination and keep the best combined R-squared. Each fit is a 200-row regression, so even many inputs stay fast (10 inputs x 3 transforms is about 59,000 fits, a few seconds).

    import numpy as np
    from itertools import product
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_score

    transforms = {
        "s":   lambda s: s,          # linear
        "1/s": lambda s: 1.0 / s,    # economies of scale; capacity factor as 1/(s/100)
        "log": lambda s: np.log(s),  # compounding rise
    }

    inputs = [        # every input the no-capture run varied
        "<fuel column>",
        "Capacity Factor (%)",
        "Cooling Water Temperature Drop (°F)",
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

**Step 2: decide inclusion by cross-validation.** Training R-squared never falls when a feature is added, so a higher combined R-squared is not evidence the feature belongs, it is arithmetic. The real test is whether an input improves the fit on rows it did not see. Compare 5-fold cross-validated R-squared with and without each input:

    cols = [apply_tf(n, c) for n, c in zip(combo, inputs)]
    full_cv = cross_val_score(LinearRegression(), np.column_stack(cols), y, cv=5, scoring="r2").mean()
    print(f"all inputs: 5-fold CV R2 = {full_cv:.5f}")
    for i, c in enumerate(inputs):
        X  = np.column_stack([v for j, v in enumerate(cols) if j != i])
        cv = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2").mean()
        print(f"   without {c:45s}: CV R2 {cv:.5f}  (change = {full_cv - cv:+.5f})")

**The rule:** keep an input if removing it lowers the cross-validated R-squared (it carries real out-of-sample signal); drop it if the CV R-squared is unchanged or rises (its training-R-squared gain was in-sample inflation only). Do not use an absolute training-R-squared cutoff: when the fit is already near 1.0 there is very little variance left, so even a genuinely useful input shows only a tiny absolute gain, and the cutoff would wrongly reject it. Read the reduction in unexplained variance (1 - R-squared), or just the CV change.

What carries the fit is plant-dependent. For the gas plant (NGCC) fuel carries it: natural gas price alone explains R-squared about 0.98 of the no-capture COE, and removing it collapses the fit. For the coal plants (PC, IGCC) capacity factor carries it instead (single-input R-squared about 0.78 to 0.85): coal is cheap, so fuel is a small share of COE, and utilization, which is fixed cost spread over output and hence the `1/s` transform, dominates. Cooling-water temperature drop is negligible everywhere (R-squared about 0.00 to 0.03). This split is exactly where cross-validation matters, and it also explains the negatives: NGCC's fuel-driven COE swings wide enough to cross the fixed reference, while the capacity-driven coal plants barely do.

## Verification

Put the input values from a row into IECM's no-capture plant and check the fitted `Varying_Ref_COE $/MWh` against IECM's `Technology: Total: Revenue Required ($/MWh)` for the same inputs. They should match to within a small tolerance.

## Status

The 14.0-beta hydrogen plant cannot run without capture (Absorber CO2 Removal Efficiency has a minimum of 90 percent and cannot be taken to 0), so no no-capture reference can be built and hydrogen keeps the fixed NETL baseline. Because the hydrogen plant cannot run without capture but the power plants can, all plants' datasets also keep IECM's native frozen column for consistency.

The three power plants (PC, NGCC, IGCC) have now been re-run on a common input set: fuel cost, capacity factor, removal efficiency, cooling-water temperature drop, and capture power. The varying-reference comparison below is therefore no longer confounded by which inputs each plant sampled (the earlier runs varied gross electrical output on PC only). Hydrogen matches the three inputs it shares (fuel cost, capacity factor, removal efficiency).

## Results: varying reference vs fixed reference

The three power plants were rebuilt with a per-row varying reference on the common input set; hydrogen keeps the fixed NETL baseline. For each, Target 3 (Cost of CO2 Captured) was trained twice on the same 200-row dataset, once on IECM's native fixed-reference cost, and once on the varying-reference cost. SHAP was run on both.

### 1. Negatives

| Plant | Fixed range, dollar/ton | Fixed negatives | Varying range, dollar/ton | Varying negatives |
|  ---- |  ---------------------  |  ------------   |  ----------------------   |  --------------   |
|  NGCC |      -145 to 214        |    67 / 200     |        48 to 187          |      0 / 200      |
|  PC   |        15 to 113        |     0 / 200     |        40 to 97           |      0 / 200      |
|  IGCC |        -3 to 94         |     1 / 200     |        22 to 65           |      0 / 200      |

### 2. Surrogate accuracy

Grouping the six models into smooth (Linear, SVR, Polynomial) and tree (Random Forest, XGBoost, Gradient Boost), best of each:

**Best smooth model (Polynomial):**

| Plant | Fixed Test R2 | Varying Test R2 | Fixed MAPE | Varying MAPE |
|---|---|---|---|---|
| NGCC | 0.9999 | 0.9998 | 1.90% | 0.30% |
| PC   | 0.9981 | 0.9952 | 1.00% | 1.04% |
| IGCC | 0.9994 | 0.9989 | 1.15% | 0.50% |

**Best tree model (Gradient Boost / XGBoost):**

| Plant | Fixed Test R2 | Varying Test R2 | Fixed MAPE | Varying MAPE |
|---|---|---|---|---|
| NGCC | 0.9690 | 0.9377 | 64.23% | 4.97% |
| PC   | 0.9452 | 0.9435 | 5.32% | 3.28% |
| IGCC | 0.9716 | 0.9791 | 8.63% | 2.42% |

NGCC's Fixed 64.23% MAPE for the best tree model is because the cost crosses zero on 67 rows. Dividing error by near-zero true values causes that. Once the varying reference makes the cost strictly positive, MAPE drops to single digits everywhere.

### 3. What drives the cost (SHAP)

The varying reference also changes what the cost is "about". Measured as each input's share of mean absolute SHAP:

| Plant | Fixed reference | Varying reference |
|---|---|---|
| PC   | capacity factor > capture power > fuel > removal eff | capture power > capacity factor > removal eff |
| NGCC | fuel/gas > capture power > capacity | capture power > fuel/gas > removal eff > capacity |
| IGCC | capacity factor > fuel/coal > capture power | capture power > capacity factor > removal eff |

Varying the ref_coe the question: "What is the cost of capture versus the same plant, without capture, under the same operating conditions.
