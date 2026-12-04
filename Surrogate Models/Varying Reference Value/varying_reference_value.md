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

Power plants: the `ref_coe` values are the no-capture plant's Cost of Electricity. On the Reference Plant screen it is entered as `Cost of Electricity (dollar/MWh)`; in the Cost Summary the same quantity is reported as `Technology: Total: Revenue Required ($/MWh)`. Same value, two labels.

Verified from the export files: `Technology: Total: Revenue Required ($/MWh)` and `Costs of CO2 Avoided & Captured: Cost of Electricity ($/MWh)` are the same quantity: across the 200 rows the average difference is 0.0073 dollar/MWh. The reference is the no-capture value.

Hydrogen: 0.6505 dollar/lb H2 from NETL, since no no-capture run is possible in the 14.0 beta.

## The problem: a fixed reference creates negatives

Several inputs move the capture plant's COE, but `ref_coe` stays a single fixed value. Some of those inputs are shared with a no-capture plant (fuel, ambient temperature, cooling water rise); the rest are capture-only (removal efficiency, scrubber power). The capture-only ones belong only to the capture plant, so they correctly stay in the number. Among the shared inputs, SHAP shows fuel (gas or coal cost) as the most dominant driver across all four plants. A real no-capture plant also costs more or less with fuel, so `ref_coe` should rise and fall with fuel too, but a fixed `ref_coe` can't. So on the cheap-fuel rows the capture COE falls below `ref_coe` and the cost of capture turns negative. These negatives are a result of the fixed reference: allowing `ref_coe` to vary with fuel (next section) removes them.

## The fix: a reference that varies per row

After running the capture-configured plant, run the same plant with capture off and read its no-capture COE as the Revenue Required per MWh. In principle you vary all the same inputs, but since SHAP showed fuel as the dominant driver across all four plants, only fuel was varied for this reference run, over the same range it had in the capture run. Fit the no-capture COE against fuel as a line, then recompute the cost per row. Using NGCC as an example:

Previous approach (fixed `ref_coe`):

    ref_coe = 90.82   # NGCC reference-plant Cost of Electricity ($/MWh) from IECM
    ref_coe = 87.70   # PC   reference-plant Cost of Electricity ($/MWh) from IECM
    ref_coe = 94.24   # IGCC reference-plant Cost of Electricity ($/MWh) from IECM

    coe_ex = df['Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)']
    capt   = df['Costs of CO2 Avoided & Captured: CO2 Captured (lbs/kWh)']

    # units: ($/MWh / lb/kWh) x (1 MWh/1000 kWh) x (2000 lb/1 ton) = $/ton
    df['Derived Cost of CO2 Captured ($/ton)'] = ((coe_ex - ref_coe) / capt) * (1/1000) * 2000

New approach (varying `ref_coe`):

    ref_df = pd.read_csv("NGCC_no_capture.csv")          # the NO-CAPTURE export
    X = ref_df[["Natural Gas Cost ($/mscf)"]]
    y = ref_df["Technology: Total: Revenue Required ($/MWh)"]   # no-capture COE
    fit = LinearRegression().fit(X, y)
    A, B = fit.intercept_, fit.coef_[0]

    df["ref_COE"] = A + B * df["Natural Gas Cost ($/mscf)"]
    coe_ex = df["Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)"]
    capt   = df["Costs of CO2 Avoided & Captured: CO2 Captured (lbs/kWh)"]
    df["New Cost of CO2 Captured ($/ton)"] = ((coe_ex - df["ref_COE"]) / capt) * 2

For NGCC: A = 22.411380924170146, B = 6.70697846767662. Per plant, swap the fuel column: PC `As-Delivered Primary Fuel Cost ($/ton)`, IGCC `As-Delivered Coal Cost ($/ton)`, NGCC `Natural Gas Cost ($/mscf)`.

### Adding more inputs to the reference

The fit above uses only fuel. To add inputs later without manual B, C, D bookkeeping, use a list-driven version: each entry is a column and its transform (linear `lambda s: s`, or `1/(s/100)` for capacity factor). Only Natural Gas is active here; uncomment the others to add them.

    import pandas as pd
    import numpy as np
    from sklearn.linear_model import LinearRegression

    feats = [
        ("Natural Gas Cost ($/mscf)",                         lambda s: s),         # linear (lambda s:s means keep column as it is)
        # ("Capacity Factor (%)",                             lambda s: 1/(s/100)),  # 1/CF, e.g. 1/0.85 if CF is 85%
        # ("Ambient Air Temperature (Dry Bulb Average) (°F)", lambda s: s),          # linear
    ]

    ref_df = pd.read_csv("NGCC_no_capture.csv")   # the NO-CAPTURE export (inputs varied)

    X = np.column_stack([f(ref_df[c]) for c, f in feats])
    fit = LinearRegression().fit(X, ref_df["Technology: Total: Revenue Required ($/MWh)"])

    # varying reference, row by row (same features + transforms as the fit)
    df["ref_COE"] = fit.intercept_ + sum(coef * f(df[c]) for coef, (c, f) in zip(fit.coef_, feats))

    coe_ex = df["Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)"]
    capt   = df["Costs of CO2 Avoided & Captured: CO2 Captured (lbs/kWh)"]
    df["New Cost of CO2 Captured ($/ton)"] = ((coe_ex - df["ref_COE"]) / capt) * 2

Plot the input against the target (no-capture COE); only inputs that were varied in that run show a shape. A straight line means linear (`s`); a curve that bends down and flattens means `1/s`; a compounding shape means try `log(s)`. Confirm with the fit: a high R-squared with random residuals means keep it; a curve in the residuals means the transform is wrong.

This diagnostic plot shows each input against the target so you can read its shape (only inputs that actually vary show a spread):

    import matplotlib.pyplot as plt

    data   = ref_df
    target = "Technology: Total: Revenue Required ($/MWh)"   # no-capture COE
    inputs = [
        "Natural Gas Cost ($/mscf)",
        # "Capacity Factor (%)",
        # "Ambient Air Temperature (Dry Bulb Average) (°F)",
    ]

    y = data[target]
    ncols = min(3, len(inputs))
    nrows = int(np.ceil(len(inputs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, inputs):
        x = data[col]
        ax.scatter(x, y, s=12, alpha=0.5)
        if x.std() > 0:
            b, a = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 100)
            ax.plot(xs, a + b*xs, 'r-', lw=1.2, label="linear fit")
            r = np.corrcoef(x, y)[0, 1]
            ax.set_title(f"{col}\ncorr = {r:.2f}", fontsize=9)
            ax.legend(fontsize=8)
        else:
            ax.set_title(f"{col}\n(held fixed - no spread)", fontsize=9)
        ax.set_xlabel(col, fontsize=8)
        ax.set_ylabel("no-capture COE ($/MWh)", fontsize=8)

    for ax in axes[len(inputs):]:
        ax.axis("off")

    fig.tight_layout()
    plt.show()

## Verification (NGCC)

Ran the no-capture plant in IECM at fuel 6.725 dollar/mscf, got 67.52 dollar/MWh. The fitted `ref_coe` formula gives:

    22.411380924170146 + 6.70697846767662 x 6.725 = 67.51581112

## Status

The 14.0-beta hydrogen plant cannot run without capture (Absorber CO2 Removal Efficiency has a minimum of 90 percent and cannot be taken to 0), so no no-capture reference can be built and hydrogen keeps the fixed NETL baseline.

Because the hydrogen plant cannot run without capture but the power plants can, all plants' datasets keep IECM's native frozen column for consistency.
