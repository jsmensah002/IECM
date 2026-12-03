# Cost of CO2 Captured: reference plant and the varying-reference correction

To compute the cost of CO2 captured, IECM needs a reference plant. A full simulation is run with capture, then the same configuration without capture, and the cost of capture is the capture plant's extra cost over that no-capture reference, per ton of CO2. For the power plants IECM holds the no-capture value on a Reference Plant screen; the 14.0-beta hydrogen plant cannot run without capture, so its reference comes from literature instead.

## Power plants (initial approach, fixed reference)

The cost of CO2 Captured (dollar/ton) can either be taken directly from the `Costs of CO2 Avoided & Captured: Cost of CO2 Captured ($/ton)` column, or derived. They produce the same result:

`ref_coe` refers to the reference-plant Cost of Electricity ($/MWh) from IECM

    ref_coe = 90.82   # NGCC reference-plant Cost of Electricity ($/MWh) from IECM
    ref_coe = 87.7   # PC reference-plant Cost of Electricity ($/MWh) from IECM
    ref_coe = 94.24   # IGCC reference-plant Cost of Electricity ($/MWh) from IECM

    coe_ex = df['Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)']
    capt   = df['Costs of CO2 Avoided & Captured: CO2 Captured (lbs/kWh)']

    # units: ($/MWh / lb/kWh) x (1 MWh/1000 kWh) x (2000 lb/1 ton) = $/ton
    df['Derived Cost of CO2 Captured ($/ton)'] = ((coe_ex - ref_coe) / capt) * (1/1000) * 2000

## Hydrogen (initial approach, fixed reference)

For hydrogen, unlike the power plants, the export has no native Cost of CO2 Captured column, so it is derived:

    lev = df['Hydrogen Production Cost: Total Cost: Levelized Cost ($/lb H2)']
    ts  = df['Variable O&M Cost: CO2 T&S: O&M Cost ($/lb H2)']

    reference_plant_without_capture = 0.6505
    # 0.6505 $/lb H2 reference, from NETL (see note below)

    h2  = df['Performance Parameter: Annual H2 Production (million tonne/yr)']
    co2 = df['Performance Parameter: Annual CO2 Captured (million tonne/yr)']

    df['Cost of CO2 Captured ($/ton)'] = (lev - ts - reference_plant_without_capture) * (h2 / co2) * 2000

The 0.6505 dollar/lb H2 reference is from NETL, Comparison of Commercial State-of-Art Fossil-Based Hydrogen Production Technologies, Exhibit ES-5 (cost summary, report page 11): https://www.netl.doe.gov/projects/files/ComparisonofCommercialStateofArtFossilBasedHydrogenProductionTechnologies_041222.pdf . More detail in the hydrogen explanation.md.

### How the reference values came out

Power plants: the ref_coe values are the no-capture plant's Cost of Electricity. On the Reference Plant screen it is entered as Cost of Electricity (dollar/MWh); in the Cost Summary the same quantity is reported as `Technology: Total: Revenue Required ($/MWh)`. Same value, two labels. 

Verified from the export files: `Technology: Total: Revenue Required ($/MWh)` and `Costs of CO2 Avoided & Captured: Cost of Electricity ($/MWh)` are the same quantity: across the 200 rows, the average difference is 0.0073 dollar/MWh; the reference is the no-capture value.

Hydrogen: 0.6505 dollar/lb H2 from NETL, since no no-capture run is possible in the 14.0 beta.

## The problem: a fixed reference creates negatives

Several inputs move the capture plant's COE, but `ref_coe` stays a single fixed value. Some of those inputs are shared with a no-capture plant (fuel, ambient temperature, cooling water rise); the rest are capture-only (removal efficiency, scrubber power). The capture-only ones belong only to the capture plant, so they correctly stay in the number. Among the shared inputs, SHAP shows fuel (gas or coal cost) as the most dominant driver across all four plants. A real no-capture plant also costs more or less with fuel, so `ref_coe` should rise and fall with fuel too, but a fixed `ref_coe` can't. So on the cheap-fuel rows the capture COE falls below `ref_coe` and the cost of capture turns negative. These negatives are as a result of the fixed reference: allowing `ref_coe` to vary with fuel (next section) removes them.

## The fix: a reference that varies per row

After running the capture-configured plant, run the same plant with capture off over the same input ranges, and read its no-capture COE as the Revenue Required per MWh. In principle you vary the same inputs, but since SHAP showed fuel as the dominant driver, only the fuel input was varied for this reference run. Fit the no-capture COE against fuel as a line, then recompute the cost per row:

Using NGCC as an example:

    ref_df = pd.read_csv("NGCC_no_capture.csv")          # the NO-CAPTURE export
    X = ref_df[["Natural Gas Cost ($/mscf)"]]
    y = ref_df["Technology: Total: Revenue Required ($/MWh)"]   # no-capture COE
    fit = LinearRegression().fit(X, y)
    A, B = fit.intercept_, fit.coef_[0]

    df["ref_COE"] = A + B * df["Natural Gas Cost ($/mscf)"]
    coe_ex = df["Costs of CO2 Avoided & Captured: Cost of Electricity, excl. T&S ($/MWh)"]
    capt   = df["Costs of CO2 Avoided & Captured: CO2 Captured (lbs/kWh)"]
    df["New Cost of CO2 Captured ($/ton)"] = ((coe_ex - df["ref_COE"]) / capt) * 2

For NGCC: A = 22.411380924170146, B = 6.70697846767662. Per plant, swap the fuel column: `PC As-Delivered Primary Fuel Cost ($/ton)`, `IGCC As-Delivered Coal Cost ($/ton)`, `NGCC Natural Gas Cost ($/mscf)`.

## Verification (NGCC)

Ran the no-capture plant in IECM at fuel 6.725 dollar/mscf, got 67.52 dollar/MWh. 

`ref_coe` Formula: 22.411380924170146 + 6.70697846767662 x 6.725 = 67.51581112

## Status

The 14.0-beta hydrogen plant cannot run without capture (Absorber CO2 Removal Efficiency has a minimum of 90 percent and cannot be taken to 0), so no no-capture reference can be built and hydrogen keeps the fixed NETL baseline.

Because the hydrogen plant cannot run without capture but the power plants can, all plant's datasets keep IECM's native frozen column for consistency.

