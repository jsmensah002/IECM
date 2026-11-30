# Derived columns: Hydrogen dataset

Two columns are computed from IECM outputs rather than pulled directly, because the hydrogen (14.0 beta) module does not report them in a form consistent with the power plants.

## CO2 Captured (tons/hr)

IECM reports hydrogen CO2 annually, and its direct "CO2 Captured (tons/hr)" output does not match the plant's total annual capture. This is because from the hydrogen uncertainty export file (Hydrogen_uncertainty_export.txt), the direct "CO2 Captured (tons/hr)" output equals "CO2 Captured from MEA" (confirmed identical across all rows), i.e. only the flue-gas stream, not the whole plant.
To get a whole-plant hourly rate, Annual CO2 Captured is divided by Annual Operating Hours, then converted from metric tonnes to short tons:

    CO2 Captured (tons/hr) =
        Annual CO2 Captured (million tonne/yr) × 1,000,000 (tonne/million tonne)
        ÷ Annual Operating Hours (hours/year)
        × 1.10231 (short ton/tonne)

Both figures cover the same year, so the year cancels and dividing gives a rate in metric tonnes per hour. The 1.10231 then converts metric tonnes to short tons, because the power plants report CO2 Removed in short tons.

**Another finding:** Annualizing "CO2 Product (tons/hr)" reproduces the reported "Annual CO2 Captured (million tonne/yr)" (to 5 decimal places & agreeing to within 2×10⁻⁶ million tonne/yr across all rows):

    Annual CO2 Captured (million tonne/yr) =
        CO2 Product (tons/hr) × Annual Operating Hours (hours/year)
        ÷ 1.10231 (short ton/tonne)
        ÷ 1,000,000 (tonne/million tonne)

It was later discovered that "CO2 Product (tons/hr)" is the plant's total CO2 captured, so the whole plant's hourly capture rate can be read directly from "CO2 Product (tons/hr)" instead of deriving it from Annual CO2 Captured. This was verified across all four plants (PC, NGCC, IGCC, and hydrogen).

## Cost of CO2 Captured ($/ton)

The hydrogen module provides no cost of CO2 captured. For the power plants, "Cost of CO2 Captured (dollar/ton)" was found to equal "Cost of Electricity, excl. T&S (dollar/MWh)" multiplied by the electricity produced per unit of CO2 captured, i.e. "Net Electrical Output (MW)" ÷ "CO2 Captured (tons/hr)", (agreeing to within 3.3×10⁻⁵ dollar/ton across all rows). The same basis is applied here:

        Cost of CO2 Captured ($/ton) =
        (Levelized Cost − CO2 T&S O&M) ($/lb H2)
        × Annual H2 Production (million tonne/yr) ÷ Annual CO2 Captured (million tonne/yr)
        × 2204.62 (lb/tonne)
        ÷ 1.10231 (short ton/tonne)

The 2204.62 converts hydrogen from tonnes to pounds so the hydrogen units cancel against the per-pound cost, leaving a cost in dollars per metric tonne of CO2. The 1.10231 then converts it to dollars per short ton, matching the power plants. This keeps hydrogen on the same cost basis as the PC, IGCC and NGCC plants.

[1 lb/kWh = 1000 lb/MWh]

[1000 lb = 1 ton]

## Water Consumption (tons/hr)

IECM does not report a single whole-plant water consumption figure on a basis consistent across the four plants, so it is built from the cooling tower's two consumptive streams. For a wet cooling tower, the water actually lost (not returned to the source) is evaporation plus drift:

    Water Consumption (tons/hr) =
        Evaporation (tons/hr)
        + Drift Loss (tons/hr)

Blowdown is excluded because it is discharged back to the source, so it is withdrawn but not consumed. Makeup water (evaporation + drift + blowdown) would measure withdrawal rather than consumption.

For the power plants (PC, IGCC and NGCC), rows where IECM returns zero evaporation are dropped before modeling. At high wet-bulb temperature the wet cooling tower design becomes infeasible, because the wet-bulb approaches the fixed cooling water inlet temperature, and IECM zeros the water balance even though the plant still produces output. Those zeros are an infeasible-design artifact, not real zero-consumption points. The hydrogen dataset contains no such rows.
