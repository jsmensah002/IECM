# Hydrogen's Reference Plant Baseline

Because the IECM 14.0 beta Hydrogen module only simulates Steam Methane Reforming (SMR) with carbon capture, the baseline values for the Reference Plant were sourced from: [the NETL report Comparison of Commercial, State-of-the-Art, Fossil-Based Hydrogen Production Technologies (DOE/NETL-2022/3241):](https://www.netl.doe.gov/projects/files/ComparisonofCommercialStateofArtFossilBasedHydrogenProductionTechnologies_041222.pdf)

Baseline Case Definition: In Exhibit ES-1 (Case configuration summary, Report Page 2), Case 1 is defined as a natural gas SMR reforming plant with 0% CO2 capture.

CO2 Emission Rate value: In Exhibit 3-7 (Case 1 air emissions, Report Page 64), plant stack emissions (CO2^B) are reported as 9.3 lb/lb H2.

Levelized Cost of H2 Production value: In Exhibit ES-5 (Cost summary for all cases, Report Page 11), the LCOH (excluding T&S) for Case 1 is $1.06/kg H2 (in 2018 USD). The excluding T&S metric is used because a reference plant without CCUS has no downstream CO2 transport and storage (T&S = $0.00):

	• 2018 USD basis: $1.06/kg H2 / 2.20462 lb/kg = $0.48/lb H2
	• 2022 USD basis (escalated via CEPCI): $0.65/lb H2

The $0.65/lb H2 figure was calculated by converting NETL's 2018 metric cost into pounds and scaling it to 2022 dollars using the Chemical Engineering Plant Cost Index (CEPCI):
1. Convert kilograms to pounds (2018 USD):
$1.06/kg H2 / 2.20462 lb/kg = $0.4808/lb H2 (in 2018 USD)
2. Escalate from 2018 USD to 2022 USD using CEPCI because all costs are in 2022 USD when simulating low carbon hydrogen production & transportation in IECM:

   2018 Annual CEPCI: 603.1

   2022 Annual CEPCI: 816.0

   Escalation factor: 816.0 / 603.1 = 1.353

   Calculation: $0.4808/lb H2 * (816.0 / 603.1) = $0.6505/lb H2 (rounded to $0.65/lb H2)

# Hydrogen's dataset

## CO2 Captured (tons/hr)

In IECM, hydrogen's "CO2 Captured (tons/hr)" output does not match the plant's total annual capture. This is because from the hydrogen uncertainty export file (Hydrogen_uncertainty_export.txt), the direct "CO2 Captured (tons/hr)" output equals "CO2 Captured from MEA" (confirmed identical across all rows), i.e. only the flue-gas stream, not the whole plant.
To get a whole-plant hourly rate, the Annual CO2 Captured can divided by the Annual Operating Hours, then converted from metric tonnes to short tons:

    CO2 Captured (tons/hr) =
        Annual CO2 Captured (million tonne/yr) × 1,000,000 (tonne/million tonne)
        ÷ Annual Operating Hours (hours/year)
        × 1.10231 (short ton/tonne)

Annualizing "CO2 Product (tons/hr)" also reproduces the reported "Annual CO2 Captured (million tonne/yr)" (to 5 decimal places & agreeing to within 2×10⁻⁶ million tonne/yr across all rows):

    Annual CO2 Captured (million tonne/yr) =
        CO2 Product (tons/hr) × Annual Operating Hours (hours/year)
        ÷ 1.10231 (short ton/tonne)
        ÷ 1,000,000 (tonne/million tonne)

But then it was later discovered that "CO2 Product (tons/hr)" is the plant's total CO2
captured, so the whole plant's hourly capture rate can be read directly from
"CO2 Product (tons/hr)" instead of deriving it from Annual CO2 Captured. This was
verified across all four plants:

- IGCC: CO2 Product = "Plant Outputs: Captured CO2: Flow Rate" (0.0 difference).
- PC: CO2 Product = "Solid & Liquid Outputs: Captured CO2: Flow Rate" (0.0
  difference), and differs from "Important Performance & Cost Factors: CO2 Removed"
  by ~0.016% (about 0.15 tons/hr). In PC, "Important Performance & Cost Factors: CO2 Removed (tons/hr)" = "Major Flue Gas Components: Carbon Dioxide (CO2): Flue Gas Captured (tons/hr)"
- NGCC: CO2 Product = "Solid & Liquid Outputs: Captured CO2: Flow Rate" =
  "Important Performance and Cost Factors: CO2 Removed" (all three identical here).
- Hydrogen: CO2 Product is NOT equal to the direct "CO2 Captured (tons/hr)" output, but equals
  "Annual CO2 Captured (million tonne/yr)" converted to tons/hr, to within
  3×10⁻⁴ tons/hr. The "CO2 Captured (tons/hr)" output here is = the "CO2 Captured from MEA (tons/hr)"

## Cost of CO2 Captured (dollar/ton)
The hydrogen module provides no cost of CO2 captured, so it must be derived:

(LCOH stands for the Levelized Cost of Hydrogen)

Cost of CO2 Captured (dollar/ton CO2) = [LCOH_capture (excluding CO2 transport & storage) - LCOH_reference_without_capture] * (Annual H2 Production / Annual CO2 Captured) * 2000

Cost of CO2 Captured (dollar/ton CO2) = [Hydrogen Production Cost: Total Cost: Levelized Cost (dollar/lb H2) - Variable O&M Cost: CO2 T&S: O&M Cost (dollar/lb H2) - LCOH_reference_without_capture] * [Performance Parameter: Annual H2 Production (million tonne/yr) / Performance Parameter: Annual CO2 Captured (million tonne/yr) ] * [2000 lb / 1 ton]

LCOH_reference  = $0.6505/lb H2 (from Hydrogen's Reference Plant Baseline section in this doc)

Units cancellations for the Cost of CO2 Captured ($/ton) below:

1. Start with the cost difference multiplied by the capture ratio:
    ($ / lb H2) * [(million tonnes H2 / yr) / (million tonnes CO2 / yr)]

2. Cancel 'yr' inside the denominator:
    ($ / lb H2) * (million tonnes H2 / million tonnes CO2)

3. Cancel 'million tonnes' (since 1 million tonnes = 2,204,622,620 lb for both H2 and CO2):
    ($ / lb H2) * (2,204,622,620 lb H2 / 2,204,622,620 lb CO2)
    The numbers (2,204,622,620) cancel out, leaving:
    ($ / lb H2) * (lb H2 / lb CO2)

 4. Cancel 'lb H2' on the top and bottom:
    $ / lb CO2

 5. Multiply by (2,000 lb CO2 / 1 ton CO2) to convert from pounds to US short tons:
    ($ / lb CO2) * (2,000 lb CO2 / 1 ton CO2)
    'lb CO2' cancels out, leaving the final unit:
    $/ton CO2

## Water Consumption (tons/hr)

IECM does not report a single whole-plant water consumption figure on a basis consistent across the four plants, so it is built from the cooling tower's two consumptive streams. For a wet cooling tower, the water actually lost (not returned to the source) is evaporation plus drift:

    Water Consumption (tons/hr) =
        Evaporation (tons/hr)
        + Drift Loss (tons/hr)

Blowdown is excluded because it is discharged back to the source, so it is withdrawn but not consumed. Makeup water (evaporation + drift + blowdown) would measure withdrawal rather than consumption.

For the power plants (PC, IGCC and NGCC), rows where IECM returns zero evaporation are dropped before modeling. At high wet-bulb temperature the wet cooling tower design becomes infeasible, because the wet-bulb approaches the fixed cooling water inlet temperature, and IECM zeros the water balance even though the plant still produces output. Those zeros are an infeasible-design artifact, not real zero-consumption points. The hydrogen dataset contains no such rows.
