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

It was later discovered that "CO2 Product (tons/hr)" is the plant's total CO2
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

The hydrogen module provides no cost of CO2 captured, so it is derived from the
same relationship the power plants follow.

### The power-plant basis

For PC, NGCC and IGCC, "Cost of CO2 Captured" equals "Cost of Electricity,
excl. T&S" multiplied by the electricity produced per unit of CO2 captured:

    Cost of CO2 Captured ($/ton) =
        Cost of Electricity, excl. T&S ($/MWh)
        × Net Electrical Output (MW) ÷ CO2 Product (tons/hr)

Verified across all three power plants (max absolute difference):
PC 2.4×10⁻⁵, NGCC 5.4×10⁻⁵, IGCC 3.3×10⁻⁵ dollar/ton. "CO2 Product (tons/hr)" is the stream of CO2 actually captured and sent to storage.

Two facts make this hold:

1. "Cost of Electricity" is the levelized cost of electricity (this is the full COE, with T&S included). It equals the
   plant's total levelized annual cost divided by its annual net generation:

        Cost of Electricity ($/MWh) =
            Technology: Total: Total Levelized Annual Cost (M$/yr)
            ÷ Performance Parameter: Annual Power Generation (BkWh/yr)

   Verified to 1.6×10⁻³ dollar/MWh. So COE is the cost per unit of the plant's
   product (electricity), directly analogous to a levelized cost per unit of
   hydrogen.

2. "excl. T&S" removes the cost of CO2 Transport & Storage. Cost of CO2
   captured is the cost to capture and compress the CO2, not to move and store
   it. Confirmed: (full COE − excl-T&S COE) reconstructs exactly from
   "CO2 Transport Cost (Levelized)" + "CO2 Storage Cost", scaled to dollar/MWh by
   the CO2 intensity (CO2 Product tons/hr ÷ net MW), to 7.9×10⁻⁶ dollar/MWh.

### The hydrogen analog

Hydrogen's levelized cost is built the same way as the power plant's COE:

    Levelized Cost ($/lb H2) =
        Hydrogen Production Cost: Total Cost: Annual (M$/yr)
        ÷ [ Annual H2 Production (million tonne/yr) × 2204.62 (lb/tonne) ]

Verified to 1.9×10⁻⁶ dollar/lb H2. Applying the same basis (levelized cost of the
product, with T&S removed, times product per unit of CO2 captured):

    Cost of CO2 Captured ($/ton) =
        (Levelized Cost − CO2 T&S O&M) ($/lb H2)
        × Annual H2 Production (million tonne/yr) ÷ Annual CO2 Captured (million tonne/yr)
        × 2204.62 (lb/tonne)
        ÷ 1.10231 (short ton/tonne)

Parameters:
- Levelized Cost  = Hydrogen Production Cost: Total Cost: Levelized Cost ($/lb H2)
- CO2 T&S O&M     = Variable O&M Cost: CO2 T&S: O&M Cost ($/lb H2)

The CO2 T&S O&M term is subtracted so the cost reflects only capturing the CO2,
matching the power plants' excl. T&S basis. Hydrogen models T&S as O&M only (no
separate T&S capital line), so this single column removes all of it.

Unit conversions:
- 2204.62 converts hydrogen from tonnes to pounds so the hydrogen mass cancels
  against the per-pound cost, leaving dollars per metric tonne of CO2.
- 1.10231 converts dollars per metric tonne to dollars per short ton, matching
  how the power plants report CO2.

This keeps hydrogen on the same cost basis as the PC, NGCC and IGCC plants.

## Water Consumption (tons/hr)

IECM does not report a single whole-plant water consumption figure on a basis consistent across the four plants, so it is built from the cooling tower's two consumptive streams. For a wet cooling tower, the water actually lost (not returned to the source) is evaporation plus drift:

    Water Consumption (tons/hr) =
        Evaporation (tons/hr)
        + Drift Loss (tons/hr)

Blowdown is excluded because it is discharged back to the source, so it is withdrawn but not consumed. Makeup water (evaporation + drift + blowdown) would measure withdrawal rather than consumption.

For the power plants (PC, IGCC and NGCC), rows where IECM returns zero evaporation are dropped before modeling. At high wet-bulb temperature the wet cooling tower design becomes infeasible, because the wet-bulb approaches the fixed cooling water inlet temperature, and IECM zeros the water balance even though the plant still produces output. Those zeros are an infeasible-design artifact, not real zero-consumption points. The hydrogen dataset contains no such rows.
