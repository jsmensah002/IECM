## Brief explanation

For each output (target), two surrogates are trained: a tree-based model read with SHAP to explain what drives it, and a smooth linear or polynomial model to embed in the Pyomo optimizer — so every plant becomes fast equations a cluster optimizer can query instead of rerunning IECM.

All four plants are sampled on the **same inputs** for a fair comparison: fuel cost, `capacity factor`, `CO2 removal efficiency`, `cooling-water temperature change`, and the capture unit's `power requirement` (hydrogen exposes only the first three). `gross electrical output` is an IECM-calculated result, not a sampled input.

Water consumption is the exception to the clean fits above. It is not a smooth function of the inputs — it is a **threshold (cliff)**: on PC and NGCC it stays roughly flat until the `cooling-water temperature change` crosses ~38 °F, then collapses. A global polynomial cannot follow a step, so the smooth surrogate uses a logistic form while a tree model carries the accurate fit. **IGCC is excluded from the water target entirely** — IECM does not output a consumptive-water total for the IGCC (gasification) configuration (the field PC reports natively, and NGCC gives as a `gal/MWh` factor, does not exist for IGCC), so it could not be validated and was dropped.

Why Polynomial hits `R2 = 1` on some targets:
If a target is built from its inputs using only +, −, *, and whole-number powers, a polynomial can match it exactly making `R2 = 1.0`. It fails only when the real relationship needs division, logs, roots, or exponents of those inputs.

## Insights from surrogate models

**Capture is efficiency-driven across all plants.** In PC, IGCC, NGCC and Hydrogen, `CO2 captured` is controlled almost entirely (~100% of model reliance) by `CO2 removal efficiency`. This is a change from the earlier design: PC previously varied its `gross electrical output` as a sampled input, which masked the efficiency effect. With all plants now sampled on the same inputs (`gross electrical output` is IECM-calculated, not an input), PC behaves like the rest — it is no longer the exception.

**Capture power trades off against output.** The capture unit's parasitic `power requirement` is the dominant driver of `net electrical output` in PC, NGCC and IGCC (≈80–100% of reliance), and that power rises with `CO2 removal efficiency` — so capturing more CO2 costs net power across all three capture plants. Hydrogen is the exception: its "output" is `annual H2 production`, driven almost entirely by `capacity factor` (operating hours), not by capture.

**Output reflects each technology.** `net electrical output` in PC and NGCC is set almost entirely by the capture unit's `power requirement`; IGCC is also capture-power-led but picks up a secondary `CO2 removal efficiency` effect (~20%). Hydrogen production is driven almost entirely by `capacity factor`.

**Cost of CO2 captured differs by plant.** `capacity factor` dominates for PC (~61%) and IGCC (~73%) — spreading fixed capital over more operating hours is the biggest cost lever. Fuel price dominates for NGCC (natural gas, ~81%) and Hydrogen (natural gas, ~98%). Each plant's fuel still ranks elsewhere too (coal is IGCC's #2; fuel is PC's #4).

(Negative values for `Cost of CO2 Captured` occur when favorable operating conditions such as low fuel prices or high capacity factors make the CCUS-equipped plant cheaper to operate than the reference plant baseline. In IECM, the reference plant baseline values for the power plants were held constant, not varied, so the same approach was used for the Hydrogen plant.)

**Water consumption.** In PC and NGCC, water consumption is driven mainly by the `cooling-water temperature change` (rise/drop) — the difference between the cooling water's inlet and outlet temperatures: it shows up as a "rise" where the water heats up passing through the plant and as a "drop" where it cools back down in the tower. The relationship is a cliff, not a smooth slope: water stays high until the temperature change passes ~38 °F, then falls sharply. Hydrogen has the same cooling arrangement, with its cooling water running from an inlet of about 60.8 °F to an outlet of about 80.6 °F, a gap of roughly 20 °F. The difference is that in IECM this temperature is held fixed rather than sampled as an uncertain input, so it carries no variance in the surrogate, leaving absorber efficiency as the dominant driver. (IGCC is excluded from the water target, as noted above.)
