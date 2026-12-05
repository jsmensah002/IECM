## Brief explanation

For each output (target), two surrogates are trained: a tree-based model read with SHAP to explain what drives it, and a smooth linear or polynomial model to embed in the Pyomo optimizer, so every plant becomes fast equations a cluster optimizer can query instead of rerunning IECM.

All four plants are sampled on the **same inputs** for a fair comparison: `fuel cost`, `capacity factor`, `CO2 removal efficiency`, `cooling-water temperature change`, and the capture unit's `power requirement` (hydrogen exposes only the first three).

Why Polynomial hits `R2 = 1` on some targets:
If a target is built from its inputs using only +, −, *, and whole-number powers, a polynomial can match it exactly making `R2 = 1.0`. It fails only when the real relationship needs division, logs, roots, or exponents of those inputs.

## Insights from surrogate models

**Capture is efficiency-driven across all plants.** In PC, IGCC, NGCC and Hydrogen, `CO2 captured` is controlled almost entirely (~100% of model reliance) by `CO2 removal efficiency`.

**Capture power trades off against output.** The capture unit's parasitic `power requirement` is the dominant driver of `net electrical output` in PC, NGCC and IGCC. Hydrogen is the exception: its "output" is `annual H2 production`, driven almost entirely by `capacity factor`, not by capture.

**Output reflects each technology.** `net electrical output` in PC and NGCC is set almost entirely by the capture unit's `power requirement`; IGCC is also capture-power-led but picks up a secondary `CO2 removal efficiency` effect. Hydrogen production is driven almost entirely by `capacity factor`.

**Cost of CO2 captured differs by plant.** `capacity factor` dominates for PC and IGCC, while `natural gas cost` dominates for both NGCC and Hydrogen.

(Negative values for `Cost of CO2 Captured` occur when favorable operating conditions such as low fuel prices or high capacity factors make the CCUS-equipped plant cheaper to operate than the reference plant baseline. In IECM, the reference plant baseline values for the power plants were held constant, not varied, so the same approach was used for the Hydrogen plant.)
