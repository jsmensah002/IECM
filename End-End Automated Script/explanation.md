## About This Script

This script runs the full pipeline from raw datasets to the Pyomo optimisation layer. Every intermediate file is saved, so each step can be cross-checked or edited.

* **Scope:** It is built for the **Cost of CO₂ Captured** calculated with a constant reference COE. If you need the version with a varying reference COE, generate that column manually and add it to the dataset before running the script.
* **Flexibility:** The objective and constraints are chosen at run time, so the same script handles different optimisation problems.

**Before you use the results:** Review the saved files and make any changes needed.

**NOTE:**
**On error metrics:** The high CV RMSE and CV MAPE for the **Hourly Spend** and **Cost of CO₂ Captured** targets come from some of the costs crossing zero. MAPE divides each error by the true value, so values near zero inflate it, even when the absolute error is small. For these targets, treat MAPE as unreliable and rely on R² and RMSE.
