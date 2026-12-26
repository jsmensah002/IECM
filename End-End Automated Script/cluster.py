#!/usr/bin/env python3
"""
cluster.py: ONE-FILE pipeline, surrogate models + Pyomo optimisation layer for a cluster (DRAFT 8).

Run it from the folder where you want everything saved:
    mkdir MyCluster && cd MyCluster
    python3 ~/cluster.py

Part 1 (surrogates): drag in every plant CSV. Each plant is shown one by one and you type ITS
  inputs and targets. The surrogate pipeline then runs for every plant and target, and each
  plant gets its own folder (CSV, xlsx, ipynb, SHAP PNGs, *_eq.json, *.pkl).
Part 2 (Pyomo): plant by plant you pick the knob(s), which target is capture / cost / net, any OTHER
  targets to track (water use, ...), and the fixed values. Then you pick the OBJECTIVE (min or max of
  any quantity) and type CONSTRAINTS like  1 >= 1000  (quantity number, symbol, value). Each quantity
  is listed with the range the knobs can reach, and a constraint outside that range is refused.
  The first constraint is the target that gets swept. It writes:
    cluster_opt.ipynb   cluster_opt.py (same cells as a script)   cluster_app.py (Streamlit)

KNOBS: knobs are a list per plant, so one or several work the same way. Type e.g. 3 or 3,5 at the prompt.
UNITS: read from the column names (the first brackets), so nothing about units is hardcoded.
EXTRA TARGETS: any other target you pick becomes a quantity (matched across plants by name and unit).
"""

import os, re, sys, json, shlex, math, shutil, subprocess, warnings
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, mean_absolute_percentage_error
from xgboost import XGBRegressor

# harmless warnings that repeat for every plant (long SHAP labels, array vs named columns)
warnings.filterwarnings("ignore", message=".*Tight layout not applied.*")
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")


# =====================================================================
# SETTINGS you can change (everything else reads from your data)
# =====================================================================
POWER_UNITS = ["MW"]          # a net output with one of these units is electrical power (summed into one total)
KNOB_SHORT = {                # a word in a knob's name -> its short table header (add your own)
    "efficiency": "Eff",
    "capacity factor": "CF",
    "temperature": "Temp",
}
QTY_LABEL = {                 # names of the built-in quantities (extra targets add their own as you pick them)
    "capture": "CO2 capture",
    "spend": "Total spend",
    "net": "Net power",
}
SOLVER_NAME = "ipopt"
SOLVER_OPTIONS = {"bound_relax_factor": 0}     # options set on the solver in the notebook
MARGIN = 0.02                 # the sweep range sits this fraction inside the band the knobs can reach
GRID_POINTS = 50              # one knob: points scanned across its range to find the band
N_SAMPLES = 2000              # several knobs: random knob settings tried per plant to find the band
SWEEP_POINTS = 15             # number of targets in the sweep
SWEEP_STEP_COUNT = 50         # the app's target step = target range / this
N_STARTS = 10                 # default random starts per solve in the app

# small helpers shared by this script AND the generated notebook / app (one source of truth)
HELPERS = r'''
def unit_of(col):
    # the unit is the first (...) in a column name: 'Capacity Factor (%)' -> '%'
    m = re.search(r"\(([^()]*)\)", col)
    return m.group(1).strip() if m else ""

def unit_times(a, b):
    # multiply two units and cancel the shared part: '$/ton' x 'tons/hr' -> '$/hr'
    if not a or not b:
        return ""
    if "/" in a and "/" in b:
        num_a, den_a = a.split("/", 1)
        num_b, den_b = b.split("/", 1)
        if den_a.strip().rstrip("s") == num_b.strip().rstrip("s"):
            return f"{num_a.strip()}/{den_b.strip()}"
    return f"{a} x {b}"

def with_unit(name, unit):
    return f"{name} ({unit})" if unit else name

def fmt_num(x):
    # 1,075.8 for big numbers, 0.512 for small ones
    return f"{x:,.1f}" if abs(x) >= 100 else f"{x:,.3f}"

def short_knob(col):
    # short label for a knob column, looked up in KNOB_SHORT (None if no word matches)
    base = re.sub(r"\([^()]*\)", "", col).lower()
    for key, short in KNOB_SHORT.items():
        if key in base:
            return short
    return None

def knob_heads(P):
    # one header per knob position: the shared short label (+ unit) if every plant agrees, else 'Knob 2'
    heads = []
    for i in range(max(len(p["knobs"]) for p in P.values())):
        cols = [p["knobs"][i] for p in P.values() if len(p["knobs"]) > i]
        shorts = {short_knob(c) for c in cols}
        units = {unit_of(c) for c in cols}
        head = shorts.pop() if len(shorts) == 1 and None not in shorts else f"Knob {i + 1}"
        if len(units) == 1 and "" not in units:
            head += f" ({units.pop()})"
        heads.append(head)
    return heads

# ---- objective and constraints: the quantities you can optimise or constrain ----
# built-in quantities: 'capture', 'spend', 'net'. Extra targets have keys that start with 'x:'.
def qty_text(q, units):
    # 'CO2 capture (tons/hr)': the quantity's name with its unit
    return with_unit(QTY_LABEL[q], units[q])

def objective_text(obj, units):
    return ("minimise " if obj["sense"] == "min" else "maximise ") + qty_text(obj["qty"], units)

def constraint_text(c, units, val=None):
    v = c["value"] if val is None else val
    return f"{qty_text(c['qty'], units)} {c['op']} {v:,.2f}"

def qty_expr(m, q, names, power):
    # the quantity as an expression of the model: summed over the plants
    # (net power: power plants only; an extra quantity: the plants that have it)
    if q == "capture":
        return sum(m.CO2[n] for n in names)
    if q == "spend":
        return sum(m.Cost[n] * m.CO2[n] for n in names)
    if q == "net":
        return sum(m.Net[n] for n in power)
    return sum(m.X[q, n] for n in names if (q, n) in m.X)

def compare(lhs, op, rhs):
    if op == "==":
        return lhs == rhs
    if op == ">=":
        return lhs >= rhs
    return lhs <= rhs
'''
exec(HELPERS)      # makes unit_of, unit_times, qty_text, fmt_num, ... available in this script too


# =====================================================================
# SURROGATE PIPELINE (formerly iecm_surrogates.py, now inlined here)
# 5-fold CV: tunes 6 models on ALL rows (GridSearchCV cv=5), scores each with 5-fold CV,
# writes a metrics .xlsx, auto-picks the best tree (SHAP) and best smooth model (Pyomo),
# saves SHAP PNGs, the smooth model (.pkl) + equation (.json) and a re-runnable notebook.
# =====================================================================
RANDOM_STATE = 42
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"r2": "r2",
           "rmse": "neg_root_mean_squared_error",
           "mape": make_scorer(mean_absolute_percentage_error, greater_is_better=False)}

# variable name each model gets in the generated notebook
VARNAME = {"Linear Regression": "best_reg", "SVR": "best_svr", "Random Forest": "best_rfr",
           "XGBoost": "best_xgb", "Gradient Boost": "best_gbr", "Polynomial": "best_poly"}


# ---------- input helpers ----------
def ask(prompt):
    raw = input(prompt).strip().strip('"').strip("'").replace("\\ ", " ")
    return raw.strip()

def parse_columns(spec, ncols):            # '1-5' or '1,2,3' -> 0-based indices
    spec = spec.replace(",", " ").strip(); idx = []
    for tok in spec.split():
        if "-" in tok:
            a, b = tok.split("-"); idx.extend(range(int(a), int(b) + 1))
        else:
            idx.append(int(tok))
    idx = [i - 1 for i in idx]
    for i in idx:
        if i < 0 or i >= ncols:
            raise ValueError(f"column {i+1} out of range (file has {ncols} columns)")
    return idx

def parse_targets(spec, ncols):
    # Each target column is wrapped in its own [ ] so you can list SEVERAL targets in
    # one run and the pipeline trains each separately, saving its own .ipynb + .xlsx.
    # e.g. [4][5][6] -> three separate targets (columns 4, 5, 6). A plain '6' still
    # works for a single target. The [ ] simply mark where one target ends and the
    # next begins, so multi-digit columns like [10][11] stay unambiguous.
    found = re.findall(r"\[\s*(\d+)\s*\]", spec)
    leftover = re.sub(r"\[\s*\d+\s*\]", "", spec).strip()
    if found and leftover:
        raise ValueError(f"unexpected text '{leftover}' in the targets; wrap every column in [ ], like [6][7][15]")
    idx = [int(n) - 1 for n in found] if found else parse_columns(spec, ncols)
    for i in idx:
        if i < 0 or i >= ncols:
            raise ValueError(f"column {i+1} out of range (file has {ncols} columns)")
    if not idx:
        raise ValueError("no target columns given")
    return idx

def short_target_name(col):
    name = col.split(":")[-1]
    name = re.sub(r"\(.*?\)", "", name).replace("&", "and")
    return re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")

def plant_from_filename(path):
    base = os.path.basename(path)
    return base.split("_")[0] if "_" in base else os.path.splitext(base)[0]


# ---------- models (exact grids) ----------
def build_models():
    return {
        "Linear Regression": (Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]), {}),
        "SVR": (Pipeline([("scaler", StandardScaler()), ("svr", SVR())]),
                {"svr__kernel": ["linear", "rbf"], "svr__C": [0.01, 0.1, 1, 10, 100], "svr__gamma": ["scale"]}),
        "Random Forest": (RandomForestRegressor(random_state=RANDOM_STATE),
                {"n_estimators": [100, 300], "max_depth": [None, 5, 10, 20],
                 "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
                 "max_features": ["sqrt", 0.5, 0.7]}),
        "XGBoost": (XGBRegressor(random_state=RANDOM_STATE),
                {"n_estimators": [100, 300], "max_depth": [3, 6, 10],
                 "learning_rate": [0.01, 0.1, 0.3], "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]}),
        "Gradient Boost": (GradientBoostingRegressor(random_state=RANDOM_STATE),
                {"n_estimators": [100, 300], "max_depth": [3, 6, 10],
                 "learning_rate": [0.01, 0.1, 0.3], "subsample": [0.8, 1.0], "max_features": [0.8, 1.0]}),
        "Polynomial": (Pipeline([("poly", PolynomialFeatures(include_bias=False)),
                 ("scaler", StandardScaler()), ("reg", LinearRegression())]), {"poly__degree": [2, 3]}),
    }

def fit_all(x, y):
    # tune on ALL rows (GridSearchCV cv=5 does the internal CV); no hold-out
    fitted = {}
    for name, (est, grid) in build_models().items():
        print(f"  training {name} ...", flush=True)
        s = GridSearchCV(est, grid, cv=5, scoring="r2", n_jobs=-1); s.fit(x, y)
        fitted[name] = s.best_estimator_
    return fitted

def metrics_row(name, model, experiment, x, y):
    res = cross_validate(model, x, y, cv=CV, scoring=SCORING, n_jobs=-1)
    return {"Experiment": experiment, "Model": name,
            "CV R2 mean": round(res["test_r2"].mean(), 4),
            "CV R2 std": round(res["test_r2"].std(), 4),
            "CV RMSE mean": round(-res["test_rmse"].mean(), 4),
            "CV RMSE std": round(res["test_rmse"].std(), 4),
            "CV MAPE (%) mean": round(-res["test_mape"].mean() * 100, 4),
            "CV MAPE (%) std": round(res["test_mape"].std() * 100, 4)}


# ---------- selection: whichever model wins across all CV metrics (rank aggregate) ----------
def _rank_pick(rows, group):
    cand = [r for r in rows if r["Model"] in group]
    crits = [(lambda r: r["CV R2 mean"], True),          # higher better
             (lambda r: r["CV RMSE mean"], False),       # lower better
             (lambda r: r["CV MAPE (%) mean"], False),   # lower better
             (lambda r: r["CV R2 std"], False)]          # lower std = more stable
    score = {r["Model"]: 0 for r in cand}
    for keyf, higher in crits:
        for rank, r in enumerate(sorted(cand, key=keyf, reverse=higher)):
            score[r["Model"]] += rank                    # 0 = best on that metric
    return min(cand, key=lambda r: (score[r["Model"]], -r["CV R2 mean"]))["Model"]

def auto_pick_tree(rows):
    return _rank_pick(rows, {"Random Forest", "XGBoost", "Gradient Boost"})

def auto_pick_smooth(rows):
    return _rank_pick(rows, {"Linear Regression", "Polynomial"})

def confirm_pick(kind, auto_name, numbered):
    print(f"\nAuto-pick for {kind}: {auto_name}")
    c = input("  press Enter to accept, or type the model number to override: ").strip()
    if c == "": return auto_name
    if c not in numbered: print("  invalid number, keeping auto-pick."); return auto_name
    return numbered[c]


# ---------- saving: SHAP + equation ----------
def save_shap(tree_model, x, outdir, base):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, shap
    explainer = shap.TreeExplainer(tree_model); sv = explainer.shap_values(x)
    shap.summary_plot(sv, x, plot_type="bar", show=False)
    plt.savefig(os.path.join(outdir, f"{base}_bar.png"), dpi=150, bbox_inches="tight"); plt.close()
    shap.summary_plot(sv, x, show=False)
    plt.savefig(os.path.join(outdir, f"{base}_beeswarm.png"), dpi=150, bbox_inches="tight"); plt.close()
    for i in np.argsort(np.abs(sv).mean(axis=0))[::-1][:2]:
        feat = x.columns[i]; shap.dependence_plot(feat, sv, x, show=False)
        slug = re.sub(r"[^0-9A-Za-z]+", "_", feat).strip("_")
        plt.savefig(os.path.join(outdir, f"{base}_dependence_{slug}.png"), dpi=150, bbox_inches="tight"); plt.close()

def save_equation(name, model, x, outdir, base):
    feat = list(x.columns)
    if name == "Polynomial":
        joblib.dump(model, os.path.join(outdir, f"{base}_poly.pkl"))
        poly, scaler, reg = model.named_steps["poly"], model.named_steps["scaler"], model.named_steps["reg"]
        coef = reg.coef_ / scaler.scale_
        intercept = reg.intercept_ - np.sum(reg.coef_ * scaler.mean_ / scaler.scale_)
        terms = [{"coef": float(c), "powers": {feat[j]: int(p[j]) for j in range(len(feat)) if p[j] > 0}}
                 for p, c in zip(poly.powers_, coef)]
        eq = {"intercept": float(intercept), "degree": int(poly.degree), "terms": terms}
        P = poly.transform(x.values)
        assert np.allclose(intercept + P @ coef, model.predict(x)), "poly equation mismatch!"
        path = os.path.join(outdir, f"{base}_poly_eq.json")
    else:
        joblib.dump(model, os.path.join(outdir, f"{base}_linear.pkl"))
        scaler, reg = model.named_steps["scaler"], model.named_steps["reg"]
        coef = reg.coef_ / scaler.scale_
        intercept = reg.intercept_ - np.sum(reg.coef_ * scaler.mean_ / scaler.scale_)
        eq = {"intercept": float(intercept), "coefficients": {feat[i]: float(coef[i]) for i in range(len(feat))}}
        assert np.allclose(intercept + x.values @ coef, model.predict(x)), "linear equation mismatch!"
        path = os.path.join(outdir, f"{base}_linear_eq.json")
    with open(path, "w") as f: json.dump(eq, f, indent=2)
    return os.path.basename(path)


# ---------- full re-runnable notebook ----------
SETUP_CELL = """from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, mean_absolute_percentage_error
from xgboost import XGBRegressor

cv = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = {'r2': 'r2',
           'rmse': 'neg_root_mean_squared_error',
           'mape': make_scorer(mean_absolute_percentage_error, greater_is_better=False)}

def report_cv(name, estimator):
    res = cross_validate(estimator, x, y, cv=cv, scoring=scoring, n_jobs=-1)
    print(f"{name}")
    print(f"  CV R2   : {res['test_r2'].mean():.4f} ± {res['test_r2'].std():.4f}")
    print(f"  CV RMSE : {-res['test_rmse'].mean():.4f} ± {res['test_rmse'].std():.4f}")
    print(f"  CV MAPE%: {-res['test_mape'].mean()*100:.4f} ± {res['test_mape'].std()*100:.4f}")

print("\\n=== REGRESSION MODELS ===\\n")"""

MODEL_CELLS = {
 "Linear Regression":
"""# Linear Regression
reg_pipe = Pipeline([('scaler', StandardScaler()), ('reg', LinearRegression())])
reg_grid = GridSearchCV(reg_pipe, {}, cv=5, scoring='r2', n_jobs=-1)
reg_grid.fit(x, y)
print("Linear Regression best params:", reg_grid.best_params_)
best_reg = reg_grid.best_estimator_
report_cv('Linear Regression', best_reg)""",
 "SVR":
"""# SVR
svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR())])
svr_grid = GridSearchCV(svr_pipe,
    {'svr__kernel': ['linear', 'rbf'], 'svr__C': [0.01, 0.1, 1, 10, 100], 'svr__gamma': ['scale']},
    cv=5, scoring='r2', n_jobs=-1)
svr_grid.fit(x, y)
print("SVR best params:", svr_grid.best_params_)
best_svr = svr_grid.best_estimator_
report_cv('SVR', best_svr)""",
 "Random Forest":
"""# Random Forest Regressor
rfr_grid = GridSearchCV(RandomForestRegressor(random_state=42),
    {'n_estimators': [100, 300], 'max_depth': [None, 5, 10, 20],
     'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4],
     'max_features': ['sqrt', 0.5, 0.7]},
    cv=5, scoring='r2', n_jobs=-1)
rfr_grid.fit(x, y)
print("RF best params:", rfr_grid.best_params_)
best_rfr = rfr_grid.best_estimator_
report_cv('Random Forest', best_rfr)""",
 "XGBoost":
"""# XGBoost Regressor
xgb_grid = GridSearchCV(XGBRegressor(random_state=42),
    {'n_estimators': [100, 300], 'max_depth': [3, 6, 10],
     'learning_rate': [0.01, 0.1, 0.3], 'subsample': [0.8, 1.0], 'colsample_bytree': [0.8, 1.0]},
    cv=5, scoring='r2', n_jobs=-1)
xgb_grid.fit(x, y)
print("XGBoost best params:", xgb_grid.best_params_)
best_xgb = xgb_grid.best_estimator_
report_cv('XGBoost', best_xgb)""",
 "Gradient Boost":
"""# Gradient Boosting Regressor
gbr_grid = GridSearchCV(GradientBoostingRegressor(random_state=42),
    {'n_estimators': [100, 300], 'max_depth': [3, 6, 10],
     'learning_rate': [0.01, 0.1, 0.3], 'subsample': [0.8, 1.0], 'max_features': [0.8, 1.0]},
    cv=5, scoring='r2', n_jobs=-1)
gbr_grid.fit(x, y)
print("Gradient Boosting best params:", gbr_grid.best_params_)
best_gbr = gbr_grid.best_estimator_
report_cv('Gradient Boosting', best_gbr)""",
 "Polynomial":
"""# Polynomial
poly_pipe = Pipeline([('poly', PolynomialFeatures(include_bias=False)),
                      ('scaler', StandardScaler()), ('reg', LinearRegression())])
poly_grid = GridSearchCV(poly_pipe, {'poly__degree': [2, 3]}, cv=5, scoring='r2', n_jobs=-1)
poly_grid.fit(x, y)
print("Polynomial best params:", poly_grid.best_params_)
best_poly = poly_grid.best_estimator_
report_cv('Polynomial', best_poly)""",
}

def _shap_cell(tree_name):
    v = VARNAME[tree_name]
    return (f"# SHAP on the chosen tree model: {tree_name}\n"
            "import shap, numpy as np\n"
            f"explainer   = shap.TreeExplainer({v})\n"
            "shap_values = explainer.shap_values(x)\n"
            "shap.summary_plot(shap_values, x, plot_type='bar')\n"
            "shap.summary_plot(shap_values, x)\n"
            "mean_abs = np.abs(shap_values).mean(axis=0)\n"
            "order    = np.argsort(mean_abs)[::-1]\n"
            "for i in order[:2]:\n"
            "    print('Dependence plot for:', x.columns[i])\n"
            "    shap.dependence_plot(x.columns[i], shap_values, x)")

def _pyomo_cell(smooth_name, base):
    if smooth_name == "Polynomial":
        return (f"# Save the chosen smooth model ({smooth_name}) for Pyomo\n"
                "import numpy as np, json, joblib\n"
                f'joblib.dump(best_poly, "{base}_poly.pkl")\n'
                "poly, scaler, reg = best_poly.named_steps['poly'], best_poly.named_steps['scaler'], best_poly.named_steps['reg']\n"
                "coef_real = reg.coef_ / scaler.scale_\n"
                "intercept_real = reg.intercept_ - np.sum(reg.coef_ * scaler.mean_ / scaler.scale_)\n"
                "feature_names = list(x.columns)\n"
                "terms = [{'coef': float(c),\n"
                "          'powers': {feature_names[j]: int(p[j]) for j in range(len(feature_names)) if p[j] > 0}}\n"
                "         for p, c in zip(poly.powers_, coef_real)]\n"
                "equation = {'intercept': float(intercept_real), 'degree': int(poly.degree), 'terms': terms}\n"
                "P = poly.transform(x.values)\n"
                "assert np.allclose(intercept_real + P @ coef_real, best_poly.predict(x)), 'mismatch!'\n"
                f'json.dump(equation, open("{base}_poly_eq.json", "w"), indent=2)\n'
                "print('saved. degree', equation['degree'], 'terms', len(terms))")
    return (f"# Save the chosen smooth model ({smooth_name}) for Pyomo\n"
            "import numpy as np, json, joblib\n"
            f'joblib.dump(best_reg, "{base}_linear.pkl")\n'
            "scaler, reg = best_reg.named_steps['scaler'], best_reg.named_steps['reg']\n"
            "coef_real = reg.coef_ / scaler.scale_\n"
            "intercept_real = reg.intercept_ - np.sum(reg.coef_ * scaler.mean_ / scaler.scale_)\n"
            "feature_names = list(x.columns)\n"
            "equation = {'intercept': float(intercept_real),\n"
            "            'coefficients': {feature_names[i]: float(coef_real[i]) for i in range(len(feature_names))}}\n"
            "assert np.allclose(intercept_real + x.values @ coef_real, best_reg.predict(x)), 'mismatch!'\n"
            f'json.dump(equation, open("{base}_linear_eq.json", "w"), indent=2)\n'
            "print('saved. intercept', equation['intercept'])")

def save_notebook(outdir, base, csv_name, input_cols, target_col, tree_name, smooth_name):
    import nbformat as nbf
    inputs_repr = "[\n    " + ",\n    ".join(repr(c) for c in input_cols) + "\n]"
    cells = [
        f'import pandas as pd\ndf = pd.read_csv("{csv_name}")\ndf',
        'df.isna().sum()',
        'df.duplicated().sum()',
        f'x = df[{inputs_repr}]\ny = df[{target_col!r}]',
        SETUP_CELL,
        MODEL_CELLS["Linear Regression"], MODEL_CELLS["SVR"], MODEL_CELLS["Random Forest"],
        MODEL_CELLS["XGBoost"], MODEL_CELLS["Gradient Boost"], MODEL_CELLS["Polynomial"],
        # CV scores for all models
        ("models = {'Linear Regression': best_reg, 'SVR': best_svr, 'Random Forest': best_rfr,\n"
         "          'XGBoost': best_xgb, 'Gradient Boost': best_gbr, 'Polynomial': best_poly}\n"
         "print('\\n=== CV SCORES ===\\n')\n"
         "for name, model in models.items():\n"
         "    report_cv(name, model)"),
        # excel export
        ("import numpy as np\n"
         "rows = []\n"
         "for name, m in models.items():\n"
         "    res = cross_validate(m, x, y, cv=cv, scoring=scoring, n_jobs=-1)\n"
         f"    rows.append({{'Experiment': '{base}', 'Model': name,\n"
         "        'CV R2 mean': round(res['test_r2'].mean(), 4), 'CV R2 std': round(res['test_r2'].std(), 4),\n"
         "        'CV RMSE mean': round(-res['test_rmse'].mean(), 4), 'CV RMSE std': round(res['test_rmse'].std(), 4),\n"
         "        'CV MAPE (%) mean': round(-res['test_mape'].mean()*100, 4),\n"
         "        'CV MAPE (%) std': round(res['test_mape'].std()*100, 4)})\n"
         "results_df = pd.DataFrame(rows)\n"
         f'results_df.to_excel("{base}.xlsx", index=False)\n'
         "print(results_df)"),
        _shap_cell(tree_name),
        _pyomo_cell(smooth_name, base),
    ]
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_code_cell(c) for c in cells]
    with open(os.path.join(outdir, f"{base}.ipynb"), "w") as f:
        nbf.write(nb, f)


# ---------- run one plant + one target ----------
def run_surrogates(csv_path, input_cols, target_col):
    df = pd.read_csv(csv_path).dropna(how="all").reset_index(drop=True)
    nulls = int(df[input_cols + [target_col]].isna().sum().sum())
    if nulls > 0:
        print(f"\nERROR: {nulls} null value(s) in selected columns. Fix the dataset and re-run."); sys.exit(1)
    dups = int(df.duplicated().sum())
    if dups > 0:
        print(f"  note: dropping {dups} duplicate row(s)."); df = df.drop_duplicates().reset_index(drop=True)

    x, y = df[input_cols], df[target_col]
    base = f"{plant_from_filename(csv_path)}_{short_target_name(target_col)}"
    outdir = os.getcwd()                                   # save into the folder you ran from
    dest_csv = os.path.join(outdir, os.path.basename(csv_path))
    if os.path.abspath(csv_path) != os.path.abspath(dest_csv):
        shutil.copy(csv_path, dest_csv)

    print(f"\nRun: {base}   ({len(df)} rows, {len(input_cols)} inputs)  ->  {outdir}\n")
    fitted = fit_all(x, y)

    order = ["Linear Regression", "SVR", "Random Forest", "XGBoost", "Gradient Boost", "Polynomial"]
    rows = [metrics_row(n, fitted[n], base, x, y) for n in order]
    results_df = pd.DataFrame(rows)
    results_df.to_excel(os.path.join(outdir, f"{base}.xlsx"), index=False)

    # print the exact same table as the Excel file; the index (1-6) is the model number
    table = results_df.copy()
    table.index = range(1, len(table) + 1)
    print("\n" + table.to_string())
    numbered = {str(k): r["Model"] for k, r in enumerate(rows, 1)}

    tree_name = confirm_pick("TREE model (SHAP)", auto_pick_tree(rows), numbered)
    smooth_name = confirm_pick("SMOOTH model (Pyomo)", auto_pick_smooth(rows), numbered)

    print(f"\nUsing {tree_name} for SHAP and {smooth_name} for Pyomo. Saving ...")
    save_shap(fitted[tree_name], x, outdir, base)
    eq_file = save_equation(smooth_name, fitted[smooth_name], x, outdir, base)
    save_notebook(outdir, base, os.path.basename(csv_path), input_cols, target_col, tree_name, smooth_name)
    print(f"\nDone. Folder: {outdir}\n  {base}.xlsx, {base}.ipynb, SHAP PNGs, {eq_file}")


# =====================================================================
# TEMPLATES for the generated notebook / script (cells) and the Streamlit app.
# @@TOKENS@@ are filled in by fill().
# Knobs are a LIST per plant, so one knob or several work the same way.
# Units, the objective, the constraints and the extra quantities all come from what you typed in cluster.py.
# =====================================================================
NB_INTRO = r'''# Cluster optimization layer

Loads the **real surrogate equations** (the saved `*_eq.json` files) for @@PLANT_LIST@@, builds a
Pyomo model where each plant's **knobs** (the inputs chosen in cluster.py) are the decision variables,
and solves the objective and constraints below. It then sweeps the first constraint's target and
plots the result.

**Objective:** @@OBJ_TEXT@@

**Constraints:** @@CONS_TEXT@@.@@NET_NOTE@@'''

NB_IMPORTS = r'''import os, re, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyomo.environ import (ConcreteModel, Var, Objective, ConstraintList,
                           NonNegativeReals, minimize, maximize, value, exp)
from pyomo.opt import SolverFactory, TerminationCondition

# solver statuses that count as a successful solve
OK_TERM = (TerminationCondition.optimal, TerminationCondition.locallyOptimal)'''

NB_CONFIG = r'''# Each plant: its dataset, its inputs, which inputs are the knobs, and its equation files.
# Paths are relative to this notebook (which lives in the same folder as the plant folders).

## The knobs are the only inputs the optimiser changes.
## Every other input is held fixed: the dataset median, unless you typed a value in cluster.py.
## 'extras' holds the other targets you chose to track (water use, ...): quantity key -> equation file.

PLANTS = {
@@PLANTS@@
}

# Plants whose 'Net' output is electrical power. Any other plant's 'Net' is a different
# quantity, so it is reported separately and kept out of the power sum.
POWER_PLANTS = @@POWER@@

# what to optimise and what to hold to (typed in cluster.py)
#   sense: 'min' or 'max'      qty: 'capture', 'spend', 'net' or an extra quantity key      op: '==', '>=' or '<='
# The FIRST constraint is the target that the sweep changes; the others stay fixed.
OBJECTIVE = @@OBJECTIVE@@
CONSTRAINTS = @@CONSTRAINTS@@

SOLVER_NAME = @@SOLVER@@
SOLVER_OPTIONS = @@SOLVER_OPTIONS@@

# short table headers for knobs: a word in the knob's name -> its header (add your own)
KNOB_SHORT = @@KNOB_SHORT@@

# the name of every quantity (the built-ins and each extra target you chose)
QTY_LABEL = @@QTY_LABEL@@

# small helpers that read units and short names out of the column names, and describe the objective
@@HELPERS@@

# units come from the column names chosen in cluster.py (the text in the first brackets)
UNITS = @@UNITS@@
U_CAP, U_COST, U_NET, U_SPEND = UNITS['capture'], UNITS['cost'], UNITS['net'], UNITS['spend']

# the extra quantities (every quantity key that starts with 'x:')
EXTRAS = [q for q in QTY_LABEL if q.startswith('x:')]

# text for headers, labels and printouts
OBJ_TEXT = objective_text(OBJECTIVE, UNITS)
OBJ_LABEL = ('Minimum ' if OBJECTIVE['sense'] == 'min' else 'Maximum ') + qty_text(OBJECTIVE['qty'], UNITS)
Q0 = CONSTRAINTS[0]['qty']
TARGET_LABEL = with_unit(QTY_LABEL[Q0] + ' target', UNITS[Q0])      # the swept target, e.g. 'CO2 capture target (tons/hr)'

# every (plant, knob) pair is one decision variable
KEYS = [(n, k) for n, p in PLANTS.items() for k in p['knobs']]'''

NB_LOAD = r'''# Load each plant's equations + its fixed inputs & knob ranges, and report data quality.
for name, p in PLANTS.items():
    df = pd.read_csv(p['csv']).dropna(how='all')        # drop only the trailing fully-blank row
    nulls = int(df.isna().sum().sum())                  # real missing cells  -> want 0
    dups  = int(df.duplicated().sum())                  # duplicate rows       -> want 0
    inputs = p['inputs']                                # the inputs typed for this plant in cluster.py

    # the knobs are optimised; the other inputs are held at their median (or the value typed in cluster.py)
    p['fixed']  = {f: float(df[f].median()) for f in inputs if f not in p['knobs']}
    p['fixed'].update(p.get('fixed_override', {}))      # fixed_override holds any fixed values you typed yourself in cluster.py, so they replace the dataset medians

    # knob ranges come from the dataset, unless overridden in cluster.py
    p['bounds'] = {k: tuple(p.get('bounds_override', {}).get(k) or (float(df[k].min()), float(df[k].max())))
                   for k in p['knobs']}

    # p['CO2'] is the path string to the equation file; json.load turns the file into a Python dict
    # p['eqCO2'] = ... stores that dict under a new key
    p['eqCO2']   = json.load(open(p['CO2']))
    p['eqCost']  = json.load(open(p['Cost']))
    p['eqNet']   = json.load(open(p['Net'])) if p.get('Net') else None
    p['eqX']     = {q: json.load(open(path)) for q, path in p.get('extras', {}).items()}   # the extra quantities this plant has

    # short label + unit for each knob, read from its column name (the full names print in 'Knob values' below)
    parts = []
    for i, (k, (lo, hi)) in enumerate(p['bounds'].items()):
        lab = short_knob(k) or f'Knob {i + 1}'
        u = unit_of(k)
        unit_txt = (u if u == '%' else ' ' + u) if u else ''
        parts.append(f"{lab} {lo:.1f}-{hi:.1f}{unit_txt}")
    print(f"{name:9}  nulls={nulls}  duplicates={dups}  {', '.join(parts)}  ({len(df)} rows)")'''

NB_MODEL = r'''## PLANTS.keys() gives the plant names
## m.E[name, knob] is the variable for that plant's knob

def inputs_at(p, side):
    # the plant's inputs with every knob at its lowest (side=0) or highest (side=1) bound
    return {**p['fixed'], **{k: p['bounds'][k][side] for k in p['knobs']}}

def knob_cell(p, side):
    # one knob -> the number; several knobs -> 'a / b / c'
    v = [p['bounds'][k][side] for k in p['knobs']]
    return v[0] if len(v) == 1 else ' / '.join(f'{x:.1f}' for x in v)

def show_table(headers, rows, decs, first_left=True):
    # print a table whose column widths fit the headers and the values
    # headers: column names | rows: lists of values (text, number or None) | decs: decimals for each column
    txt = [['' if v is None else v if isinstance(v, str) else f"{v:.{d}f}" for v, d in zip(r, decs)] for r in rows]
    w = [max([len(h)] + [len(r[i]) for r in txt]) + 2 for i, h in enumerate(headers)]
    line = '-' * sum(w)
    def fmt(cells):
        return ''.join(f"{c:<{w[i]}}" if (i == 0 and first_left) else f"{c:>{w[i]}}" for i, c in enumerate(cells))
    print(fmt(headers))
    print(line)
    for r in txt:
        if r[0] == 'TOTAL':
            print(line)
        print(fmt(r))

def to_df(rows, headers, decs):
    # the same table as a dataframe, each number column rounded to its decimals (text columns left alone)
    df = pd.DataFrame(rows, columns=headers)
    for h, d in zip(headers, decs):
        if d is not None and pd.api.types.is_numeric_dtype(df[h]):
            df[h] = df[h].round(d)
    return df


def build_model(target):
    """Solve OBJECTIVE subject to CONSTRAINTS. `target` replaces the FIRST constraint's value
    (the sweep changes it); the other constraints keep the values typed in cluster.py.
    Decision variables = each plant's knobs (the inputs chosen in cluster.py)."""
    m = ConcreteModel()
    m.E = Var(KEYS, domain=NonNegativeReals)          # one variable per (plant, knob)
    for (n, k) in KEYS:
        m.E[n, k].setlb(PLANTS[n]['bounds'][k][0]); m.E[n, k].setub(PLANTS[n]['bounds'][k][1])       #lb is lower bound, ub is upper bound

    def vmap(name):      # vmap is values map. feature values for this plant: fixed inputs + the knob variables
        v = dict(PLANTS[name]['fixed']);       # copy the plant's fixed inputs
        for k in PLANTS[name]['knobs']:
            v[k] = m.E[name, k];               # add each knob, as a Pyomo variable
        return v

    # per-plant outputs, rebuilt straight from the real equations
    # n = name; the key (the plant name)
    # p = the value
    # store the formulas in a dict on the model (m.CO2, m.Net, m.Cost, m.X)
    # 'm.'  means it's stored on the model object m

    m.CO2   = {n: equation_value(p['eqCO2'],   vmap(n)) for n, p in PLANTS.items()}                  # capture amount
    m.Net   = {n: equation_value(p['eqNet'],   vmap(n)) for n, p in PLANTS.items() if p['eqNet']}    # net output (only plants that have one)
    m.Cost  = {n: equation_value(p['eqCost'],  vmap(n)) for n, p in PLANTS.items()}                  # cost per unit captured
    m.X     = {(q, n): equation_value(eqx, vmap(n)) for n, p in PLANTS.items() for q, eqx in p['eqX'].items()}   # extra quantities, per (quantity, plant)

    # objective: minimise or maximise one quantity (capture, spend, net power or an extra), as typed in cluster.py
    m.obj = Objective(expr=qty_expr(m, OBJECTIVE['qty'], PLANTS, POWER_PLANTS),
                      sense=minimize if OBJECTIVE['sense'] == 'min' else maximize)

    # constraints: each one is  quantity  ==, >= or <=  value
    m.cons = ConstraintList()
    for i, c in enumerate(CONSTRAINTS):
        rhs = target if i == 0 else c['value']
        expr = compare(qty_expr(m, c['qty'], PLANTS, POWER_PLANTS), c['op'], rhs)
        if isinstance(expr, (bool, np.bool_)):      # the quantity does not depend on any knob: always met, or never
            if not expr:
                raise RuntimeError(f"{constraint_text(c, UNITS, rhs)} can never be met (that quantity does not depend on the knobs).")
            continue
        m.cons.add(expr)
    return m'''

NB_SOLVE = r'''# single solve, to test one target (the first constraint's value you typed in cluster.py)
solver = SolverFactory(SOLVER_NAME)
for opt, val in SOLVER_OPTIONS.items():
    solver.options[opt] = val

print('Objective  :', OBJ_TEXT)
for c in CONSTRAINTS:
    print('Constraint :', constraint_text(c, UNITS))

m = build_model(target=CONSTRAINTS[0]['value'])
res = solver.solve(m)
if res.solver.termination_condition not in OK_TERM:
    raise RuntimeError('No feasible solution for the objective and constraints above. Check them and the knob bounds.')

# trying to find the best combo of knob values for the objective, within the constraints
# The knobs (m.E) are the only free variables. The solver tries values for them.
# The rest are calculated from the knobs, using the equations. They aren't searched for.

print()
print(f"Objective value : {value(m.obj):,.2f} {UNITS[OBJECTIVE['qty']]}   ({OBJ_TEXT})")
for c in CONSTRAINTS:
    actual = value(qty_expr(m, c['qty'], PLANTS, POWER_PLANTS))
    print(f"  {qty_text(c['qty'], UNITS)} = {actual:,.2f}   (asked: {c['op']} {c['value']:,.2f})")
print()

print('Knob values :')
for n, p in PLANTS.items():
    print(f"  {n}: " + ', '.join(f"{k} = {value(m.E[n, k]):.1f}" for k in p['knobs']))
print()
print(with_unit('CO2 product per plant', U_CAP), ':', {n: round(value(m.CO2[n]), 1) for n in PLANTS})
print('Total CO2 product :', round(sum(value(m.CO2[n]) for n in PLANTS), 1), U_CAP)

# net power sums the power plants only. any other plant's 'Net' is reported on its own line
if POWER_PLANTS:
    print('Total net :', round(sum(value(m.Net[n]) for n in POWER_PLANTS), 1), U_NET)
for n, p in PLANTS.items():
    if p['eqNet'] and n not in POWER_PLANTS:
        print(f"{n} net output ({p['net_label']}):", round(value(m.Net[n]), 4))
print('Total spend :', round(sum(value(m.Cost[n]) * value(m.CO2[n]) for n in PLANTS), 0), U_SPEND, ' (vs reference, can be negative)')

# the extra quantities you chose to track, per plant and in total
for q in EXTRAS:
    per = {n: round(value(m.X[q, n]), 2) for n in PLANTS if (q, n) in m.X}
    print(qty_text(q, UNITS), 'per plant :', per)
    print('Total', qty_text(q, UNITS), ':', round(sum(value(m.X[q, n]) for n in PLANTS if (q, n) in m.X), 2))

# per-plant check table: spend = cost per unit x amount captured. The TOTAL row adds the plants up.
# The knob columns use short headers read from the knob names (see KNOB_SHORT); the full names are in 'Knob values' above.
# Each extra quantity gets a column (blank for a plant that does not have it).
heads = knob_heads(PLANTS)
max_k = len(heads)
hdr = (['Plant'] + heads + [with_unit('Capture', U_CAP), with_unit('Cost', U_COST), with_unit('Cost', U_SPEND)]
       + [qty_text(q, UNITS) for q in EXTRAS])
decs = [None] + [2] * max_k + [2, 2, 2] + [2] * len(EXTRAS)
rows = []
tot_cap = tot_hr = tot_net = 0
tot_x = {q: 0 for q in EXTRAS}
for n, p in PLANTS.items():
    cap = value(m.CO2[n]); per_unit = value(m.Cost[n]); spend = per_unit * cap
    tot_cap += cap; tot_hr += spend
    if n in POWER_PLANTS and p['eqNet']:
        tot_net += value(m.Net[n])
    xs = [value(m.X[q, n]) if (q, n) in m.X else None for q in EXTRAS]
    for q, xv in zip(EXTRAS, xs):
        if xv is not None:
            tot_x[q] += xv
    kv = [value(m.E[n, k]) for k in p['knobs']] + [None] * (max_k - len(p['knobs']))
    rows.append([n] + kv + [cap, per_unit, spend] + xs)
rows.append(['TOTAL'] + [None] * max_k + [tot_cap, None, tot_hr] + [tot_x[q] for q in EXTRAS])
print()
show_table(hdr, rows, decs)
totals = {'capture': tot_cap, 'spend': tot_hr, 'net': tot_net, **tot_x}
print(f"Check: {qty_text(OBJECTIVE['qty'], UNITS)} summed over the plants = {totals[OBJECTIVE['qty']]:,.2f}  vs  objective = {value(m.obj):,.2f}")'''

NB_SWEEP = r'''# sweep the target of the first constraint (loop over one target)
# feasible band: the lowest and highest total CO2 capture the cluster can reach (used in Table A)
# '**' in front of a dict means "unpack this dict's key-value pairs into the new dict here."
# picks a target, and the solver chooses the knob values (within those bounds) that give the best objective.

# one knob: the two ends of its range are enough (more knob -> more capture)
# several knobs: "all lowest" / "all highest" may not give the true min / max capture,
# so we sample random points inside the knob ranges instead
rng = np.random.default_rng(0)

def capture_range(p, n=@@N_SAMPLES@@):
    ks = p['knobs']
    if len(ks) == 1:
        vals = [equation_value(p['eqCO2'], inputs_at(p, s)) for s in (0, 1)]
    else:
        pts = [{k: rng.uniform(*p['bounds'][k]) for k in ks} for _ in range(n)]
        vals = [equation_value(p['eqCO2'], {**p['fixed'], **pt}) for pt in pts]
    return min(vals), max(vals)

lo = sum(capture_range(p)[0] for p in PLANTS.values())
hi = sum(capture_range(p)[1] for p in PLANTS.values())

targets = np.linspace(@@T_MIN@@, @@T_MAX@@, @@SWEEP_N@@)       # range confirmed in cluster.py (for the first constraint's quantity)

# Sweep the targets, warm-starting from the previous solution to make the sweep smoother
# A warm start in mathematical optimization means giving the solver a good initial guess for the decision variables
# before it starts searching, rather than starting from scratch (a "cold start" using zeros or default bounds).
# A target the constraints can't meet is skipped.

costs, effs, ok = [], [], []
prev = None                 # Initializes prev as None so the first target in the loop runs without a warm start
for t in targets:
    try:
        m = build_model(t)    # builds a fresh optimization model instance m parameterized for the current target t
    except RuntimeError as err:
        print(f"  {TARGET_LABEL} = {fmt_num(t)}: {err}")
        continue
    if prev:                                   # warm-start from the previous solution (smoother sweep)
        for key in KEYS: m.E[key].set_value(prev[key])  # Sets the initial guess for each (plant, knob) to its optimal value from the previous step.
    res = solver.solve(m)
    if res.solver.termination_condition not in OK_TERM:
        print(f"  {TARGET_LABEL} = {fmt_num(t)}: no feasible solution, skipped")
        continue
    ok.append(t)
    costs.append(value(m.obj))
    effs.append({key: value(m.E[key]) for key in KEYS})
    prev = effs[-1]
targets = np.array(ok)
if len(targets) == 0:
    raise RuntimeError('No target in the sweep range is feasible. Check the objective and constraints.')

# TABLE A: knob limits, the CO2 product at each, its cost, and the extra from lowest to highest
hdrA = ['Plant', 'Lowest knob', with_unit('Lowest', U_CAP), with_unit('Lowest Cost', U_SPEND),
        'Highest knob', with_unit('Highest', U_CAP), with_unit('Highest Cost', U_SPEND),
        f'Extra {U_CAP}', f'Extra {U_SPEND}', f'Extra {U_COST}']
decsA = [None, 1, 1, 0, 1, 1, 0, 1, 0, 1]
rowsA = []
total_cost_lo = total_cost_hi = 0
for n, p in PLANTS.items():
    inputs_lo = inputs_at(p, 0)                             # inputs with every knob at its lowest
    inputs_hi = inputs_at(p, 1)                             # inputs with every knob at its highest
    co2_lo = equation_value(p['eqCO2'], inputs_lo)          # capture amount
    co2_hi = equation_value(p['eqCO2'], inputs_hi)
    cost_lo = equation_value(p['eqCost'], inputs_lo) * co2_lo   # cost per unit x amount = spend
    cost_hi = equation_value(p['eqCost'], inputs_hi) * co2_hi
    total_cost_lo += cost_lo
    total_cost_hi += cost_hi
    extra_tons = co2_hi - co2_lo                            # extra capture from lowest to highest knob values
    extra_cost = cost_hi - cost_lo                          # extra spend from lowest to highest knob values
    rowsA.append([n, knob_cell(p, 0), co2_lo, cost_lo, knob_cell(p, 1), co2_hi, cost_hi,
                  extra_tons, extra_cost, extra_cost / extra_tons])
rowsA.append(['TOTAL', None, lo, total_cost_lo, None, hi, total_cost_hi,
              hi - lo, total_cost_hi - total_cost_lo, (total_cost_hi - total_cost_lo) / (hi - lo)])
print("TABLE A: knob limits, the CO2 product and cost at each, and the extra from lowest to highest")
show_table(hdrA, rowsA, decsA)

names = list(PLANTS)

# SWEEP TABLE: one row per target, everything side by side
notes = [f"SWEEP TABLE: each row solves '{OBJ_TEXT}', with the first constraint set to the target in the first column.",
         "Knob values are chosen automatically by the solver (best objective within the constraints).",
         f"Each plant's values are then used to calculate its {with_unit('CO2 product', U_CAP)} and its {with_unit('cost', U_SPEND)} ({U_SPEND} = {U_COST} x {U_CAP}).",
         "Constraints: " + '; '.join([f"{qty_text(CONSTRAINTS[0]['qty'], UNITS)} {CONSTRAINTS[0]['op']} target"] +
                                     [constraint_text(c, UNITS) for c in CONSTRAINTS[1:]])]
print()
for line in notes:
    print(line)
print()

# one set of knob columns per plant (headers from KNOB_SHORT / the knob names), then its capture and cost;
# after the plants: the cluster totals (capture, spend, net power if any, and each extra quantity)
heads = knob_heads(PLANTS)
colsS = [TARGET_LABEL]
decsS = [1]
for n in names:
    k_n = len(PLANTS[n]['knobs'])
    colsS += [f"{n} {h}" for h in heads[:k_n]] + [with_unit(n, U_CAP), with_unit(f"{n} Cost", U_SPEND)]
    decsS += [1] * k_n + [1, 0]
colsS += ([with_unit('Total', U_CAP), with_unit('Total Cost', U_SPEND)]
          + ([with_unit('Total Net', U_NET)] if POWER_PLANTS else [])
          + [with_unit('Total ' + QTY_LABEL[q], UNITS[q]) for q in EXTRAS])
decsS += [1, 0] + ([1] if POWER_PLANTS else []) + [2] * len(EXTRAS)

rowsS = []
for t, e in zip(targets, effs):        # loop over each target and the knob values that give the best objective
    row = [t]                          # start the row with the target
    tot_co2 = tot_cost = tot_net = 0   # running totals for the cluster-wide capture, spend and net power
    tot_x = {q: 0 for q in EXTRAS}     # running totals for each extra quantity
    for n in names:                    # loop over each plant
        p = PLANTS[n]                              # get the plant data
        kv = {k: e[n, k] for k in p['knobs']}      # this plant's knob values
        v = {**p['fixed'], **kv}                   # build the input dict for this plant: fixed inputs + the knob values
        co2  = equation_value(p['eqCO2'],  v)      # capture amount
        cost = equation_value(p['eqCost'], v) * co2  # cost per unit x amount = spend
        row += list(kv.values()) + [co2, cost]     # add the plant's knob values, capture and spend to the row
        tot_co2  += co2                            # running total of capture across the cluster
        tot_cost += cost                           # running total of spend across the cluster
        if n in POWER_PLANTS and p['eqNet']:
            tot_net += equation_value(p['eqNet'], v)   # running total of net power (power plants only)
        for q, eqx in p['eqX'].items():
            tot_x[q] += equation_value(eqx, v)         # running total of each extra quantity
    rowsS.append(row + [tot_co2, tot_cost] + ([tot_net] if POWER_PLANTS else []) + [tot_x[q] for q in EXTRAS])   # add the cluster-wide totals to the row
show_table(colsS, rowsS, decsS, first_left=False)'''

NB_EXCEL = r'''# pip install openpyxl   (run once in a terminal if you get an ImportError)
# uses the tables built in the sweep cell above (rowsA / hdrA / decsA and rowsS / colsS / decsS) and its notes

dfA = to_df(rowsA, hdrA, decsA)
dfS = to_df(rowsS, colsS, decsS)

with pd.ExcelWriter('cluster_sweep.xlsx', engine='openpyxl') as xw:
    dfA.to_excel(xw, sheet_name='Table A', index=False, startrow=1)
    xw.sheets['Table A'].cell(row=1, column=1,
        value='TABLE A: knob limits, the CO2 product and cost at each, and the extra from lowest to highest')

    dfS.to_excel(xw, sheet_name='Sweep table', index=False, startrow=5)
    for i, line in enumerate(notes, start=1):
        xw.sheets['Sweep table'].cell(row=i, column=1, value=line)

    # widen each column to fit its header
    for name, df in [('Table A', dfA), ('Sweep table', dfS)]:
        ws = xw.sheets[name]
        for j, c in enumerate(df.columns, start=1):
            ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = len(c) + 2

print('saved cluster_sweep.xlsx')'''

NB_PLOT2 = r'''# --- plot 2: how the optimiser sets each plant ---
plt.figure(figsize=(7, 4))
for (n, k) in KEYS:
    label = n if len(PLANTS[n]['knobs']) == 1 else f"{n}: {k}"
    plt.plot(targets, [e[n, k] for e in effs], 'o-', label=label)
plt.xlabel(TARGET_LABEL)
plt.ylabel('Chosen knob value')
plt.title('How each plant is dialled as the target changes')
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.show()'''


APP = r'''## Run it from this folder (needs streamlit + pyomo + the solver installed):
##     python3 -m streamlit run cluster_app.py

"""
cluster_app.py  -  Streamlit app for the cluster optimizer (generated by cluster.py).

Reuses the same surrogate equations and Pyomo model as cluster_opt.ipynb.
Decision variables = each plant's knobs (the inputs chosen in cluster.py).
Objective and constraints = what you typed in cluster.py. The sidebar sets the first constraint's target.
"""

import os, re, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pyomo.environ import (ConcreteModel, Var, Objective, ConstraintList,
                           NonNegativeReals, minimize, maximize, value, exp)
from pyomo.opt import SolverFactory, TerminationCondition

# ---------------------------------------------------------------- paths
BASE = os.path.dirname(os.path.abspath(__file__))          # the folder this file lives in
def rel(*parts): return os.path.join(BASE, *parts)         # path relative to this file

# 'extras' holds the other targets you chose to track (water use, ...): quantity key -> equation file
PLANTS_CFG = {
@@PLANTS@@
}

# Plants whose 'Net' output is electrical power. Any other plant's 'Net' is a different
# quantity, so it is reported separately and kept out of the power sum.
POWER_PLANTS = @@POWER@@

# what to optimise and what to hold to (typed in cluster.py)
#   sense: 'min' or 'max'      qty: 'capture', 'spend', 'net' or an extra quantity key      op: '==', '>=' or '<='
# The FIRST constraint is the target set in the sidebar; the others stay fixed.
OBJECTIVE = @@OBJECTIVE@@
CONSTRAINTS = @@CONSTRAINTS@@

SOLVER_NAME = @@SOLVER@@

# target range confirmed in cluster.py (for the first constraint's quantity)
T_MIN, T_MAX, T_STEP = @@T_MIN@@, @@T_MAX@@, @@STEP@@

# short table headers for knobs: a word in the knob's name -> its header (add your own)
KNOB_SHORT = @@KNOB_SHORT@@

# the name of every quantity (the built-ins and each extra target you chose)
QTY_LABEL = @@QTY_LABEL@@

# small helpers that read units and short names out of the column names, and describe the objective
@@HELPERS@@

# units come from the column names chosen in cluster.py (the text in the first brackets)
UNITS = @@UNITS@@
U_CAP, U_COST, U_NET, U_SPEND = UNITS['capture'], UNITS['cost'], UNITS['net'], UNITS['spend']

# the extra quantities (every quantity key that starts with 'x:')
EXTRAS = [q for q in QTY_LABEL if q.startswith('x:')]

# text for headers, labels and printouts
OBJ_TEXT = objective_text(OBJECTIVE, UNITS)
OBJ_LABEL = ('Minimum ' if OBJECTIVE['sense'] == 'min' else 'Maximum ') + qty_text(OBJECTIVE['qty'], UNITS)
Q0 = CONSTRAINTS[0]['qty']
TARGET_LABEL = with_unit(QTY_LABEL[Q0] + ' target', UNITS[Q0])      # the swept target, e.g. 'CO2 capture target (tons/hr)'


# ---------------------------------------------------------------- equation reader (same as notebook)
def equation_value(eq, vals):
    """intercept + sum(coef * product(input**power)); works on numbers OR Pyomo vars."""
    if 'terms' in eq:                         # polynomial
        scaled = eq.get('scaled', False)
        total = eq['intercept']
        for term in eq['terms']:
            mono = 1.0
            for feat, power in term['powers'].items():
                mono = mono * vals[feat] ** power
            if scaled:
                total += term['coef'] * (mono - term['mean']) / term['scale']
            else:
                total += term['coef'] * mono
    else:                                     # linear
        total = eq['intercept']
        for feat, coef in eq['coefficients'].items():
            total += coef * vals[feat]
    if eq.get('transform') == 'log':
        total = exp(total)
    return total


def knob_keys(P):
    # every (plant, knob) pair is one decision variable
    return [(n, k) for n, p in P.items() for k in p['knobs']]


# ---------------------------------------------------------------- load once (cached)
@st.cache_data(show_spinner="Loading surrogate equations...")
def load_plants():
    P = {}
    for name, cfg in PLANTS_CFG.items():
        df = pd.read_csv(cfg['csv']).dropna(how='all')
        fixed = {f: float(df[f].median()) for f in cfg['inputs'] if f not in cfg['knobs']}
        fixed.update(cfg.get('fixed_override', {}))
        bounds = {k: tuple(cfg.get('bounds_override', {}).get(k) or (float(df[k].min()), float(df[k].max())))
                  for k in cfg['knobs']}
        P[name] = {
            'knobs':     cfg['knobs'],
            'fixed':     fixed,
            'bounds':    bounds,
            'eqCO2':     json.load(open(cfg['CO2'])),
            'eqCost':    json.load(open(cfg['Cost'])),
            'eqNet':     json.load(open(cfg['Net'])) if cfg.get('Net') else None,
            'eqX':       {q: json.load(open(path)) for q, path in cfg.get('extras', {}).items()},
            'net_label': cfg.get('net_label', ''),
        }
    return P

@st.cache_resource(show_spinner=False)
def get_solver():
    return SolverFactory(SOLVER_NAME)


# ---------------------------------------------------------------- Pyomo model (same as notebook)
def build_model(P, target):
    """Solve OBJECTIVE subject to CONSTRAINTS; `target` replaces the first constraint's value."""
    keys = knob_keys(P)
    m = ConcreteModel()
    m.E = Var(keys, domain=NonNegativeReals)
    for (n, k) in keys:
        m.E[n, k].setlb(P[n]['bounds'][k][0]); m.E[n, k].setub(P[n]['bounds'][k][1])

    def vmap(name):
        v = dict(P[name]['fixed'])
        for k in P[name]['knobs']:
            v[k] = m.E[name, k]
        return v

    m.CO2  = {n: equation_value(p['eqCO2'],  vmap(n)) for n, p in P.items()}
    m.Net  = {n: equation_value(p['eqNet'],  vmap(n)) for n, p in P.items() if p['eqNet']}
    m.Cost = {n: equation_value(p['eqCost'], vmap(n)) for n, p in P.items()}
    m.X    = {(q, n): equation_value(eqx, vmap(n)) for n, p in P.items() for q, eqx in p['eqX'].items()}

    m.obj = Objective(expr=qty_expr(m, OBJECTIVE['qty'], P, POWER_PLANTS),
                      sense=minimize if OBJECTIVE['sense'] == 'min' else maximize)
    m.cons = ConstraintList()
    for i, c in enumerate(CONSTRAINTS):
        rhs = target if i == 0 else c['value']
        expr = compare(qty_expr(m, c['qty'], P, POWER_PLANTS), c['op'], rhs)
        if isinstance(expr, (bool, np.bool_)):      # the quantity does not depend on any knob: always met, or never
            if not expr:
                raise RuntimeError(f"{constraint_text(c, UNITS, rhs)} can never be met (that quantity does not depend on the knobs).")
            continue
        m.cons.add(expr)
    return m


def solve_once(P, solver, target, n_starts=@@N_STARTS@@, seed=0, prev=None):
    """Solve one target with warm-start (prev) + random multi-start; return the best."""
    rng = np.random.default_rng(seed)
    keys = knob_keys(P)
    starts = ([prev] if prev is not None else []) + \
             [{(n, k): rng.uniform(*P[n]['bounds'][k]) for (n, k) in keys} for _ in range(n_starts)]
    best = None
    for start in starts:
        m = build_model(P, target)
        for (n, k) in keys:
            lb, ub = P[n]['bounds'][k]
            m.E[n, k].set_value(min(max(start[n, k], lb), ub))
        s = SolverFactory(SOLVER_NAME)      # new solver for every solve
        res = s.solve(m)
        if res.solver.termination_condition not in (TerminationCondition.optimal,
                                                    TerminationCondition.locallyOptimal):
            continue
        c = value(m.obj)
        better = best is None or (c < best['cost'] if OBJECTIVE['sense'] == 'min' else c > best['cost'])
        if better:
            best = {'cost': c,
                    'E':   {key: value(m.E[key]) for key in keys},
                    'CO2': {n: value(m.CO2[n]) for n in P},
                    'Net': {n: value(m.Net[n]) for n in m.Net},
                    'Cost':{n: value(m.Cost[n]) for n in P},
                    'X':   {key: value(m.X[key]) for key in m.X}}
    if best is None:
        raise RuntimeError(f"No feasible solution for target {fmt_num(target)}")
    return best


@st.cache_data(show_spinner="Solving the sweep...")
def run_sweep(_P, _solver, lo, hi, n_points=@@SWEEP_N@@, n_starts=@@N_STARTS@@):
    """Full objective-vs-target sweep (cached). Underscores skip hashing the unhashable args."""
    targets = np.linspace(lo, hi, n_points)
    costs, effs, ok = [], [], []
    prev = None
    for t in targets:
        try:
            best = solve_once(_P, _solver, t, n_starts=n_starts, prev=prev)
        except RuntimeError:
            continue                      # a target the constraints can't meet is skipped
        ok.append(t); costs.append(best['cost']); effs.append(best['E']); prev = best['E']
    if not ok:
        raise RuntimeError("No target in the sweep range is feasible. Check the objective and constraints.")
    return np.array(ok), costs, effs


# ================================================================ UI
st.set_page_config(page_title="Cluster Optimizer", layout="wide")
st.title("Cluster Optimizer")
st.caption("Optimise the cluster (@@PLANT_LIST@@) with the real surrogate equations.")

P = load_plants()
solver = get_solver()
OTHER_NET = [n for n, p in P.items() if p['eqNet'] and n not in POWER_PLANTS]

# --- sidebar controls ---
st.sidebar.header("Controls")
st.sidebar.markdown(f"**Objective:** {OBJ_TEXT}")
for c in CONSTRAINTS[1:]:
    st.sidebar.markdown(f"**Also:** {constraint_text(c, UNITS)}")

target = st.sidebar.number_input(
    f"{qty_text(Q0, UNITS)} {CONSTRAINTS[0]['op']}   (allowed {fmt_num(T_MIN)} to {fmt_num(T_MAX)})",
    value=float(min(max(CONSTRAINTS[0]['value'], T_MIN), T_MAX)), step=float(T_STEP))

n_starts = st.sidebar.number_input(
    "Random starts per solve (1 to 50)",
    value=@@N_STARTS@@, step=1, format="%d",
    help="More starts = more robust against local optima, a bit slower.")

if not (T_MIN <= target <= T_MAX):
    st.error(f"Target {fmt_num(target)} {UNITS[Q0]} is outside the allowed range "
             f"({fmt_num(T_MIN)} to {fmt_num(T_MAX)}). Enter a value inside that range.")
    st.stop()

if not (1 <= n_starts <= 50):
    st.error("Random starts must be between 1 and 50.")
    st.stop()

n_starts = int(n_starts)

# --- single solve at the chosen target ---
try:
    best = solve_once(P, solver, target, n_starts=n_starts)
except Exception as e:
    st.error(str(e))
    st.stop()

st.subheader(f"Best dispatch: {OBJ_TEXT}")
st.caption("Subject to: " + "; ".join([constraint_text(CONSTRAINTS[0], UNITS, target)] +
                                      [constraint_text(c, UNITS) for c in CONSTRAINTS[1:]]))

oq = OBJECTIVE['qty']
fmt_obj = ',.0f' if oq == 'spend' else ',.1f'
totals = {'capture': sum(best['CO2'].values()),
          'spend':   sum(best['Cost'][n] * best['CO2'][n] for n in P),
          'net':     sum(best['Net'][n] for n in POWER_PLANTS if n in best['Net'])}
for q in EXTRAS:
    totals[q] = sum(v for (qq, n), v in best['X'].items() if qq == q)
metrics = [(OBJ_LABEL, f"{best['cost']:{fmt_obj}} {UNITS[oq]}")]
for q in ['capture', 'spend', 'net'] + EXTRAS:
    if q == oq or (q == 'net' and not POWER_PLANTS):
        continue
    metrics.append((QTY_LABEL[q], f"{totals[q]:,.1f} {UNITS[q]}"))
for n in OTHER_NET:
    metrics.append((f"{n}: {P[n]['net_label']}", f"{best['Net'][n]:,.4f}"))
for col, (label, val) in zip(st.columns(len(metrics)), metrics):
    col.metric(label, val)

st.caption("Spend is measured vs each reference plant (no capture), so it can be negative.")

# one column per knob position (headers read from the knob names), then capture, net, cost per unit and each extra quantity
table = {}
for i, h in enumerate(knob_heads(P)):
    table[h] = {n: (f"{best['E'][n, P[n]['knobs'][i]]:.1f}" if len(P[n]['knobs']) > i else '') for n in P}
table[with_unit('CO2', U_CAP)] = {n: round(best['CO2'][n], 1) for n in P}
table[with_unit('Net', U_NET)] = {n: (f"{best['Net'][n]:.1f}" if n in POWER_PLANTS else '—') for n in P}
table[with_unit('Capture cost', U_COST)] = {n: round(best['Cost'][n], 1) for n in P}
for q in EXTRAS:
    table[qty_text(q, UNITS)] = {n: (f"{best['X'][q, n]:.2f}" if (q, n) in best['X'] else '—') for n in P}
st.dataframe(pd.DataFrame(table), width='stretch')

# --- the sweep curves (cached) with the current target marked ---
try:
    targets, costs, effs = run_sweep(P, solver, T_MIN, T_MAX, n_starts=n_starts)
except Exception as e:
    st.error(str(e))
    st.stop()

left, right = st.columns(2)
with left:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(targets, costs, 'o-')
    ax1.axvline(target, color='red', ls='--', lw=1, label='current target')
    ax1.set_xlabel(TARGET_LABEL)
    ax1.set_ylabel(OBJ_LABEL)
    ax1.set_title('Objective at each target')
    ax1.grid(alpha=.3); ax1.legend()
    st.pyplot(fig1)

with right:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    for (n, k) in knob_keys(P):
        label = n if len(P[n]['knobs']) == 1 else f"{n}: {k}"
        ax2.plot(targets, [e[n, k] for e in effs], 'o-', label=label)
    ax2.axvline(target, color='red', ls='--', lw=1)
    ax2.set_xlabel(TARGET_LABEL)
    ax2.set_ylabel('Chosen knob value')
    ax2.set_title('How each plant is dialled')
    ax2.grid(alpha=.3); ax2.legend()
    st.pyplot(fig2)

st.caption("The objective and the other constraints are fixed (typed in cluster.py). Change the target to re-solve instantly.")
'''

NB_EQUATION = r'''## '*' stands for any file ending in _eq.json
## loaded means it was opened with json.load (in the next cell); eq is the contents of the file
## scale measures how spread out that term's values are in your data (std). Wide spread means a big scale, tiny spread means a small scale
## Without scale, a term like x² that swings from 0 to 10,000 would drown out a term that only moves from 0 to 1.

def equation_value(eq, vals):
    """Rebuild one saved surrogate equation.
    eq   : loaded *_eq.json
           poly   -> intercept + terms  (each term: coef, powers[, mean, scale])
           linear -> intercept + coefficients
    vals : {feature_name: number OR Pyomo variable}

    Two optional flags may appear on an equation:
      scaled=True    -> the StandardScaler is kept inside the equation
                        (term = coef * (monomial - mean) / scale). Used when unscaling a
                        high-degree poly over a wide input range would lose precision.
      transform=log  -> the equation predicts log(value); wrap the result in exp() to get
                        back to real units.

    Works with plain numbers (to check if the equation matches the model's prediction on a known row)
    and Pyomo variables (to optimise)."""

    if 'terms' in eq:                         # polynomial
        scaled = eq.get('scaled', False)      # check whether the scaled flag is there. If it isn't, use False.
        total  = eq['intercept']              # start the running total at the intercept (the constant). Each term gets added to it.
        for term in eq['terms']:              # go through the terms one at a time
            mono = 1.0                        # mono is short for monomial, one term's product of inputs. start with mono = 1 because 1 is the "do nothing" number for multiplication
            for feat, power in term['powers'].items():
                mono = mono * vals[feat] ** power
            if scaled:
                total += term['coef'] * (mono - term['mean']) / term['scale']
            else:
                total += term['coef'] * mono
    else:                                      # linear
        total = eq['intercept']
        for feat, coef in eq['coefficients'].items():
            total += coef * vals[feat]

    if eq.get('transform') == 'log':           # equation is in log space -> back to real units
        total = exp(total)
    return total'''

NB_PLOT1 = r'''# plot 1: objective at each target
plt.figure(figsize=(7, 4))
plt.plot(targets, costs, 'o-')
plt.xlabel(TARGET_LABEL)                       # CO2 Captured also being referred to as CO2 Product in this code
plt.ylabel(OBJ_LABEL)
plt.title('Objective at each target')
plt.grid(alpha=.3); plt.tight_layout(); plt.show()'''


# =====================================================================
# generation helpers
# =====================================================================
def fill(tpl, **kw):
    for k, v in kw.items():
        tpl = tpl.replace(f"@@{k}@@", str(v))
    return tpl


def plants_literal(cfg, app=False):
    # app=True writes rel('PC', 'file') path calls, otherwise plain relative path strings
    def fmt(path):
        if app:
            return "rel(" + ", ".join(repr(x) for x in path.split("/")) + ")"
        return repr(path)
    lines = []
    for n, p in cfg["plants"].items():
        lines.append(f"    {n!r}: {{")
        lines.append(f"        'csv':    {fmt(p['csv'])},")
        lines.append(f"        'knobs':  {p['knobs']!r},")
        lines.append(f"        'inputs': {p['inputs']!r},")
        lines.append(f"        'CO2':    {fmt(p['eq']['capture'])},")
        if "net" in p["eq"]:
            lines.append(f"        'Net':    {fmt(p['eq']['net'])},")
            lines.append(f"        'net_label': {p['roles']['net']!r},")
        lines.append(f"        'Cost':   {fmt(p['eq']['cost'])},")
        if p.get("extras"):
            items = ", ".join(f"{q!r}: {fmt(path)}" for q, path in p["extras"].items())
            lines.append(f"        'extras': {{{items}}},")
        if p["fixed_override"]:
            lines.append(f"        'fixed_override': {p['fixed_override']!r},")
        if p["bounds_override"]:
            lines.append(f"        'bounds_override': {({k: tuple(v) for k, v in p['bounds_override'].items()})!r},")
        lines.append("    },")
    return "\n".join(lines)


# ---------- extra quantities: any other target you pick is tracked as a quantity ----------
def qty_name(col):
    # a column's quantity name: the text after the last ':' (the group prefix is dropped), unit kept
    return col.split(":")[-1].strip()

def qty_key(col):
    # the key that matches the same quantity across plants: its name + unit, lower case
    return "x:" + re.sub(r"\s+", " ", qty_name(col)).lower()

def qty_label(col):
    # the quantity's display name: its name with the unit removed
    return re.sub(r"\s*\([^()]*\)", "", qty_name(col), count=1).strip()

def extra_quantities(cfg):
    # {key: {'label', 'unit', 'plants'}} for the extra targets, across all plants
    reg = {}
    for n, p in cfg["plants"].items():
        for q, col in p.get("extra_cols", {}).items():
            e = reg.setdefault(q, {"label": qty_label(col), "unit": unit_of(col), "plants": []})
            e["plants"].append(n)
    return reg


def cluster_units(cfg):
    # read the capture, cost, net and extra-quantity units out of the chosen column names (the first brackets)
    units = {}
    for role in ("capture", "cost"):
        found = {n: unit_of(p["roles"][role]) for n, p in cfg["plants"].items()}
        if len(set(found.values())) > 1:
            print(f"  WARNING: the {role} unit differs between plants {found}. The totals add them as if they were the same.")
        units[role] = next(iter(found.values()))
    net = {n: unit_of(p["roles"]["net"]) for n, p in cfg["plants"].items() if p.get("is_power")}
    if len(set(net.values())) > 1:
        print(f"  WARNING: the net power unit differs between plants {net}. The total adds them as if they were the same.")
    units["net"] = next(iter(net.values()), "")
    units["spend"] = unit_times(units["cost"], units["capture"])      # cost x capture, e.g. $/ton x tons/hr = $/hr
    for q, e in cfg["extra_qtys"].items():
        units[q] = e["unit"]
    return units


def write_outputs(root, cfg, t_lo, t_hi, step):
    names = list(cfg["plants"])
    power = [n for n, p in cfg["plants"].items() if p.get("is_power")]
    other_net = [n for n, p in cfg["plants"].items() if "net" in p["eq"] and not p.get("is_power")]
    net_note = ("\n\nPlants whose `Net` output is not electrical power (" + ", ".join(other_net) +
                ") are kept out of the net-power sum and reported on their own.") if other_net else ""
    units, obj, cons = cfg["units"], cfg["objective"], cfg["constraints"]
    common = dict(PLANT_LIST=", ".join(names), POWER=repr(power), T_MIN=repr(float(t_lo)),
                  T_MAX=repr(float(t_hi)), STEP=repr(float(step)), NET_NOTE=net_note,
                  UNITS=repr(units), OBJECTIVE=repr(obj), CONSTRAINTS=repr(cons),
                  OBJ_TEXT=objective_text(obj, units),
                  CONS_TEXT="; ".join(constraint_text(c, units) for c in cons),
                  KNOB_SHORT=repr(KNOB_SHORT), QTY_LABEL=repr(QTY_LABEL), HELPERS=HELPERS,
                  SOLVER=repr(SOLVER_NAME), SOLVER_OPTIONS=repr(SOLVER_OPTIONS),
                  SWEEP_N=SWEEP_POINTS, N_SAMPLES=N_SAMPLES, N_STARTS=N_STARTS)

    cells = [
        ("markdown", fill(NB_INTRO, **common)),
        ("code", NB_IMPORTS),
        ("code", fill(NB_CONFIG, PLANTS=plants_literal(cfg), **common)),
        ("code", NB_EQUATION),
        ("code", NB_LOAD),
        ("code", NB_MODEL),
        ("code", fill(NB_SOLVE, **common)),
        ("code", fill(NB_SWEEP, **common)),
        ("code", NB_EXCEL),
        ("code", NB_PLOT1),
        ("code", NB_PLOT2),
    ]

    # notebook
    import nbformat as nbf
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "markdown" else nbf.v4.new_code_cell(s) for k, s in cells]
    with open(os.path.join(root, "cluster_opt.ipynb"), "w") as f:
        nbf.write(nb, f)

    # the same cells as a plain script (# %% cell markers)
    parts = []
    for kind, src in cells:
        if kind == "markdown":
            parts.append("# %% [markdown]\n" + "\n".join(("# " + l).rstrip() for l in src.split("\n")))
        else:
            parts.append("# %%\n" + src)
    with open(os.path.join(root, "cluster_opt.py"), "w") as f:
        f.write("\n\n".join(parts) + "\n")

    # Streamlit app
    with open(os.path.join(root, "cluster_app.py"), "w") as f:
        f.write(fill(APP, PLANTS=plants_literal(cfg, app=True), **common))


# =====================================================================
# input helpers
# =====================================================================
def yes_no(prompt):
    # explicit answer required: only y or n is accepted
    while True:
        a = ask(prompt + " [y/n]: ").lower()
        if a in ("y", "n"):
            return a == "y"
        print("  type y or n.")


def collect_csvs():
    print("Drag your plant dataset CSVs here (one or several at a time).")
    print("Press Enter on an empty line when you are done.\n")
    paths = []
    while True:
        raw = input(f"  CSV(s) [{len(paths)} added]: ").strip()
        if raw == "":
            if paths:
                break
            print("  add at least one CSV first.")
            continue
        for tok in shlex.split(raw):
            tok = os.path.abspath(os.path.expanduser(tok))
            if not os.path.isfile(tok):
                print(f"  not found: {tok}")
            elif tok in paths:
                print(f"  already added: {os.path.basename(tok)}")
            else:
                paths.append(tok)
                print(f"  added {os.path.basename(tok)}")
    return paths


def ask_columns(prompt, parser, ncols):
    while True:
        try:
            return parser(ask(prompt), ncols)
        except ValueError as e:
            print(f"  ERROR: {e}")


def find_eq(root, plant, base):
    # newest of {base}_poly_eq.json / {base}_linear_eq.json, as a '/' path relative to root
    found = []
    for kind in ("poly", "linear"):
        rel = f"{plant}/{base}_{kind}_eq.json"
        full = os.path.join(root, plant, f"{base}_{kind}_eq.json")
        if os.path.isfile(full):
            found.append((os.path.getmtime(full), rel))
    return max(found)[1] if found else None


def pick_number(prompt, upper, optional=False):
    while True:
        s = ask(prompt)
        if s == "" and optional:
            return None
        if s.isdigit() and 1 <= int(s) <= upper:
            return int(s) - 1
        print(f"  type a number from 1 to {upper}.")


def pick_numbers(prompt, upper, optional=False, allowed=None):
    # one or several numbers, like: 3   or   3,5   (kept in the order typed, no repeats)
    # optional: Enter gives an empty list | allowed: only these 0-based positions can be picked
    ok = set(range(upper)) if allowed is None else set(allowed)
    while True:
        toks = ask(prompt).replace(",", " ").split()
        if not toks and optional:
            return []
        if toks and all(t.isdigit() and int(t) - 1 in ok for t in toks):
            return list(dict.fromkeys(int(t) - 1 for t in toks))
        shown = ", ".join(str(i + 1) for i in sorted(ok))
        print(f"  type number(s) from: {shown}   (like: 3   or   3,5)")


def ask_float_pair(prompt):
    while True:
        s = ask(prompt)
        if s == "":
            return None
        try:
            a, b = [float(x) for x in s.replace(",", " ").split()]
            return a, b
        except ValueError:
            print("  type two numbers, like: 70 99")


def parse_objective(s, nq):
    # 'min 2' or 'max 1' -> ('min' | 'max', 0-based quantity index)
    m = re.match(r"^\s*(min|max)\w*\s+(\d+)\s*$", s.lower())
    if not m:
        return None
    qi = int(m.group(2)) - 1
    return (m.group(1), qi) if 0 <= qi < nq else None


def parse_constraint(s, nq):
    # 'number symbol value', like  1 >= 1000  or  2<=70000  -> (0-based quantity index, '==' | '>=' | '<=', value)
    m = re.match(r"^\s*(\d+)\s*(==|>=|<=|=|>|<)\s*(-?\d[\d,]*\.?\d*(?:[eE][+-]?\d+)?)\s*$", s)
    if not m:
        return None
    qi = int(m.group(1)) - 1
    if not (0 <= qi < nq):
        return None
    op = {"=": "==", ">": ">=", "<": "<="}.get(m.group(2), m.group(2))
    return qi, op, float(m.group(3).replace(",", ""))


def ask_objective_and_constraints(cfg, units, root):
    # net power is only offered if at least one plant's net output is electrical power;
    # every extra target you chose shows up after the built-in quantities
    has_net = any(p.get("is_power") for p in cfg["plants"].values())
    qtys = ["capture", "spend"] + (["net"] if has_net else []) + list(cfg["extra_qtys"])

    # the lowest and highest value the knobs can give for each quantity on its own
    bands = {q: qty_band(root, cfg, q) for q in qtys}

    print("\n=== QUANTITIES (used by the objective and the constraints) ===")
    print("Reachable = the lowest and highest value the knobs can give for that quantity on its own.")
    for i, q in enumerate(qtys, 1):
        lo, hi = bands[q]
        print(f"  {i}: {qty_text(q, units)}   reachable: {fmt_num(lo)} to {fmt_num(hi)}")

    print("\n=== OBJECTIVE ===")
    print(f"Type min or max, then the quantity number, like:  min 2   (minimise {qty_text(qtys[1], units)})")
    while True:
        parsed = parse_objective(ask("Objective: "), len(qtys))
        if parsed:
            break
        print("  type it like:  min 2   or   max 1")
    objective = {"sense": parsed[0], "qty": qtys[parsed[1]]}
    print("  objective: " + objective_text(objective, units))

    print("\n=== CONSTRAINTS ===")
    lo0, hi0 = bands[qtys[0]]
    mid = (lo0 + hi0) / 2
    example = f"{mid:.0f}" if abs(mid) >= 100 else f"{mid:.3g}"
    print("Type each constraint as: number symbol value   (symbol is ==, >= or <=)")
    print(f"  e.g.  1 >= {example}   means   {qty_text(qtys[0], units)} >= {example}")
    print("Keep each value inside its reachable range above. Two constraints together can still conflict.")
    print("The FIRST constraint is the target that gets swept; the others stay fixed.")
    constraints = []
    while True:
        extra = ", Enter to finish" if constraints else ""
        s = ask(f"Constraint {len(constraints) + 1}{extra}: ")
        if s == "":
            if constraints:
                break
            print("  add at least one constraint.")
            continue
        parsed = parse_constraint(s, len(qtys))
        if parsed is None:
            print(f"  type it like:  1 >= {example}")
            continue
        qi, op, val = parsed
        q = qtys[qi]
        lo, hi = bands[q]
        tol = 1e-6 * max(1.0, abs(lo), abs(hi))
        never_met = ((op == "==" and not (lo - tol <= val <= hi + tol)) or
                     (op == ">=" and val > hi + tol) or
                     (op == "<=" and val < lo - tol))
        if never_met:
            print(f"  not reachable: {qty_text(q, units)} only ranges from {fmt_num(lo)} to {fmt_num(hi)} "
                  f"across the knobs, so '{op} {val:,.2f}' can never be met. Try a value inside that range.")
            continue
        constraints.append({"qty": q, "op": op, "value": val})
        print("  added: " + constraint_text(constraints[-1], units))
    return objective, constraints


def eq_eval(eq, vals):
    # numeric version of equation_value, used only for the range calculations here
    total = eq["intercept"]
    if "terms" in eq:
        scaled = eq.get("scaled", False)
        for t in eq["terms"]:
            mono = 1.0
            for f, pw in t["powers"].items():
                mono *= vals[f] ** pw
            if scaled:
                total += t["coef"] * (mono - t["mean"]) / t["scale"]
            else:
                total += t["coef"] * mono
    else:
        for f, c in eq["coefficients"].items():
            total += c * vals[f]
    if eq.get("transform") == "log":
        total = math.exp(total)
    return total


def knob_points(p):
    # knob settings to scan when working out one plant's range
    ks = p["knobs"]
    if len(ks) == 1:                         # one knob: an even grid across its range
        lo, hi = p["bounds"][ks[0]]
        return [{ks[0]: float(e)} for e in np.linspace(lo, hi, GRID_POINTS)]
    # several knobs: random points inside the box of knob ranges
    rng = np.random.default_rng(0)
    return [{k: float(rng.uniform(*p["bounds"][k])) for k in ks} for _ in range(N_SAMPLES)]


def qty_band(root, cfg, q):
    # lowest and highest value the knobs can give for one quantity, summed over the plants that have it
    # (q is 'capture', 'spend', 'net' or an extra quantity key)
    lo = hi = 0.0
    for n, p in cfg["plants"].items():
        if q == "net" and not p.get("is_power"):
            continue
        if q.startswith("x:") and q not in p.get("extras", {}):
            continue
        eqs = {r: json.load(open(os.path.join(root, p["eq"][r]))) for r in ("capture", "cost", "net") if r in p["eq"]}
        eq_x = json.load(open(os.path.join(root, p["extras"][q]))) if q.startswith("x:") else None
        vals = []
        for pt in knob_points(p):
            v = {**p["fixed"], **pt}
            if q == "capture":
                vals.append(eq_eval(eqs["capture"], v))
            elif q == "spend":
                vals.append(eq_eval(eqs["capture"], v) * eq_eval(eqs["cost"], v))
            elif q == "net":
                vals.append(eq_eval(eqs["net"], v))
            else:
                vals.append(eq_eval(eq_x, v))
        lo += min(vals)
        hi += max(vals)
    return lo, hi


# =====================================================================
# main
# =====================================================================
def main():
    global confirm_pick
    print("cluster.py: surrogates + Pyomo optimisation layer (draft 8, one file)\n")
    root = os.getcwd()
    print(f"Everything will be saved in: {root}\n")

    # ---------- Part 1a: collect plants, then inputs/targets plant by plant ----------
    csvs = collect_csvs()
    names = [plant_from_filename(p) for p in csvs]
    if len(set(names)) != len(names):
        sys.exit(f"ERROR: two files give the same plant name {names}. Plant name = text before the first '_' in the file name.")
    frames = {n: pd.read_csv(p).dropna(how="all") for n, p in zip(names, csvs)}

    plant_inputs, plant_targets = {}, {}
    for n in names:
        cols = list(frames[n].columns)
        print(f"\n================ {n} ================")
        for i, c in enumerate(cols, 1):
            print(f"  {i}: {c}")
        while True:
            in_idx = ask_columns(f"\n{n} inputs (e.g. 1,2,3,4,5): ", parse_columns, len(cols))
            tg_idx = ask_columns(f"{n} targets, each wrapped in [] (e.g. [6][7][8]): ", parse_targets, len(cols))
            overlap = set(in_idx) & set(tg_idx)
            if overlap:
                print(f"  ERROR: column(s) {sorted(i + 1 for i in overlap)} are both an input and a target. Try again.")
                continue
            break
        plant_inputs[n] = [cols[i] for i in in_idx]
        plant_targets[n] = [cols[i] for i in tg_idx]

    auto = yes_no("\nAuto-accept the best-model picks for every plant and target?")
    if auto:
        confirm_pick = lambda kind, auto_name, numbered: auto_name

    # ---------- Part 1b: surrogates for every plant ----------
    for n, p in zip(names, csvs):
        folder = os.path.join(root, n)
        os.makedirs(folder, exist_ok=True)
        os.chdir(folder)
        try:
            for t in plant_targets[n]:
                base = f"{n}_{short_target_name(t)}"
                if find_eq(root, n, base):
                    print(f"\n[{n}] {t}: equation already exists, skipping training.")
                    continue
                print(f"\n########## {n}: {t} ##########")
                run_surrogates(p, plant_inputs[n], t)
        finally:
            os.chdir(root)

    # ---------- Part 2: Pyomo layer, plant by plant ----------
    print("\n=== PYOMO OPTIMISATION LAYER ===")
    cfg = {"plants": {}}
    for n, csv_path in zip(names, csvs):
        while True:
            ins, tgs = plant_inputs[n], plant_targets[n]
            print(f"\n---------------- {n} ----------------")
            print("Inputs:")
            for i, c in enumerate(ins, 1):
                print(f"  {i}: {c}")
            knob_idx = pick_numbers("Which inputs are the KNOBS (the ones the optimiser adjusts)? numbers: ", len(ins))
            knobs = [ins[i] for i in knob_idx]

            print("\nTargets:")
            for i, c in enumerate(tgs, 1):
                print(f"  {i}: {c}")
            roles = {"capture": tgs[pick_number("Which target is the CO2 CAPTURE amount? number: ", len(tgs))],
                     "cost": tgs[pick_number("Which target is the COST PER UNIT captured? number: ", len(tgs))]}
            net_i = pick_number("Which target is NET output (reported only)? number, or Enter to skip: ", len(tgs), optional=True)
            is_power = False
            if net_i is not None:
                roles["net"] = tgs[net_i]
                # electrical power if the net column's unit is one of POWER_UNITS (e.g. 'Net Electrical Output (MW)')
                is_power = unit_of(roles["net"]) in POWER_UNITS

            # any other target can be tracked too (water use, ...): it becomes a quantity you can report,
            # minimise, maximise or constrain, matched across plants by name and unit
            others = [i for i, c in enumerate(tgs) if c not in roles.values()]
            extra_idx = []
            if others:
                print("\nOther targets the optimiser can track (reported, and usable as the objective or a constraint):")
                for i in others:
                    print(f"  {i + 1}: {tgs[i]}")
                extra_idx = pick_numbers("Which other targets to track? numbers, or Enter to skip: ",
                                         len(tgs), optional=True, allowed=others)

            eq = {}
            for role, col in roles.items():
                rel = find_eq(root, n, f"{n}_{short_target_name(col)}")
                if rel is None:
                    sys.exit(f"ERROR: no *_eq.json for {n} / {col}.")
                eq[role] = rel

            extras, extra_cols = {}, {}
            for i in extra_idx:
                col = tgs[i]
                q = qty_key(col)
                if q in extras:
                    print(f"  WARNING: '{col}' has the same quantity name as '{extra_cols[q]}', so it was skipped.")
                    continue
                rel = find_eq(root, n, f"{n}_{short_target_name(col)}")
                if rel is None:
                    sys.exit(f"ERROR: no *_eq.json for {n} / {col}.")
                extras[q] = rel
                extra_cols[q] = col

            print("\nEquation files read:")
            for role, rel in eq.items():
                print(f"  {role:8s} {rel}")
            for q, rel in extras.items():
                print(f"  {'extra':8s} {rel}")

            fixed, fixed_override = {}, {}
            print()
            for f in ins:
                if f in knobs:
                    continue
                med = float(frames[n][f].median())
                s = ask(f"Fixed value for '{f}'  [median {med:.4g}]\n  Enter = median, or type a number: ")
                if s:
                    fixed[f] = float(s)
                    fixed_override[f] = float(s)
                else:
                    fixed[f] = med

            bounds, bounds_override = {}, {}
            for k in knobs:
                lo_b, hi_b = float(frames[n][k].min()), float(frames[n][k].max())
                print(f"\nBounds for '{k}' from the {n} dataset: {lo_b:.4g} to {hi_b:.4g}")
                ov = ask_float_pair("  Enter to confirm, or type 'lo hi' to override: ")
                if ov:
                    lo_b, hi_b = ov
                    bounds_override[k] = [lo_b, hi_b]
                bounds[k] = [lo_b, hi_b]

            cfg["plants"][n] = {"knobs": knobs, "inputs": ins, "bounds": bounds,
                                "fixed": fixed, "fixed_override": fixed_override,
                                "bounds_override": bounds_override, "roles": roles, "eq": eq,
                                "extras": extras, "extra_cols": extra_cols,
                                "is_power": is_power,
                                "csv": f"{n}/{os.path.basename(csv_path)}"}

            print(f"\n--- {n} summary ---")
            for k in knobs:
                print(f"  knob:     {k}   ({bounds[k][0]:.4g} to {bounds[k][1]:.4g})")
            print(f"  capture:  {roles['capture']}")
            print(f"  cost:     {roles['cost']}")
            print(f"  net:      {roles.get('net', '(none)')}" + (f"  (electrical power, {unit_of(roles['net'])})" if is_power else ""))
            for q, col in extra_cols.items():
                print(f"  tracked:  {col}")
            print(f"  fixed:    {fixed}")
            if yes_no(f"Is {n} correct?"):
                break
            print(f"  redoing {n} ...")

    # ---------- quantities, objective and constraints ----------
    cfg["extra_qtys"] = extra_quantities(cfg)
    QTY_LABEL.update({q: e["label"] for q, e in cfg["extra_qtys"].items()})
    cfg["units"] = cluster_units(cfg)
    units = cfg["units"]
    if cfg["extra_qtys"]:
        print("\nExtra quantities the optimiser can track (matched across plants by name and unit):")
        for q, e in cfg["extra_qtys"].items():
            print(f"  {with_unit(e['label'], e['unit'])}   (plants: {', '.join(e['plants'])})")
        print("  Totals add each quantity across the plants listed, so it should be an amount (like tons/hr), not a rate (like gal/MWh).")
    cfg["objective"], cfg["constraints"] = ask_objective_and_constraints(cfg, units, root)
    c0 = cfg["constraints"][0]

    # sweep range for the first constraint's quantity, from what the knobs can reach
    lo, hi = qty_band(root, cfg, c0["qty"])
    margin = MARGIN * (hi - lo)
    nd = 0 if (hi - lo) >= 100 else 3                 # decimals for rounding the range
    t_lo, t_hi = float(round(lo + margin, nd)), float(round(hi - margin, nd))
    print(f"\nThe knobs can give {qty_text(c0['qty'], units)} from {fmt_num(lo)} to {fmt_num(hi)}.")
    if hi - lo < 1e-9:
        print("  WARNING: that quantity does not change with the knobs, so the sweep has nothing to vary.")
    print(f"Sweep range for the first constraint set to {fmt_num(t_lo)} to {fmt_num(t_hi)} ({MARGIN:.0%} margin at each end).")
    ov = ask_float_pair("Enter to confirm, or type 'lo hi' to override: ")
    if ov:
        t_lo, t_hi = ov
    step = (t_hi - t_lo) / SWEEP_STEP_COUNT
    step = float(round(step)) if step >= 1 else (step or 1.0)

    # ---------- write outputs ----------
    write_outputs(root, cfg, t_lo, t_hi, step)

    # ---------- smoke test: run the generated script end to end, without opening plot windows ----------
    print("\nSmoke test: running cluster_opt.py once (no plot windows) ...")
    env = dict(os.environ, MPLBACKEND="Agg")
    try:
        r = subprocess.run([sys.executable, "cluster_opt.py"], cwd=root, env=env,
                           capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            for line in r.stdout.split("\n"):
                if line.startswith("TABLE A"):
                    break
                print("  " + line)
            print("  OK: the sweep ran and cluster_sweep.xlsx was saved.")
        else:
            print("  smoke test FAILED. Last lines of the error:")
            print("\n".join("  " + l for l in r.stderr.strip().split("\n")[-12:]))
    except Exception as e:
        print(f"  smoke test could not run: {e}")

    print(f"\nDone. Saved in {root}:")
    print("  plant folders, cluster_opt.ipynb, cluster_opt.py, cluster_app.py")
    print("Run:")
    print("  python3 cluster_opt.py                       (same cells as the notebook)")
    print("  python3 -m streamlit run cluster_app.py      (app)")


if __name__ == "__main__":
    main()
