#!/usr/bin/env python3
"""
cluster.py: ONE-FILE pipeline, surrogate models + Pyomo optimisation layer for a cluster (DRAFT 4).

Run it from the folder where you want everything saved:
    mkdir MyCluster && cd MyCluster
    python3 ~/cluster.py

Part 1 (surrogates): drag in every plant CSV. Each plant is shown one by one and you type ITS
  inputs and targets. The surrogate pipeline then runs for every plant and target, and each
  plant gets its own folder (CSV, xlsx, ipynb, SHAP PNGs, *_eq.json, *.pkl).
Part 2 (Pyomo): plant by plant you pick the knob(s), which target is capture / cost / net, and
  the fixed values. Knob bounds come from each dataset, the target range comes from the knob
  ranges, and the equations are read from the *_eq.json files. It writes:
    cluster_opt.ipynb   cluster_opt.py (same cells as a script)   cluster_app.py (Streamlit)

KNOBS: knobs are a list per plant, so one or several work the same way. Type e.g. 3 or 3,5 at the prompt.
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
# =====================================================================
NB_INTRO = r'''# Cluster optimization layer

Loads the **real surrogate equations** (the saved `*_eq.json` files) for @@PLANT_LIST@@, builds a
Pyomo model where each plant's **knobs** (the inputs chosen in cluster.py) are the decision variables,
and finds the cheapest way to capture a required amount of CO2 across the cluster. It then sweeps
the capture target and plots the cost curve.

Objective = total hourly spend = sum( cost $/ton x capture tons/hr ).@@NET_NOTE@@'''

NB_IMPORTS = r'''import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyomo.environ import (ConcreteModel, Var, Objective, Constraint,
                           NonNegativeReals, minimize, value, exp)
from pyomo.opt import SolverFactory'''

NB_CONFIG = r'''# Each plant: its dataset, its inputs, which inputs are the knobs, and its equation files.
# Paths are relative to this notebook (which lives in the same folder as the plant folders).

## The knobs are the only inputs the optimiser changes to meet a CO2 target.
## Every other input is held fixed: the dataset median, unless you typed a value in cluster.py.

PLANTS = {
@@PLANTS@@
}

# Plants whose 'Net' output is electrical power (MW). Any other plant's 'Net' is a different
# quantity, so it is reported separately and kept out of the MW sum.
POWER_PLANTS = @@POWER@@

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

    # short labels: Eff for the first knob, then Knob 2, Knob 3, ... (the full names print in 'Knob values' below)
    labels = ['Eff'] + [f'Knob {i}' for i in range(2, len(p['knobs']) + 1)]
    knob_txt = ', '.join(f"{lab} {lo:.1f}-{hi:.1f}%" for lab, (lo, hi) in zip(labels, p['bounds'].values()))
    print(f"{name:9}  nulls={nulls}  duplicates={dups}  {knob_txt}  ({len(df)} rows)")'''

NB_MODEL = r'''## PLANTS.keys() gives the plant names
## m.E[name, knob] is the variable for that plant's knob

def inputs_at(p, side):
    # the plant's inputs with every knob at its lowest (side=0) or highest (side=1) bound
    return {**p['fixed'], **{k: p['bounds'][k][side] for k in p['knobs']}}

def knob_cell(p, side):
    # one knob -> the number; several knobs -> 'a / b / c'
    v = [p['bounds'][k][side] for k in p['knobs']]
    return v[0] if len(v) == 1 else ' / '.join(f'{x:.1f}' for x in v)

def cell_txt(c):
    return f"{c:.1f}" if isinstance(c, float) else str(c)


def build_model(target):
    """Cheapest way to capture exactly `target` tons/hr across the cluster.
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
    # store the formulas in a dict on the model (m.CO2, m.Net, m.Cost)
    # 'm.'  means it's stored on the model object m

    m.CO2   = {n: equation_value(p['eqCO2'],   vmap(n)) for n, p in PLANTS.items()}                  # tons/hr
    m.Net   = {n: equation_value(p['eqNet'],   vmap(n)) for n, p in PLANTS.items() if p['eqNet']}    # net output (only plants that have one)
    m.Cost  = {n: equation_value(p['eqCost'],  vmap(n)) for n, p in PLANTS.items()}                  # $/ton

    # objective: minimise total hourly spend = sum( cost $/ton * tons/hr )
    m.obj = Objective(expr=sum(m.Cost[n] * m.CO2[n] for n in PLANTS), sense=minimize)

    # constraint: capture exactly the target across the cluster
    m.capture = Constraint(expr=sum(m.CO2[n] for n in PLANTS) == target)
    return m'''

NB_SOLVE = r'''# single solve, to test one target
solver = SolverFactory('ipopt')
solver.options['bound_relax_factor'] = 0
m = build_model(target=@@TARGET0@@)       # tons/hr of CO2 across the cluster, change where necessary
solver.solve(m)

# trying to find the cheapest combo that yields the target across the cluster
# The knobs (m.E) are the only free variables. The solver tries values for them.
# The rest are calculated from the knobs, using the equations. They aren't searched for.

print('Knob values :')
for n, p in PLANTS.items():
    print(f"  {n}: " + ', '.join(f"{k} = {value(m.E[n, k]):.1f}" for k in p['knobs']))
print()
print('CO2 product per plant (tons/hr) :', {n: round(value(m.CO2[n]), 1) for n in PLANTS})
print('Total CO2 product :', round(sum(value(m.CO2[n]) for n in PLANTS), 1), 'tons/hr')

# net power sums the power plants only. any other plant's 'Net' is reported on its own line
if POWER_PLANTS:
    print('Total net :', round(sum(value(m.Net[n]) for n in POWER_PLANTS), 1), 'MW')
for n, p in PLANTS.items():
    if p['eqNet'] and n not in POWER_PLANTS:
        print(f"{n} net output ({p['net_label']}):", round(value(m.Net[n]), 4))
print('Cost of CO2 captured :', round(value(m.obj), 0), '$/hr  (vs reference, can be negative)')

# per-plant check table: Cost ($/hr) = Cost ($/ton) x Capture (t/hr). The TOTAL row is the objective.
# 'Eff' is the plant's first knob; a plant with more knobs gets extra columns 'Knob 2', 'Knob 3', ...
# (the full knob names are in the 'Knob values' lines above, in the same order)
max_k = max(len(p['knobs']) for p in PLANTS.values())
knob_heads = ['Eff'] + [f'Knob {i}' for i in range(2, max_k + 1)]
print()
print(f"{'Plant':<10}" + ''.join(f"{h:>10}" for h in knob_heads) +
      f"{'Capture (t/hr)':>17}{'Cost ($/ton)':>15}{'Cost ($/hr)':>14}")
print('-' * (10 + 10 * max_k + 46))
tot_cap, tot_hr = 0, 0
for n, p in PLANTS.items():
    cap = value(m.CO2[n]); per_ton = value(m.Cost[n]); per_hr = per_ton * cap
    tot_cap += cap; tot_hr += per_hr
    kv = ''.join(f"{value(m.E[n, k]):>10.2f}" for k in p['knobs']) + ' ' * (10 * (max_k - len(p['knobs'])))
    print(f"{n:<10}{kv}{cap:>17.2f}{per_ton:>15.2f}{per_hr:>14.2f}")
print('-' * (10 + 10 * max_k + 46))
print(f"{'TOTAL':<10}{'':<{10 * max_k}}{tot_cap:>17.2f}{'':>15}{tot_hr:>14.2f}")
print(f"Check: sum of the plants' Cost ($/hr) = {tot_hr:,.2f}  vs  objective = {value(m.obj):,.2f} $/hr")'''

NB_SWEEP = r'''# sweep the capture target (loop over one target)
# feasible band: the lowest and highest total CO2 capture the cluster can reach
# '**' in front of a dict means "unpack this dict's key-value pairs into the new dict here."
# picks a target, and the solver chooses the knob values (within those bounds) that hit it at the lowest cost.

# one knob: the two ends of its range are enough (more knob -> more capture)
# several knobs: "all lowest" / "all highest" may not give the true min / max capture,
# so we sample random points inside the knob ranges instead
rng = np.random.default_rng(0)

def capture_range(p, n=2000):
    ks = p['knobs']
    if len(ks) == 1:
        vals = [equation_value(p['eqCO2'], inputs_at(p, s)) for s in (0, 1)]
    else:
        pts = [{k: rng.uniform(*p['bounds'][k]) for k in ks} for _ in range(n)]
        vals = [equation_value(p['eqCO2'], {**p['fixed'], **pt}) for pt in pts]
    return min(vals), max(vals)

lo = sum(capture_range(p)[0] for p in PLANTS.values())
hi = sum(capture_range(p)[1] for p in PLANTS.values())

targets = np.linspace(@@T_MIN@@, @@T_MAX@@, 15)       # range confirmed in cluster.py (inside lo..hi)

# Sweep the targets, warm-starting from the previous solution to make the sweep smoother
# A warm start in mathematical optimization means giving the solver a good initial guess for the decision variables
# before it starts searching, rather than starting from scratch (a "cold start" using zeros or default bounds).

costs, effs = [], []
prev = None                 # Initializes prev as None so the first target in the loop runs without a warm start
for t in targets:
    m = build_model(t)    # builds a fresh optimization model instance m parameterized for the current target t
    if prev:                                   # warm-start from the previous solution (smoother sweep)
        for key in KEYS: m.E[key].set_value(prev[key])  # Sets the initial guess for each (plant, knob) to its optimal value from the previous step.
    solver.solve(m)
    costs.append(value(m.obj))
    effs.append({key: value(m.E[key]) for key in KEYS})
    prev = effs[-1]

# TABLE A: knob limits, the CO2 product at each, its cost, and the extra from lowest to highest
print("TABLE A: knob limits, the CO2 product and cost at each, and the extra from lowest to highest")
print(f"{'Plant':<10}{'Lowest knob':>16}{'Lowest (tons/hr)':>20}{'Lowest Cost ($/hr)':>21}"
      f"{'Highest knob':>17}{'Highest (tons/hr)':>21}{'Highest Cost ($/hr)':>22}"
      f"{'Extra t/hr':>13}{'Extra $/hr':>13}{'Extra $/ton':>13}")
print('-' * 166)
total_cost_lo, total_cost_hi = 0, 0
for n, p in PLANTS.items():
    inputs_lo = inputs_at(p, 0)                             # inputs with every knob at its lowest
    inputs_hi = inputs_at(p, 1)                             # inputs with every knob at its highest
    co2_lo = equation_value(p['eqCO2'], inputs_lo)          # t/hr
    co2_hi = equation_value(p['eqCO2'], inputs_hi)
    cost_lo = equation_value(p['eqCost'], inputs_lo) * co2_lo   # $/ton x t/hr = $/hr
    cost_hi = equation_value(p['eqCost'], inputs_hi) * co2_hi
    total_cost_lo += cost_lo
    total_cost_hi += cost_hi
    extra_tons = co2_hi - co2_lo                            # extra t/hr from lowest to highest knob values
    extra_cost = cost_hi - cost_lo                          # extra $/hr from lowest to highest knob values
    print(f"{n:<10}{cell_txt(knob_cell(p, 0)):>16}{co2_lo:>20.1f}{cost_lo:>21.0f}"
          f"{cell_txt(knob_cell(p, 1)):>17}{co2_hi:>21.1f}{cost_hi:>22.0f}"
          f"{extra_tons:>13.1f}{extra_cost:>13.0f}{extra_cost / extra_tons:>13.1f}")
print('-' * 166)
print(f"{'TOTAL':<10}{'':>16}{lo:>20.1f}{total_cost_lo:>21.0f}{'':>17}{hi:>21.1f}{total_cost_hi:>22.0f}"
      f"{hi - lo:>13.1f}{total_cost_hi - total_cost_lo:>13.0f}"
      f"{(total_cost_hi - total_cost_lo) / (hi - lo):>13.1f}")

names = list(PLANTS)

# SWEEP TABLE: one row per target, everything side by side
print("\nSWEEP TABLE: Total (t/hr) = the target (t/hr), the CO2 product across the cluster.")
print("Knob values (eff) are chosen automatically by the solver (best combo = lowest total cost).")
print("Each plant's values are then used to calculate its CO2 product (t/hr) and its cost ($/hr = $/ton x t/hr).")
print("Total Cost ($/hr) = sum of the plants' costs.\n")

# one 'eff' column per plant (its first knob), plus 'knob 2', 'knob 3', ... for any extra knobs
cols = ['Target (t/hr)']
for n in names:
    cols += [f'{n} eff'] + [f'{n} knob {i}' for i in range(2, len(PLANTS[n]['knobs']) + 1)]
    cols += [f'{n} (t/hr)', f'{n} Cost ($/hr)']
cols += ['Total (t/hr)', 'Total Cost ($/hr)']

# cols is the list of header names
# len(c) is how many characters one header has
# + 2 adds 2 spaces, so neighbouring columns don't touch

w = [len(c) + 2 for c in cols]

print(''.join(f"{c:>{wi}}" for c, wi in zip(cols, w)))     # right-align each column name within its assigned width
print('-' * sum(w))

for t, e in zip(targets, effs):        # loop over each target and the knob values that hit it at lowest cost
    vals = [t]                         # start the row with the target (t/hr)
    tot_co2, tot_cost = 0, 0           # running totals for the cluster-wide co2 product and cost
    for n in names:                    # loop over each plant
        p = PLANTS[n]                              # get the plant data
        kv = {k: e[n, k] for k in p['knobs']}      # this plant's knob values
        v = {**p['fixed'], **kv}                   # build the input dict for this plant: fixed inputs + the knob values
        co2  = equation_value(p['eqCO2'],  v)      # t/hr
        cost = equation_value(p['eqCost'], v) * co2  # $/ton x t/hr = $/hr
        vals += list(kv.values()) + [co2, cost]     # add the plant's knob values, CO2 product, and cost to the row
        tot_co2  += co2                              # running total of co2 product across the cluster
        tot_cost += cost                             # running total of cost across the cluster
    vals += [tot_co2, tot_cost]                      # add the cluster-wide totals to the row

    # cost columns (and Total Cost) print with 0 decimals, everything else with 1
    out = []
    for i, (val, wi) in enumerate(zip(vals, w)):            # loop over each value in the row and its column width
        is_cost = cols[i].endswith('Cost ($/hr)')           # check whether this column is a cost column
        out.append(f"{val:>{wi}.0f}" if is_cost else f"{val:>{wi}.1f}")     # 0 decimals if it's a cost column, otherwise 1 decimal
    print(''.join(out))              # print the row, right-aligned within its assigned width'''

NB_EXCEL = r'''# pip install openpyxl   (run once in a terminal if you get an ImportError)

# Table A as a dataframe (same columns and order as the printed table)
rowsA = []
total_cost_lo, total_cost_hi = 0, 0
for n, p in PLANTS.items():
    inputs_lo = inputs_at(p, 0)                             # inputs with every knob at its lowest
    inputs_hi = inputs_at(p, 1)                             # inputs with every knob at its highest
    co2_lo = equation_value(p['eqCO2'], inputs_lo)          # t/hr
    co2_hi = equation_value(p['eqCO2'], inputs_hi)
    cost_lo = equation_value(p['eqCost'], inputs_lo) * co2_lo   # $/ton x t/hr = $/hr
    cost_hi = equation_value(p['eqCost'], inputs_hi) * co2_hi
    total_cost_lo += cost_lo
    total_cost_hi += cost_hi
    extra_tons = co2_hi - co2_lo                            # extra t/hr from lowest to highest knob values
    extra_cost = cost_hi - cost_lo                          # extra $/hr from lowest to highest knob values
    rowsA.append([n, knob_cell(p, 0), co2_lo, cost_lo, knob_cell(p, 1), co2_hi, cost_hi,
                  extra_tons, extra_cost, extra_cost / extra_tons])
rowsA.append(['TOTAL', None, lo, total_cost_lo, None, hi, total_cost_hi,
              hi - lo, total_cost_hi - total_cost_lo, (total_cost_hi - total_cost_lo) / (hi - lo)])
colsA = ['Plant', 'Lowest knob', 'Lowest (tons/hr)', 'Lowest Cost ($/hr)',
         'Highest knob', 'Highest (tons/hr)', 'Highest Cost ($/hr)',
         'Extra t/hr', 'Extra $/hr', 'Extra $/ton']
dfA = pd.DataFrame(rowsA, columns=colsA).round(1)        # everything 1 decimal...
costA = [c for c in colsA if 'Cost ($/hr)' in c or c == 'Extra $/hr']
dfA[costA] = dfA[costA].round(0)                         # ...except the $/hr columns: 0 decimals

# Sweep table as a dataframe (same math as the print loop)
rowsS = []
for t, e in zip(targets, effs):
    vals, tot_co2, tot_cost = [t], 0, 0
    for n in names:
        p = PLANTS[n]
        kv = {k: e[n, k] for k in p['knobs']}
        v = {**p['fixed'], **kv}
        co2  = equation_value(p['eqCO2'], v)
        cost = equation_value(p['eqCost'], v) * co2
        vals += list(kv.values()) + [co2, cost]
        tot_co2 += co2; tot_cost += cost
    rowsS.append(vals + [tot_co2, tot_cost])
dfS = pd.DataFrame(rowsS, columns=cols)
cost_cols = [c for c in cols if c.endswith('Cost ($/hr)')]
dfS = dfS.round(1)
dfS[cost_cols] = dfS[cost_cols].round(0)

# write both to one Excel file, one sheet each
notes = ["SWEEP TABLE: Total (t/hr) = the target (t/hr), the CO2 product across the cluster.",
         "Knob values (eff) are chosen automatically by the solver (best combo = lowest total cost).",
         "Each plant's values are then used to calculate its CO2 product (t/hr) and its cost ($/hr = $/ton x t/hr).",
         "Total Cost ($/hr) = sum of the plants' costs."]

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
plt.xlabel('CO2 capture target (tons/hr)')
plt.ylabel('Chosen knob value')
plt.title('How each plant is dialled as the target rises')
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.show()'''


APP = r'''## Run it from this folder (needs streamlit + pyomo + ipopt installed):
##     python3 -m streamlit run cluster_app.py

"""
cluster_app.py  -  Streamlit app for the cluster optimizer (generated by cluster.py).

Reuses the same surrogate equations and Pyomo model as cluster_opt.ipynb.
Decision variables = each plant's knobs (the inputs chosen in cluster.py).
Objective = minimise total capture cost ($/hr).  Constraint = capture AT LEAST the target.
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pyomo.environ import (ConcreteModel, Var, Objective, Constraint,
                           NonNegativeReals, minimize, value, exp)
from pyomo.opt import SolverFactory, TerminationCondition

# ---------------------------------------------------------------- paths
BASE = os.path.dirname(os.path.abspath(__file__))          # the folder this file lives in
def rel(*parts): return os.path.join(BASE, *parts)         # path relative to this file

PLANTS_CFG = {
@@PLANTS@@
}

# Plants whose 'Net' output is electrical power (MW). Any other plant's 'Net' is a different
# quantity, so it is reported separately and kept out of the MW sum.
POWER_PLANTS = @@POWER@@

# target range confirmed in cluster.py
T_MIN, T_MAX, T_STEP = @@T_MIN@@, @@T_MAX@@, @@STEP@@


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
            'net_label': cfg.get('net_label', ''),
        }
    return P

@st.cache_resource(show_spinner=False)
def get_solver():
    return SolverFactory('ipopt')


# ---------------------------------------------------------------- Pyomo model (same as notebook)
def build_model(P, target):
    """Cheapest way to capture AT LEAST `target` tons/hr across the cluster."""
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

    m.obj = Objective(expr=sum(m.Cost[n] * m.CO2[n] for n in P), sense=minimize)
    m.capture = Constraint(expr=sum(m.CO2[n] for n in P) >= target)
    return m


def solve_once(P, solver, target, n_starts=10, seed=0, prev=None):
    """Solve one target with warm-start (prev) + random multi-start; return the cheapest."""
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
        s = SolverFactory('ipopt')      # new solver for every solve
        res = s.solve(m)
        if res.solver.termination_condition not in (TerminationCondition.optimal,
                                                    TerminationCondition.locallyOptimal):
            continue
        c = value(m.obj)
        if best is None or c < best['cost']:
            best = {'cost': c,
                    'E':   {key: value(m.E[key]) for key in keys},
                    'CO2': {n: value(m.CO2[n]) for n in P},
                    'Net': {n: value(m.Net[n]) for n in m.Net},
                    'Cost':{n: value(m.Cost[n]) for n in P}}
    if best is None:
        raise RuntimeError(f"No solution found for target {target:,.1f}")
    return best


@st.cache_data(show_spinner="Solving the cost curve...")
def run_sweep(_P, _solver, lo, hi, n_points=15, n_starts=10):
    """Full cost-vs-target sweep (cached). Underscores skip hashing the unhashable args."""
    targets = np.linspace(lo, hi, n_points)
    costs, effs = [], []
    prev = None
    for t in targets:
        best = solve_once(_P, _solver, t, n_starts=n_starts, prev=prev)
        costs.append(best['cost']); effs.append(best['E']); prev = best['E']
    return targets, costs, effs


# ================================================================ UI
st.set_page_config(page_title="Cluster Optimizer", layout="wide")
st.title("Cluster Optimizer")
st.caption("Cheapest way to capture a target amount of CO2 across the cluster (@@PLANT_LIST@@), "
           "using the real surrogate equations.")

P = load_plants()
solver = get_solver()
OTHER_NET = [n for n, p in P.items() if p['eqNet'] and n not in POWER_PLANTS]

# --- sidebar controls ---
st.sidebar.header("Controls")

target = st.sidebar.number_input(
    f"CO2 capture target (tons/hr), allowed {T_MIN:,.0f} to {T_MAX:,.0f}",
    value=float(round((T_MIN + T_MAX) / 2)), step=float(T_STEP))

n_starts = st.sidebar.number_input(
    "Random starts per solve (1 to 50)",
    value=10, step=1, format="%d",
    help="More starts = more robust against local optima, a bit slower.")

if not (T_MIN <= target <= T_MAX):
    st.error(f"Target {target:,.0f} t/hr is outside the allowed range "
             f"({T_MIN:,.0f} to {T_MAX:,.0f}). Enter a value inside that range.")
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

st.subheader(f"Cheapest dispatch to capture at least {target:,.0f} tons/hr")
metrics = [("Capture cost ($/hr)", f"${best['cost']:,.0f}/hr"),
           ("Total CO2 captured", f"{sum(best['CO2'].values()):,.0f} t/hr")]
# net power sums the power plants only
if POWER_PLANTS:
    metrics.append(("Total net power", f"{sum(best['Net'][n] for n in POWER_PLANTS):,.0f} MW"))
for n in OTHER_NET:
    metrics.append((f"{n}: {P[n]['net_label']}", f"{best['Net'][n]:,.4f}"))
for col, (label, val) in zip(st.columns(len(metrics)), metrics):
    col.metric(label, val)

st.caption("Capture cost is measured vs each reference plant (no capture), so it can be negative.")

# 'Eff' lists the plant's knob values in order (one number per knob, the same order as the knobs in cluster.py)
table = pd.DataFrame({
    'Eff':             {n: ', '.join(f"{best['E'][n, k]:.1f}" for k in P[n]['knobs']) for n in P},
    'CO2 (t/hr)':      {n: round(best['CO2'][n], 1)  for n in P},
    'Net (MW)': {n: (f"{best['Net'][n]:.1f}" if n in POWER_PLANTS else '—') for n in P},
    'Capture cost ($/ton)':    {n: round(best['Cost'][n], 1) for n in P},
})
st.dataframe(table, width='stretch')

# --- the sweep curves (cached) with the current target marked ---
targets, costs, effs = run_sweep(P, solver, T_MIN, T_MAX, n_starts=n_starts)

left, right = st.columns(2)
with left:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(targets, costs, 'o-')
    ax1.axvline(target, color='red', ls='--', lw=1, label='current target')
    ax1.set_xlabel('CO2 capture target (tons/hr)')
    ax1.set_ylabel('Minimum capture cost ($/hr)')
    ax1.set_title('Cheapest cost vs capture target')
    ax1.grid(alpha=.3); ax1.legend()
    st.pyplot(fig1)

with right:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    for (n, k) in knob_keys(P):
        label = n if len(P[n]['knobs']) == 1 else f"{n}: {k}"
        ax2.plot(targets, [e[n, k] for e in effs], 'o-', label=label)
    ax2.axvline(target, color='red', ls='--', lw=1)
    ax2.set_xlabel('CO2 capture target (tons/hr)')
    ax2.set_ylabel('Chosen knob value')
    ax2.set_title('How each plant is dialled')
    ax2.grid(alpha=.3); ax2.legend()
    st.pyplot(fig2)

st.caption("Objective is fixed (minimise capture cost). Change the target to re-solve instantly.")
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

NB_PLOT1 = r'''# plot 1: cost curve
plt.figure(figsize=(7, 4))
plt.plot(targets, costs, 'o-')
plt.xlabel('CO2 capture target (tons/hr)')     # CO2 Captured also being referred to as CO2 Product in this code
plt.ylabel('Minimum capture cost ($/hr)')
plt.title('Cheapest cost to hit each cluster capture target')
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
        if p["fixed_override"]:
            lines.append(f"        'fixed_override': {p['fixed_override']!r},")
        if p["bounds_override"]:
            lines.append(f"        'bounds_override': {({k: tuple(v) for k, v in p['bounds_override'].items()})!r},")
        lines.append("    },")
    return "\n".join(lines)


def write_outputs(root, cfg, t_lo, t_hi, step):
    names = list(cfg["plants"])
    power = [n for n, p in cfg["plants"].items() if p.get("is_power")]
    other_net = [n for n, p in cfg["plants"].items() if "net" in p["eq"] and not p.get("is_power")]
    net_note = ("\nPlants whose `Net` output is not electrical power (" + ", ".join(other_net) +
                ") are kept out of the net-power sum and reported on their own.") if other_net else ""
    common = dict(PLANT_LIST=", ".join(names), POWER=repr(power), T_MIN=repr(float(t_lo)),
                  T_MAX=repr(float(t_hi)), STEP=repr(float(step)),
                  TARGET0=repr(float(round((t_lo + t_hi) / 2))), NET_NOTE=net_note)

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


def pick_numbers(prompt, upper):
    # one or several numbers, like: 3   or   3,5   (kept in the order typed, no repeats)
    while True:
        toks = ask(prompt).replace(",", " ").split()
        if toks and all(t.isdigit() and 1 <= int(t) <= upper for t in toks):
            return list(dict.fromkeys(int(t) - 1 for t in toks))
        print(f"  type number(s) from 1 to {upper}, like: 3   or   3,5")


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


def eq_eval(eq, vals):
    # numeric version of equation_value, used only for the target-range calculation here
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
    # knob settings to scan when working out one plant's capture range
    ks = p["knobs"]
    if len(ks) == 1:                         # one knob: an even grid across its range
        lo, hi = p["bounds"][ks[0]]
        return [{ks[0]: float(e)} for e in np.linspace(lo, hi, 50)]
    # several knobs: random points inside the box of knob ranges
    rng = np.random.default_rng(0)
    return [{k: float(rng.uniform(*p["bounds"][k])) for k in ks} for _ in range(2000)]


def feasible_band(root, cfg):
    lo = hi = 0.0
    for n, p in cfg["plants"].items():
        eq = json.load(open(os.path.join(root, p["eq"]["capture"])))
        v = [eq_eval(eq, {**p["fixed"], **pt}) for pt in knob_points(p)]
        lo += min(v)
        hi += max(v)
    return lo, hi


# =====================================================================
# main
# =====================================================================
def main():
    global confirm_pick
    print("cluster.py: surrogates + Pyomo optimisation layer (draft 4, one file)\n")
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
    print("Objective = cost ($/ton) x capture (tons/hr), summed over plants and minimised.")
    print("Constraint = total capture across the cluster meets the target.")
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
            roles = {"capture": tgs[pick_number("Which target is the CO2 CAPTURE amount (tons/hr)? number: ", len(tgs))],
                     "cost": tgs[pick_number("Which target is the COST PER TON captured ($/ton)? number: ", len(tgs))]}
            net_i = pick_number("Which target is NET output (reported only)? number, or Enter to skip: ", len(tgs), optional=True)
            is_power = False
            if net_i is not None:
                roles["net"] = tgs[net_i]
                # electrical power if the column's unit is MW, e.g. 'Net Electrical Output (MW)'
                is_power = bool(re.search(r"\bMW\b", roles["net"]))

            eq = {}
            for role, col in roles.items():
                rel = find_eq(root, n, f"{n}_{short_target_name(col)}")
                if rel is None:
                    sys.exit(f"ERROR: no *_eq.json for {n} / {col}.")
                eq[role] = rel
            print("\nEquation files read:")
            for role, rel in eq.items():
                print(f"  {role:8s} {rel}")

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
                                "is_power": is_power,
                                "csv": f"{n}/{os.path.basename(csv_path)}"}

            print(f"\n--- {n} summary ---")
            for k in knobs:
                print(f"  knob:     {k}   ({bounds[k][0]:.4g} to {bounds[k][1]:.4g})")
            print(f"  capture:  {roles['capture']}")
            print(f"  cost:     {roles['cost']}")
            print(f"  net:      {roles.get('net', '(none)')}" + ("  (electrical MW)" if is_power else ""))
            print(f"  fixed:    {fixed}")
            if yes_no(f"Is {n} correct?"):
                break
            print(f"  redoing {n} ...")

    # target range from the knob ranges
    lo, hi = feasible_band(root, cfg)
    margin = 0.02 * (hi - lo)
    t_lo, t_hi = float(round(lo + margin)), float(round(hi - margin))
    print(f"\nThe cluster can capture {lo:,.1f} to {hi:,.1f} across the knob ranges.")
    print(f"Target range set to {t_lo:,.0f} to {t_hi:,.0f} (2% margin at each end).")
    ov = ask_float_pair("Enter to confirm, or type 'lo hi' to override: ")
    if ov:
        t_lo, t_hi = ov
    step = max(1.0, float(round((t_hi - t_lo) / 50)))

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
