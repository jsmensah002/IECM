#!/usr/bin/env python3
"""
cluster.py: ONE-FILE pipeline, surrogate models + Pyomo optimisation layer for a cluster (DRAFT 24).

Run it from the folder where you want everything saved:
    mkdir MyCluster && cd MyCluster
    python3 ~/cluster.py

Part 1 (surrogates): drag in every plant CSV. Each plant is shown one by one:
  1. You can ADD CALCULATED COLUMNS (columns listed with letters A, B, C ...). You type a formula such as O*F,
     the script works out the unit (so units cancel the way they should), you confirm it, then name the column.
     Numbers can carry units (multipliers), e.g.  1 MWh / 1000 kWh   2000 lb / 1 ton   77.01 $/MWh
     Calculations typed for other plants can be repeated here by picking their numbers from one list:  1,3   or   all
     (the same calculation in several plants is listed once, with the plants that have it; columns are matched by their name after the ':' , so
     'Cost of CO2 Captured ($/ton)' matches 'Costs of CO2 Avoided & Captured: Cost of CO2 Captured ($/ton)').
     The new columns are saved into each plant's CSV (in the plant's folder; your original file is untouched).
  2. You type ITS inputs and targets (numbers), and the new columns can be used as either.
  The surrogate pipeline then runs for every plant and target, and each plant gets its own folder
  (CSV, xlsx, ipynb, SHAP PNGs, *_eq.json, *_sig.json, *.pkl).
Part 2 (Pyomo): plant by plant you pick the knob(s) and which targets to track (e.g. 1,2,3 or all),
  then the fixed value of every other input (Enter = dataset median) and the knob bounds.
  Every tracked target becomes a quantity (matched across plants by name and unit). Then you pick the
  OBJECTIVE (min or max of any quantity) and type CONSTRAINTS like  1 >= 1000  (quantity number, symbol,
  value). Each quantity is listed with the range the knobs can reach, and a constraint outside that
  range is refused. The first constraint is the target that gets swept. It writes:
    cluster_opt.ipynb   cluster_opt.py (same cells as a script)   cluster_app.py (Streamlit)   cluster_sweep.xlsx
  After each run a menu asks what next:
    1 = rerun the whole Pyomo layer (knobs, tracked targets, fixed values, bounds, then objective and constraints)
    2 = a new objective and constraints only
    3 = save and end
  For 1 and 2 you first choose: s = save this run (the next run goes in a new folder inside the current one,
  named <folder>_2, <folder>_3 ...) or o = overwrite this run with the next one.

GOING BACK (the MENU): at the knob stage prompts and at every prompt of the Pyomo section you can type  menu.
  The menu lists every plant with its stages. Type  <plant> <stage>  (stages: columns, inputs, knobs), for example
  PC inputs.  columns -> then inputs/targets -> training -> knobs  follow each other. When the inputs or targets of
  a plant change, only the affected targets are retrained (each equation file has a *_sig.json that records the
  inputs, the target and the data it was trained on), and that plant's knobs/fixed/bounds are cleared.
  Pressing Enter at the menu goes on (to the first unfinished plant stage, or to the Pyomo section).
  Typing menu inside the Pyomo section (objective, constraints, sweep range) CLEARS that section: you retype it.

FIXED INPUTS: every input that is not a knob is held at a fixed value per plant. cluster.py writes these values
  into the FIXED block of cluster_opt.ipynb, cluster_opt.py and cluster_app.py, right under the objective and
  constraints, so you can edit them there without running cluster.py again.

KNOB COLUMNS: inputs from different plants share one table column and one chart when they have the same unit and
  the words of one name are contained in the other ('CO2 Removal Efficiency' and 'Absorber CO2 Removal Efficiency').
  Nothing is listed by hand. The header is the shortest name in the group. KNOB_SHORT below is an optional override.

SUMS: the objective and the constraints act on the SUM of a quantity over the plants that have it.
  That is the true cluster figure for amounts (tons/hr, MW, $/hr) but not for rates (lbs/kWh, $/ton),
  unless the quantity is a calculated amount (rate x production, e.g. $/ton x tons/hr = $/hr).

KNOBS: knobs are a list per plant, so one or several work the same way. Type e.g. 3 or 3,5 at the prompt.
UNITS: read from the column names (the first brackets), so nothing about units is hardcoded.
"""

import os, re, sys, json, shlex, math, shutil, hashlib, subprocess, warnings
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
KNOB_SHORT = {}               # optional: a phrase in a knob's name -> a header you want. Leave empty to group automatically.
QTY_LABEL = {}                # quantity key -> display name; filled in from the targets you track
SOLVER_NAME = "ipopt"
SOLVER_OPTIONS = {"bound_relax_factor": 0}     # options set on the solver in the notebook AND the app
MARGIN = 0.02                 # the sweep range sits this fraction of the band inside each end of the band the knobs can reach
GRID_POINTS = 50              # one knob: points scanned across its range to find the band
N_SAMPLES = 2000              # several knobs: random knob settings tried per plant to find the band
SWEEP_POINTS = 15             # number of targets in the sweep
SWEEP_STEP_COUNT = 50         # the app's target step = target range / this
N_STARTS = 10                 # random starts per solve (notebook, script and app all use the same number)

# small helpers shared by this script AND the generated notebook / app (one source of truth)
HELPERS = r'''
def unit_of(col):
    # the unit is the first (...) in a column name: 'Capacity Factor (%)' -> '%'
    m = re.search(r"\(([^()]*)\)", col)
    return m.group(1).strip() if m else ""

def with_unit(name, unit):
    return f"{name} ({unit})" if unit else name

def fmt_num(x):
    # 1,075.8 for big numbers, 0.512 for small ones
    return f"{x:,.1f}" if abs(x) >= 100 else f"{x:,.3f}"

# ---- grouping of inputs from different plants into shared columns and charts ----
# Two inputs share a group when they have the same unit and the words of one name are contained in the other's.
# 'CO2 Removal Efficiency (%)' and 'Absorber CO2 Removal Efficiency (%)' share a group.
# 'Natural Gas Cost ($/mscf)' and 'Natural Gas Cost ($/MMBtu, HHV)' do not (different units).
# The header of a group is its shortest name. Nothing is listed by hand.
GROUP_OF = {}      # column name -> (group key, header); filled once by set_groups()

def _words(col):
    name = re.sub(r"\([^()]*\)", "", col.split(":")[-1])
    return frozenset(re.findall(r"[a-z0-9]+", name.lower()))

def set_groups(cols):
    # group inputs by name: same unit, and the words of one name are contained in the other's
    cols = list(dict.fromkeys(cols))
    parent = {c: c for c in cols}
    def find(c):
        while parent[c] != c:
            c = parent[c]
        return c
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            wa, wb = _words(a), _words(b)
            if unit_of(a) == unit_of(b) and wa and wb and (wa <= wb or wb <= wa):
                parent[find(a)] = find(b)
    members = {}
    for c in cols:
        members.setdefault(find(c), []).append(c)
    GROUP_OF.clear()
    for grp in members.values():
        best = min(grp, key=lambda c: (len(_words(c)), len(c)))
        label = re.sub(r"\s*\([^()]*\)", "", best.split(":")[-1], count=1).strip()
        for c in grp:
            GROUP_OF[c] = (label.lower() + "|" + unit_of(best), label)

def short_knob(col):
    # a header you set yourself in KNOB_SHORT (longest matching phrase wins), else None
    base = re.sub(r"\([^()]*\)", "", col).lower()
    for key in sorted(KNOB_SHORT, key=len, reverse=True):
        if key in base:
            return KNOB_SHORT[key]
    return None

def knob_key(k):
    # inputs with the same key share one table column and one chart
    return short_knob(k) or (GROUP_OF[k][0] if k in GROUP_OF else re.sub(r"\s+", " ", k.split(":")[-1]).strip().lower())

def knob_name(col):
    # the shared name of the column's group, or its own name without the group prefix and the unit
    return short_knob(col) or (GROUP_OF[col][1] if col in GROUP_OF else re.sub(r"\s*\([^()]*\)", "", col.split(":")[-1], count=1).strip())

def knob_label(col):
    return with_unit(knob_name(col), unit_of(col))

def plant_knob_labels(p):
    # one label per knob of a plant; if two knobs would get the same label, use their full names
    labs = [knob_label(k) for k in p['knobs']]
    if len(set(labs)) < len(labs):
        labs = [with_unit(re.sub(r"\s*\([^()]*\)", "", k.split(":")[-1], count=1).strip(), unit_of(k)) for k in p['knobs']]
    return labs

def knob_heads(P):
    # one header per knob position: the shared name (+ unit) if every plant agrees, else 'Knob 2'
    heads = []
    for i in range(max(len(p["knobs"]) for p in P.values())):
        cols = [p["knobs"][i] for p in P.values() if len(p["knobs"]) > i]
        names = {knob_name(c) for c in cols}
        units = {unit_of(c) for c in cols}
        head = names.pop() if len(names) == 1 else f"Knob {i + 1}"
        if len(units) == 1 and "" not in units:
            head += f" ({units.pop()})"
        heads.append(head)
    return heads

# ---- the knob columns of the main tables ----
# Every plant has the same set of knobs (all share Eff, or all share CF ...): one column per knob position, as before.
# Plants have different knobs: one column per distinct knob. A plant that has that knob shows its optimised value.
# A plant that has that input but does not use it as a knob shows the FIXED value with a * after it.
# A plant that has no such input at all shows a dash.
def is_shared(P):
    sets = [sorted(knob_key(k) for k in p['knobs']) for p in P.values()]
    return all(s == sets[0] for s in sets)

def matrix_columns(P):
    # one column per distinct knob: knobs with the same key share a column (a repeated key inside one plant gets its own column)
    order, members = [], {}
    for n, p in P.items():
        seen = {}
        for k in p['knobs']:
            key = knob_key(k)
            i = seen.get(key, 0)
            seen[key] = i + 1
            if (key, i) not in members:
                order.append((key, i))
                members[(key, i)] = []
            members[(key, i)].append(k)
    heads = []
    for cid in order:
        cols = members[cid]
        names = {knob_name(c) for c in cols}
        units = {unit_of(c) for c in cols}
        head = names.pop() if len(names) == 1 else knob_name(cols[0])
        if cid[1]:
            head += f" {cid[1] + 1}"
        if len(units) == 1 and "" not in units:
            head += f" ({units.pop()})"
        heads.append(head)
    return order, heads

def matrix_cells(P, order, values):
    # {plant: [(number or None, is_fixed)]} one entry per column in `order`
    out = {}
    for n, p in P.items():
        cells, seen = {}, {}
        for k in p['knobs']:
            key = knob_key(k)
            i = seen.get(key, 0)
            seen[key] = i + 1
            cells[(key, i)] = (values[n, k], False)
        seen = {}
        for f, v in p['fixed'].items():
            key = knob_key(f)
            i = seen.get(key, 0)
            seen[key] = i + 1
            cells.setdefault((key, i), (v, True))
        out[n] = [cells.get(cid, (None, False)) for cid in order]
    return out

def knob_block(P, values, dec=2):
    # returns (headers, {plant: [text per knob column]}, matrix?) for the main tables
    # values: {(plant, knob): number}, the knob values to show
    def fmt(v, star=False):
        return f"{v:,.{dec}f}" + ("*" if star else "")
    if is_shared(P):
        heads = knob_heads(P)
        cells = {n: [fmt(values[n, k]) for k in p['knobs']] + [''] * (len(heads) - len(p['knobs'])) for n, p in P.items()}
        return heads, cells, False
    order, heads = matrix_columns(P)
    got = matrix_cells(P, order, values)
    cells = {n: [('—' if v is None else fmt(v, star)) for v, star in row] for n, row in got.items()}
    return heads, cells, True

def knob_list_lines(P, values):
    lines = ["Knob values :"]
    for n, p in P.items():
        lines.append(f"  {n}: " + ", ".join(f"{k} = {values[n, k]:.1f}" for k in p['knobs']))
    return lines

MEDIAN_NOTE = ("Values marked with * are not knobs. They are the fixed inputs of that plant: each is held at the median of "
               "the same column in that plant's own dataset, or at the value you chose instead of the median (set in "
               "cluster.py, or in the FIXED block of this file). Values without * are the knobs, which the optimiser "
               "adjusts. A dash means the plant has no such input at all. Fixed inputs do not change when the target changes.")

# ---- objective and constraints: every tracked target is a quantity you can optimise or constrain ----
def qty_text(q, units):
    # 'Cost of CO2 Captured ($/ton)': the quantity's name with its unit
    return with_unit(QTY_LABEL[q], units[q])

def sum_text(q, units):
    # the objective and the constraints act on the SUM over the plants, so they say so
    return "sum of " + qty_text(q, units)

def objective_text(obj, units):
    return ("minimise " if obj["sense"] == "min" else "maximise ") + sum_text(obj["qty"], units)

def constraint_text(c, units, val=None):
    v = c["value"] if val is None else val
    return f"{sum_text(c['qty'], units)} {c['op']} {v:,.2f}"

# the same, worded for the app header: 'Minimise sum of ...'  and  'Sum of ... = 1,500.00'
OP_SHOW = {"==": "=", ">=": "≥", "<=": "≤"}

def cap(s):
    return s[:1].upper() + s[1:]

def objective_line(obj, units):
    return cap(objective_text(obj, units))

def constraint_line(c, units, val=None):
    v = c["value"] if val is None else val
    return f"{cap(sum_text(c['qty'], units))} {OP_SHOW[c['op']]} {v:,.2f}"

def mpl(s):
    # matplotlib reads $...$ as maths, so a literal $ in a plot label needs a backslash
    return s.replace("$", r"\$")

def qty_expr(m, q, names):
    # the quantity as an expression of the model: summed over the plants that have it
    return sum(m.Q[q, n] for n in names if (q, n) in m.Q)

def compare(lhs, op, rhs):
    if op == "==":
        return lhs == rhs
    if op == ">=":
        return lhs >= rhs
    return lhs <= rhs
'''
exec(HELPERS)      # makes unit_of, qty_text, sum_text, fmt_num, ... available in this script too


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
class GoMenu(Exception):
    # raised when the person types 'menu' at a prompt that allows it
    pass


ADD_COLUMN = object()      # sentinel: Enter at a first-pass inputs/targets prompt means 'go add a calculated column' 


def ask(prompt, menu=False):
    raw = input(prompt).strip().strip('"').strip("'").replace("\\ ", " ")
    raw = raw.strip()
    if menu and raw.lower() == "menu":
        raise GoMenu()
    return raw

def prompt_block(question, *lines):
    # a question, one instruction per line, then a '>' to type after
    return question + "\n" + "".join("  " + l + "\n" for l in lines if l) + "> "


def echo_enter(text):
    # an empty Enter would leave the '>' blank: write what Enter stands for after it, e.g.  > [median 15]
    if sys.stdout.isatty():
        print("\033[A\033[2K> " + text)         # go up to the '>' line, clear it, write the text
    else:
        print("> " + text)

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
    with open(os.path.join(outdir, f"{base}.ipynb"), "w", encoding="utf-8") as f:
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
# Units, the objective, the constraints and the quantities all come from what you typed in cluster.py.
# Every tracked target is a quantity; its key is its lower-case name with the unit.
# The objective and constraints act on the SUM of a quantity over the plants, and are worded that way.
# The notebook, the script and the app share the SAME solver code (CORE), so they give the same numbers.
# =====================================================================
NB_INTRO = r'''# Cluster optimization layer

Loads the **real surrogate equations** (the saved `*_eq.json` files) for @@PLANT_LIST@@, builds a
Pyomo model where each plant's **knobs** (the inputs chosen in cluster.py) are the decision variables,
and solves the objective and constraints below. It then sweeps the first constraint's target and
plots the result.

**Objective:** @@OBJ_TEXT@@

**Constraints:** @@CONS_TEXT@@.

The objective and the constraints act on the **sum** of each quantity over the plants that have it.
That sum is the true cluster figure for amounts (tons/hr, MW, \$/hr), but not for rates (lbs/kWh, \$/ton,
\$/MWh): for a rate it is just the plants' rates added together, not the cluster's own rate, unless the
quantity is a calculated amount (rate × production, for example \$/ton × tons/hr = \$/hr).@@CALC_TEXT@@'''

NB_IMPORTS = r'''import os, re, json, textwrap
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
## Every other input is held fixed at the value in FIXED below (the dataset median, or the value you typed in cluster.py).
## 'qtys' holds the targets you chose to track: quantity key -> equation file.

PLANTS = {
@@PLANTS@@
}

# what to optimise and what to hold to (typed in cluster.py)
#   sense: 'min' or 'max'      qty: a quantity key (see QTY_LABEL)      op: '==', '>=' or '<='
# Both act on the SUM of the quantity over the plants that have it.
# The FIRST constraint is the target that the sweep changes; the others stay fixed.
OBJECTIVE = @@OBJECTIVE@@
CONSTRAINTS = @@CONSTRAINTS@@

# fixed inputs: every input that is NOT a knob, for each plant.
# Each value is the dataset median, or the value you typed in cluster.py instead of the median.
# You can edit any value here and run again, without running cluster.py.
FIXED = {
@@FIXED@@
}

# the sweep: the first constraint's target goes from T_MIN to T_MAX in SWEEP_POINTS steps
T_MIN, T_MAX, SWEEP_POINTS = @@T_MIN@@, @@T_MAX@@, @@SWEEP_N@@

# random starting points per solve (the problem can have several local optima, so more starts is safer)
N_STARTS = @@N_STARTS@@

SOLVER_NAME = @@SOLVER@@
SOLVER_OPTIONS = @@SOLVER_OPTIONS@@

# optional: a phrase in a knob's name -> a table header you want. Leave empty to group inputs automatically by name and unit.
KNOB_SHORT = @@KNOB_SHORT@@

# the name of every quantity (one per tracked target)
QTY_LABEL = @@QTY_LABEL@@

# small helpers that read units and short names out of the column names, and describe the objective
@@HELPERS@@

# units come from the column names chosen in cluster.py (the text in the first brackets)
UNITS = @@UNITS@@

# group the inputs of all plants into shared table columns and charts (same unit, overlapping names)
set_groups([c for p in PLANTS.values() for c in p['inputs']])

# every quantity the objective and constraints can use, in the order they were listed in cluster.py
QTYS = list(QTY_LABEL)

# text for headers, labels and printouts
OBJ_TEXT = objective_text(OBJECTIVE, UNITS)
OBJ_LABEL = ('Minimum ' if OBJECTIVE['sense'] == 'min' else 'Maximum ') + sum_text(OBJECTIVE['qty'], UNITS)
Q0 = CONSTRAINTS[0]['qty']
TARGET_LABEL = with_unit('Sum of ' + QTY_LABEL[Q0] + ' target', UNITS[Q0])      # the swept target, e.g. 'Sum of CO2 Product target (tons/hr)'

# every (plant, knob) pair is one decision variable
KEYS = [(n, k) for n, p in PLANTS.items() for k in p['knobs']]'''

NB_LOAD = r'''# Load each plant's equations + its fixed inputs & knob ranges, and report data quality.
for name, p in PLANTS.items():
    df = pd.read_csv(p['csv']).dropna(how='all')        # drop only the trailing fully-blank row
    nulls = int(df.isna().sum().sum())                  # real missing cells  -> want 0
    dups  = int(df.duplicated().sum())                  # duplicate rows       -> want 0
    inputs = p['inputs']                                # the inputs typed for this plant in cluster.py

    # the knobs are optimised; every other input is held at its value in FIXED (edit it in the FIXED block above)
    p['fixed'] = dict(FIXED[name])
    missing = [f for f in inputs if f not in p['knobs'] and f not in p['fixed']]
    if missing:
        raise KeyError(f"FIXED has no value for {missing} in plant {name}")

    # knob ranges come from the dataset, unless overridden in cluster.py
    p['bounds'] = {k: tuple(p.get('bounds_override', {}).get(k) or (float(df[k].min()), float(df[k].max())))
                   for k in p['knobs']}

    # p['qtys'] maps each quantity key to the path of its equation file; json.load turns the file into a Python dict
    # p['eqs'] stores those dicts: quantity key -> equation
    p['eqs'] = {q: json.load(open(path)) for q, path in p['qtys'].items()}

    # name + unit for each knob, read from its column name (the full names print in 'Knob values' below)
    parts = []
    for i, (k, (lo, hi)) in enumerate(p['bounds'].items()):
        lab = knob_name(k)
        u = unit_of(k)
        unit_txt = (u if u == '%' else ' ' + u) if u else ''
        parts.append(f"{lab} {lo:.1f}-{hi:.1f}{unit_txt}")
    print(f"{name:9}  nulls={nulls}  duplicates={dups}  {', '.join(parts)}  ({len(df)} rows)")'''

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

# the solver code shared by the notebook, the script and the app (so all three give the same numbers)
CORE = r'''def knob_keys(P):
    # every (plant, knob) pair is one decision variable
    return [(n, k) for n, p in P.items() for k in p['knobs']]


def build_model(P, target):
    """Solve OBJECTIVE subject to CONSTRAINTS. `target` replaces the FIRST constraint's value
    (the sweep changes it); the other constraints keep the values typed in cluster.py.
    Decision variables = each plant's knobs (the inputs chosen in cluster.py).
    m.E[plant, knob] is the variable for that plant's knob.
    m.Q[quantity, plant] is that plant's value of the quantity, built from its equation."""
    keys = knob_keys(P)
    m = ConcreteModel()
    m.E = Var(keys, domain=NonNegativeReals)          # one variable per (plant, knob)
    for (n, k) in keys:
        m.E[n, k].setlb(P[n]['bounds'][k][0]); m.E[n, k].setub(P[n]['bounds'][k][1])       # lb = lower bound, ub = upper bound

    def vmap(name):      # feature values for this plant: fixed inputs + the knob variables
        v = dict(P[name]['fixed'])                 # copy the plant's fixed inputs
        for k in P[name]['knobs']:
            v[k] = m.E[name, k]                    # add each knob, as a Pyomo variable
        return v

    # every tracked quantity of every plant, rebuilt straight from the real equations
    # (q, n) = (quantity key, plant name); a plant only gets an entry for the quantities it has
    m.Q = {(q, n): equation_value(eq, vmap(n)) for n, p in P.items() for q, eq in p['eqs'].items()}

    # objective: minimise or maximise the SUM of one quantity over the plants
    m.obj = Objective(expr=qty_expr(m, OBJECTIVE['qty'], P),
                      sense=minimize if OBJECTIVE['sense'] == 'min' else maximize)

    # constraints: each one is  sum of a quantity  ==, >= or <=  value
    m.cons = ConstraintList()
    for i, c in enumerate(CONSTRAINTS):
        rhs = target if i == 0 else c['value']
        expr = compare(qty_expr(m, c['qty'], P), c['op'], rhs)
        if isinstance(expr, (bool, np.bool_)):      # the quantity does not depend on any knob: always met, or never
            if not expr:
                raise RuntimeError(f"{constraint_text(c, UNITS, rhs)} can never be met (that quantity does not depend on the knobs).")
            continue
        m.cons.add(expr)
    return m


def solve_once(P, target, n_starts=N_STARTS, seed=0, prev=None):
    """Solve one target from several starting points and return the best.
    Starting points: the previous solution (warm start), every knob at its lowest / middle / highest bound,
    and n_starts random points. The problem can have several local optima, so more starts is safer."""
    rng = np.random.default_rng(seed)
    keys = knob_keys(P)
    corners = [{(n, k): P[n]['bounds'][k][0] for (n, k) in keys},
               {(n, k): sum(P[n]['bounds'][k]) / 2 for (n, k) in keys},
               {(n, k): P[n]['bounds'][k][1] for (n, k) in keys}]
    starts = ([prev] if prev is not None else []) + corners + \
             [{(n, k): rng.uniform(*P[n]['bounds'][k]) for (n, k) in keys} for _ in range(n_starts)]
    best = None
    for start in starts:
        m = build_model(P, target)
        for (n, k) in keys:
            lb, ub = P[n]['bounds'][k]
            m.E[n, k].set_value(min(max(start[n, k], lb), ub))
        s = SolverFactory(SOLVER_NAME)      # new solver for every solve
        for opt, val in SOLVER_OPTIONS.items():
            s.options[opt] = val
        res = s.solve(m)
        if res.solver.termination_condition not in (TerminationCondition.optimal,
                                                    TerminationCondition.locallyOptimal):
            continue
        c = value(m.obj)
        better = best is None or (c < best['obj'] if OBJECTIVE['sense'] == 'min' else c > best['obj'])
        if better:
            best = {'obj': c,
                    'E':   {key: value(m.E[key]) for key in keys},
                    'Q':   {key: value(m.Q[key]) for key in m.Q}}
    if best is None:
        raise RuntimeError(f"No feasible solution for target {fmt_num(target)}")
    return best


def sweep(P, lo, hi, n_points, n_starts=N_STARTS):
    """Objective vs target: solve n_points targets from lo to hi, warm-starting from the previous solution.
    A target the constraints can't meet is skipped."""
    targets = np.linspace(lo, hi, n_points)
    objs, effs, ok = [], [], []
    prev = None
    for t in targets:
        try:
            best = solve_once(P, t, n_starts=n_starts, prev=prev)
        except RuntimeError:
            print(f"  {TARGET_LABEL} = {fmt_num(t)}: no feasible solution, skipped")
            continue
        ok.append(t); objs.append(best['obj']); effs.append(best['E']); prev = best['E']
    if not ok:
        raise RuntimeError("No target in the sweep range is feasible. Check the objective and constraints.")
    return np.array(ok), objs, effs'''

NB_MODEL = r'''def plant_vals(p, v):
    # every quantity this plant has, as numbers, for the input values v
    return {q: equation_value(eq, v) for q, eq in p['eqs'].items()}

def inputs_at(p, side):
    # the plant's inputs with every knob at its lowest (side=0) or highest (side=1) bound
    return {**p['fixed'], **{k: p['bounds'][k][side] for k in p['knobs']}}

def show_table(headers, rows, decs, first_left=True):
    # print a table whose column widths fit the headers and the values
    # headers: column names | rows: lists of values (text, number or None) | decs: decimals for each column
    # None prints as a dash (no value at all); '' prints blank
    txt = [['—' if v is None else v if isinstance(v, str) else f"{v:.{d}f}" for v, d in zip(r, decs)] for r in rows]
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
    return df'''

NB_SOLVE = r'''# single solve, to test one target: the first constraint's value typed in cluster.py (kept inside the sweep range, as in the app).
# It uses the same multi-start solve as the app, so the numbers are the same.
t0 = min(max(CONSTRAINTS[0]['value'], T_MIN), T_MAX)

print('Objective  :', OBJ_TEXT)
for i, c in enumerate(CONSTRAINTS):
    print('Constraint :', constraint_text(c, UNITS, t0 if i == 0 else None))

best = solve_once(PLANTS, t0)

# trying to find the best combo of knob values for the objective, within the constraints
# The knobs are the only free variables. The solver tries values for them.
# Everything else is calculated from the knobs and the fixed inputs, using the equations. It isn't searched for.
totals = {q: sum(v for (qq, n), v in best['Q'].items() if qq == q) for q in QTYS}

print()
print(f"Objective value : {best['obj']:,.3f} {UNITS[OBJECTIVE['qty']]}   ({OBJ_TEXT})")
for i, c in enumerate(CONSTRAINTS):
    asked = t0 if i == 0 else c['value']
    print(f"  {sum_text(c['qty'], UNITS)} = {totals[c['qty']]:,.3f}   (asked: {c['op']} {asked:,.3f})")
print()

# per-plant table, from the solved knob values. The TOTAL row adds the plants up.
# One column per knob (blank / dash where a plant has no such input) and one column per tracked quantity.
heads, cells, matrix = knob_block(PLANTS, best['E'])
hdr = ['Plant'] + heads + [qty_text(q, UNITS) for q in QTYS]
decs = [None] * (1 + len(heads)) + [3] * len(QTYS)
rows = [[n] + cells[n] + [best['Q'].get((q, n)) for q in QTYS] for n in PLANTS]
rows.append(['TOTAL'] + [''] * len(heads) + [totals[q] for q in QTYS])

knob_lines = knob_list_lines(PLANTS, best['E'])
if matrix:
    show_table(hdr, rows, decs)
    print()
    print('\n'.join(knob_lines))
    print()
    print(textwrap.fill(MEDIAN_NOTE, 110))
else:
    print('\n'.join(knob_lines))
    print()
    show_table(hdr, rows, decs)
print()
print("TOTAL is the sum of the plants. That is the true cluster figure for amounts (tons/hr, MW, $/hr).")
print("For a rate (lbs/kWh, $/ton, $/MWh) it is only the plants' rates added together, unless the quantity is a calculated amount.")
print(f"Check: {sum_text(OBJECTIVE['qty'], UNITS)} = {totals[OBJECTIVE['qty']]:,.3f}  vs  objective = {best['obj']:,.3f}")'''

NB_SWEEP = r'''# sweep the target of the first constraint (loop over one target)
# picks a target, and the solver chooses the knob values (within those bounds) that give the best objective.
# Each target is solved from several starting points, warm-starting from the previous solution (a warm start
# means giving the solver a good initial guess for the knobs before it searches). A target the constraints can't meet is skipped.
targets, costs, effs = sweep(PLANTS, T_MIN, T_MAX, SWEEP_POINTS)

# TABLE A1 and A2: every plant with all its knobs at their lowest (A1) and at their highest (A2),
# and every tracked quantity at those knob values. Same knob columns as the main table above.
# TOTAL adds the plants up (a quantity a plant does not have is left blank).
def corner_table(side):
    values = {(n, k): p['bounds'][k][side] for n, p in PLANTS.items() for k in p['knobs']}
    heads, cells, matrix = knob_block(PLANTS, values)
    hdr = ['Plant'] + heads + [qty_text(q, UNITS) for q in QTYS]
    decs = [None] * (1 + len(heads)) + [3] * len(QTYS)
    rows = []
    tot = {q: 0 for q in QTYS}
    for n, p in PLANTS.items():
        out = plant_vals(p, inputs_at(p, side))        # every quantity with every knob at that end of its range
        rows.append([n] + cells[n] + [out.get(q) for q in QTYS])
        for q, v in out.items():
            tot[q] += v
    rows.append(['TOTAL'] + [''] * len(heads) + [tot[q] for q in QTYS])
    return hdr, rows, decs, matrix

hdrA1, rowsA1, decsA1, matA = corner_table(0)
hdrA2, rowsA2, decsA2, _ = corner_table(1)
titleA1 = "TABLE A1: all knobs at their lowest"
titleA2 = "TABLE A2: all knobs at their highest"
noteA = ("TOTAL is the sum of the plants. With several knobs these corners may not be the true minimum and maximum; "
         "the true reachable ranges are in the quantity list printed by cluster.py.")
if matA:
    noteA += " " + MEDIAN_NOTE
print(titleA1)
show_table(hdrA1, rowsA1, decsA1)
print()
print(titleA2)
show_table(hdrA2, rowsA2, decsA2)
print()
print(textwrap.fill(noteA, 110))

names = list(PLANTS)

# SWEEP TABLE: one row per target, everything side by side
notes = [f"SWEEP TABLE: each row solves '{OBJ_TEXT}', with the first constraint set to the target in the first column.",
         "Knob values are chosen automatically by the solver (best objective within the constraints).",
         "Constraints: " + '; '.join([f"{sum_text(CONSTRAINTS[0]['qty'], UNITS)} {CONSTRAINTS[0]['op']} target"] +
                                     [constraint_text(c, UNITS) for c in CONSTRAINTS[1:]]),
         "Each Total column is the sum of the plants: the true cluster figure for amounts (tons/hr, MW, $/hr), not for rates (lbs/kWh, $/ton, $/MWh) unless the quantity is a calculated amount."]
print()
for line in notes:
    print(line)
print()

# one set of knob columns per plant, each named after the plant's own knob;
# after the plants: the cluster total of every quantity in QTYS
colsS = [TARGET_LABEL]
decsS = [3]
for n in names:
    labs = plant_knob_labels(PLANTS[n])
    colsS += [f"{n} {l}" for l in labs]
    decsS += [1] * len(labs)
colsS += [with_unit('Sum of ' + QTY_LABEL[q], UNITS[q]) for q in QTYS]
decsS += [3] * len(QTYS)

rowsS = []
for t, e in zip(targets, effs):        # loop over each target and the knob values that give the best objective
    row = [t]                          # start the row with the target
    tot = {q: 0 for q in QTYS}         # running cluster totals for every quantity
    for n in names:                    # loop over each plant
        p = PLANTS[n]                              # get the plant data
        kv = {k: e[n, k] for k in p['knobs']}      # this plant's knob values
        out = plant_vals(p, {**p['fixed'], **kv})  # every quantity of this plant: fixed inputs + the knob values
        row += list(kv.values())                   # add the plant's knob values to the row
        for q, val in out.items():
            tot[q] += val                          # running total of each quantity across the cluster
    rowsS.append(row + [tot[q] for q in QTYS])     # add the cluster-wide totals to the row
show_table(colsS, rowsS, decsS, first_left=False)'''

NB_EXCEL = r'''# pip install openpyxl   (run once in a terminal if you get an ImportError)
# uses the tables built in the sweep cell above (A1 and A2: hdrA1 / rowsA1 / decsA1 and hdrA2 / rowsA2 / decsA2,
# and the sweep table: rowsS / colsS / decsS) and its notes

dfA1 = to_df(rowsA1, hdrA1, decsA1)
dfA2 = to_df(rowsA2, hdrA2, decsA2)
dfS = to_df(rowsS, colsS, decsS)
nA = len(dfA1)

with pd.ExcelWriter('cluster_sweep.xlsx', engine='openpyxl') as xw:
    # sheet 'Table A': A1 on top, A2 below it, then the note
    dfA1.to_excel(xw, sheet_name='Table A', index=False, startrow=1)
    wsA = xw.sheets['Table A']
    wsA.cell(row=1, column=1, value=titleA1)
    dfA2.to_excel(xw, sheet_name='Table A', index=False, startrow=nA + 5)
    wsA.cell(row=nA + 5, column=1, value=titleA2)
    wsA.cell(row=2 * nA + 8, column=1, value=noteA)

    dfS.to_excel(xw, sheet_name='Sweep table', index=False, startrow=len(notes) + 1)
    for i, line in enumerate(notes, start=1):
        xw.sheets['Sweep table'].cell(row=i, column=1, value=line)

    # widen each column to fit its header
    for name, df in [('Table A', dfA1), ('Sweep table', dfS)]:
        ws = xw.sheets[name]
        for j, c in enumerate(df.columns, start=1):
            ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = len(c) + 2

print('saved cluster_sweep.xlsx')'''

NB_PLOT1 = r'''# plot 1: objective at each target
plt.figure(figsize=(7, 4))
plt.plot(targets, costs, 'o-')
plt.xlabel(mpl(TARGET_LABEL))
plt.ylabel(mpl(OBJ_LABEL))
plt.title('Objective at each target')
plt.grid(alpha=.3); plt.tight_layout(); plt.show()'''

NB_PLOT2 = r'''# --- plot 2: how the optimiser sets each plant, one chart per knob ---
# knobs are grouped automatically (same unit, overlapping names; see set_groups),
# so "Absorber CO2 Removal Efficiency (%)" and "CO2 Removal Efficiency (%)" share one chart. Each line is one plant.
groups = {}                                     # group key -> {'names': [knob names], 'items': [(plant, knob column)]}
for (n, k) in KEYS:
    g = groups.setdefault(knob_key(k), {'names': [], 'items': []})
    g['names'].append(k.split(":")[-1].strip())
    g['items'].append((n, k))

for g in groups.values():
    title = min(g['names'], key=len)            # the shortest name in the group, e.g. 'CO2 Removal Efficiency (%)'
    fig, ax = plt.subplots(figsize=(7, 4))
    ys = []
    for (n, k) in g['items']:
        y = np.round([e[n, k] for e in effs], 6)            # rounds away solver noise like 1e-10
        ys.extend(y)
        ax.plot(targets, y, 'o-', label=mpl(n))
    ax.ticklabel_format(useOffset=False, axis='y')          # no '1e-10 + 9e1' text next to the axis
    lo, hi = min(ys), max(ys)
    if hi - lo < 1e-3:                                      # a flat line: give the axis some room
        ax.set_ylim(lo - 1, hi + 1)
    ax.set_xlabel(mpl(TARGET_LABEL))
    ax.set_ylabel(mpl(title))
    ax.set_title(mpl('How each plant sets: ' + title))
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); plt.show()'''


APP = r'''## Run it from this folder (needs streamlit + pyomo + the solver installed):
##     python3 -m streamlit run cluster_app.py

"""
cluster_app.py  -  Streamlit app for the cluster optimizer (generated by cluster.py).

Same surrogate equations, same Pyomo model and same solver code as cluster_opt.ipynb / cluster_opt.py.
Decision variables = each plant's knobs. Objective and constraints = what you typed in cluster.py.
The sidebar sets the first constraint's target.
You can edit OBJECTIVE, CONSTRAINTS and FIXED below without running cluster.py again.
"""

import os, re, json, html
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

# 'qtys' holds the targets you chose to track: quantity key -> equation file
PLANTS_CFG = {
@@PLANTS@@
}

# what to optimise and what to hold to (typed in cluster.py); both act on the SUM over the plants
# The FIRST constraint is the target set in the sidebar; the others stay fixed.
OBJECTIVE = @@OBJECTIVE@@
CONSTRAINTS = @@CONSTRAINTS@@

# fixed inputs: every input that is NOT a knob, for each plant.
# Each value is the dataset median, or the value you typed in cluster.py instead of the median.
# You can edit any value here and save; the app picks it up without running cluster.py.
FIXED = {
@@FIXED@@
}

SOLVER_NAME = @@SOLVER@@
SOLVER_OPTIONS = @@SOLVER_OPTIONS@@        # set on every solve, the same as in the notebook

# target range confirmed in cluster.py (for the first constraint's quantity)
T_MIN, T_MAX, T_STEP = @@T_MIN@@, @@T_MAX@@, @@STEP@@
SWEEP_POINTS = @@SWEEP_N@@

# random starting points per solve (the sidebar can change it; the default is the same as the notebook)
N_STARTS = @@N_STARTS@@

# optional: a phrase in a knob's name -> a table header you want. Leave empty to group inputs automatically by name and unit.
KNOB_SHORT = @@KNOB_SHORT@@
QTY_LABEL = @@QTY_LABEL@@

@@HELPERS@@

UNITS = @@UNITS@@

# group the inputs of all plants into shared table columns and charts (same unit, overlapping names)
set_groups([c for p in PLANTS_CFG.values() for c in p['inputs']])

QTYS = list(QTY_LABEL)

# the quantities that were built as calculated columns in cluster.py (rate x production and so on)
CALC_QTYS = @@CALC_QTYS@@

OBJ_TEXT = objective_text(OBJECTIVE, UNITS)
OBJ_LABEL = ('Minimum ' if OBJECTIVE['sense'] == 'min' else 'Maximum ') + sum_text(OBJECTIVE['qty'], UNITS)
Q0 = CONSTRAINTS[0]['qty']
TARGET_LABEL = with_unit('Sum of ' + QTY_LABEL[Q0] + ' target', UNITS[Q0])

# changes whenever you edit the settings above, so the cached results below are never stale
SIG = json.dumps([PLANTS_CFG, OBJECTIVE, CONSTRAINTS, FIXED, SOLVER_OPTIONS], sort_keys=True, default=str)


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


# ---------------------------------------------------------------- Pyomo model + solver (identical to the notebook)
def plant_vals(p, v):
    # every quantity this plant has, as numbers, for the input values v
    return {q: equation_value(eq, v) for q, eq in p['eqs'].items()}

@@CORE@@


# ---------------------------------------------------------------- load once (cached)
@st.cache_data(show_spinner="Loading surrogate equations...")
def load_plants(sig):
    P = {}
    for name, cfg in PLANTS_CFG.items():
        df = pd.read_csv(cfg['csv']).dropna(how='all')
        bounds = {k: tuple(cfg.get('bounds_override', {}).get(k) or (float(df[k].min()), float(df[k].max())))
                  for k in cfg['knobs']}
        P[name] = {
            'knobs':  cfg['knobs'],
            'fixed':  dict(FIXED[name]),          # edit the values in the FIXED block above
            'bounds': bounds,
            'eqs':    {q: json.load(open(path)) for q, path in cfg['qtys'].items()},
        }
    return P

@st.cache_data(show_spinner="Solving the sweep...")
def run_sweep(_P, sig, lo, hi, n_points=SWEEP_POINTS, n_starts=N_STARTS):
    """Full objective-vs-target sweep (cached). Underscores skip hashing the unhashable args."""
    return sweep(_P, lo, hi, n_points, n_starts)


# ---------------------------------------------------------------- look and feel
def esc(s):
    # safe text for the HTML below; $ and * are written as entities so Streamlit never reads them as maths or emphasis
    return html.escape(str(s)).replace("$", "&#36;").replace("*", "&#42;")

def card(label, val, unit, primary=False):
    # name on top, number in the middle, unit underneath (always one line, so every card has the same height)
    cls = "kpi primary" if primary else "kpi"
    return (f'<div class="{cls}"><div class="lbl">{esc(label)}</div>'
            f'<div class="val">{esc(val)}</div>'
            f'<div class="unit">{esc(unit) if unit else "&nbsp;"}</div></div>')

def card_rows(cards):
    # as many cards as you like, laid out in balanced rows of at most 4:
    # 8 cards -> 4 + 4, 7 -> 4 + 3, 5 -> 3 + 2, 10 -> 4 + 3 + 3. Every row shares the same column widths.
    n = len(cards)
    nrows = -(-n // 4)
    base, extra = divmod(n, nrows)
    sizes = [base + 1] * extra + [base] * (nrows - extra)
    width = max(max(sizes), 3)
    out, i = [], 0
    for s in sizes:
        out.append(f'<div class="kpi-row" style="grid-template-columns: repeat({width}, minmax(0, 1fr));">'
                   + "".join(cards[i:i + s]) + '</div>')
        i += s
    return "".join(out)

def split_head(h):
    # 'Eff (%)' -> ('Eff', '(%)') so a header can sit on two lines: the name, then the unit under it
    m = re.match(r"^(.*?)\s*(\([^()]*\))\s*$", h)
    return (m.group(1), m.group(2)) if m else (h, "")

def cell_text(v, f):
    # text (knob cells, already formatted, may end in *) is shown as it is; no value at all is a dash
    if isinstance(v, str):
        return esc(v) if v else "—"
    if v is None or v != v:
        return "—"
    return f.format(v)

def html_table(cols, rows):
    # cols: [(name, unit, number format)]   rows: [(plant, [values])]
    # headers wrap onto two lines (name, then unit); a wide table scrolls sideways instead of squeezing the columns
    head = "<th>Plant</th>" + "".join(
        "<th>" + esc(nm) + ("<span>" + esc(u) + "</span>" if u else "") + "</th>" for nm, u, _ in cols)
    body = ""
    for plant, vals in rows:
        cells = "".join("<td>" + cell_text(v, f) + "</td>" for v, (_, _, f) in zip(vals, cols))
        body += "<tr><td>" + esc(plant) + "</td>" + cells + "</tr>"
    return ('<div class="tbl-wrap"><table class="tbl"><thead><tr>' + head + "</tr></thead><tbody>"
            + body + "</tbody></table></div>")

def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=.25)

CSS = """
<style>
section[data-testid="stSidebar"] {width: 310px !important;}
.block-container {padding-top: 2.2rem; max-width: 1300px;}
.kpi-row {display: grid; gap: 12px; margin-bottom: 12px;}
.kpi {border: 1px solid rgba(128,128,128,.28); border-radius: 10px; padding: 14px 16px; background: rgba(128,128,128,.07); min-width: 0;}
.kpi.primary {border-color: #2f6fed; background: rgba(47,111,237,.10);}
.kpi .lbl {font-size: .78rem; opacity: .72; line-height: 1.3; min-height: 2.6em; overflow-wrap: anywhere;}
.kpi .val {font-size: 1.45rem; font-weight: 600; line-height: 1.25; margin-top: 4px; overflow-wrap: anywhere;}
.kpi .unit {font-size: .8rem; opacity: .65; margin-top: 2px; min-height: 1.2em;}
.problem {border-left: 3px solid #2f6fed; padding: 6px 14px; margin: 4px 0 14px; font-size: .92rem; line-height: 1.6;}
.note {font-size: .875rem; line-height: 1.5; margin: 6px 0 14px;}
.tbl-wrap {overflow-x: auto; border: 1px solid rgba(128,128,128,.28); border-radius: 10px; margin: 4px 0 12px;}
.tbl {border-collapse: collapse; width: max-content; min-width: 100%; font-size: .88rem;}
.tbl th {text-align: right; vertical-align: bottom; padding: 10px 12px; font-weight: 600; line-height: 1.25; min-width: 96px; max-width: 160px; background: rgba(128,128,128,.08); border-bottom: 1px solid rgba(128,128,128,.35);}
.tbl th span {display: block; font-weight: 400; opacity: .65; font-size: .78rem;}
.tbl th:first-child, .tbl td:first-child {text-align: left; min-width: 70px; font-weight: 600;}
.tbl td {padding: 8px 12px; text-align: right; white-space: nowrap; border-bottom: 1px solid rgba(128,128,128,.15); font-variant-numeric: tabular-nums;}
div[data-testid="stExpander"] details div[data-testid="stMarkdownContainer"] p,
div[data-testid="stExpander"] details div[data-testid="stMarkdownContainer"] li {font-size: .875rem !important; line-height: 1.5;}
@media (max-width: 900px) {.kpi-row {grid-template-columns: repeat(2, minmax(0, 1fr)) !important;}}
</style>
"""


# ================================================================ UI
st.set_page_config(page_title="Cluster Optimizer", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

P = load_plants(SIG)

# --- sidebar: the target and the advanced setting, each with its allowed range underneath ---
# --- sidebar: the target and the advanced setting, each with its allowed range underneath ---
st.sidebar.header("Controls")
num_fmt = "%.0f" if float(T_STEP).is_integer() else "%.3f"
target = st.sidebar.number_input(
    cap(sum_text(Q0, UNITS)),
    min_value=float(T_MIN), max_value=float(T_MAX),
    value=float(min(max(CONSTRAINTS[0]['value'], T_MIN), T_MAX)),
    step=float(T_STEP), format="%g")
st.sidebar.caption(f"Allowed range: {fmt_num(T_MIN)} to {fmt_num(T_MAX)}")
with st.sidebar.expander("Advanced"):
    n_starts = int(st.number_input("Random starts per solve", min_value=1, max_value=50, value=N_STARTS, step=1,
                                   help="More starts is more robust against local optima, but slower."))
    st.caption("Allowed range: 1 to 50")

# --- header ---
st.title("Cluster Optimizer")
st.caption("Plants: @@PLANT_LIST@@  ·  solved with the real surrogate equations")

cons_lines = [constraint_line(CONSTRAINTS[0], UNITS, target)] + [constraint_line(c, UNITS) for c in CONSTRAINTS[1:]]
st.markdown('<div class="problem"><b>Objective:</b>&nbsp; ' + esc(objective_line(OBJECTIVE, UNITS)) + '<br>'
            + '<b>' + ('Constraint' if len(cons_lines) == 1 else 'Constraints') + ':</b>&nbsp; '
            + '<br>'.join(esc(s) for s in cons_lines) + '</div>', unsafe_allow_html=True)

# --- single solve at the chosen target ---
try:
    with st.spinner("Solving..."):
        best = solve_once(P, target, n_starts=n_starts)
except Exception as e:
    st.error(str(e))
    st.stop()

oq = OBJECTIVE['qty']
totals = {q: sum(v for (qq, n), v in best['Q'].items() if qq == q) for q in QTYS}
sense_word = 'Minimised' if OBJECTIVE['sense'] == 'min' else 'Maximised'
cards = [card(f"{sense_word}: {QTY_LABEL[oq]}", fmt_num(best['obj']), UNITS[oq], primary=True)]
for q in QTYS:
    if q != oq:
        cards.append(card(QTY_LABEL[q], fmt_num(totals[q]), UNITS[q]))
st.markdown(card_rows(cards), unsafe_allow_html=True)

tab_dispatch, tab_sweep = st.tabs(["Dispatch", "Sweep"])

# --- tab 1: what each plant does at this target ---
with tab_dispatch:
    heads, cells, matrix = knob_block(P, best['E'])
    cols = [(*split_head(h), "{}") for h in heads] + \
           [(QTY_LABEL[q], f"({UNITS[q]})" if UNITS[q] else "", "{:,.3f}") for q in QTYS]
    rows = [(n, cells[n] + [best['Q'].get((q, n)) for q in QTYS]) for n in P]
    st.markdown(html_table(cols, rows), unsafe_allow_html=True)
    if matrix:
        # plants have different knobs: list them under the table and explain the * values
        lines = knob_list_lines(P, best['E'])
        body = "<b>" + esc(lines[0]) + "</b><br>" + "<br>".join("&nbsp;&nbsp;" + esc(l.strip()) for l in lines[1:])
        st.markdown('<div class="note">' + body + '<br><br>' + esc(MEDIAN_NOTE) + '</div>', unsafe_allow_html=True)

# --- tab 2: the sweep curves (cached) with the current target marked ---
with tab_sweep:
    try:
        targets, objs, effs = run_sweep(P, SIG, T_MIN, T_MAX, n_starts=n_starts)
    except Exception as e:
        st.error(str(e))
        st.stop()

    # one chart per knob: knobs that share a group (same unit, overlapping names) share a chart, one line per plant
    groups = {}
    for (n, k) in knob_keys(P):
        g = groups.setdefault(knob_key(k), {'names': [], 'items': []})
        g['names'].append(k.split(":")[-1].strip())
        g['items'].append((n, k))

    chart_cols = st.columns(2)

    with chart_cols[0]:
        fig1, ax1 = plt.subplots(figsize=(6, 3.8), constrained_layout=True)
        ax1.plot(targets, objs, 'o-', color="#2f6fed")
        ax1.axvline(target, color='#d9534f', ls='--', lw=1, label='current target')
        ax1.set_xlabel(mpl(TARGET_LABEL))
        ax1.set_ylabel(mpl(OBJ_LABEL))
        ax1.set_title('Objective across the target range', fontsize=11)
        style_axes(ax1); ax1.legend(frameon=False)
        st.pyplot(fig1)

    for i, g in enumerate(groups.values(), start=1):
        title = min(g['names'], key=len)
        with chart_cols[i % 2]:
            fig, ax = plt.subplots(figsize=(6, 3.8), constrained_layout=True)
            ys = []
            for (n, k) in g['items']:
                y = np.round([e[n, k] for e in effs], 6)
                ys.extend(y)
                ax.plot(targets, y, 'o-', label=mpl(n))
            ax.ticklabel_format(useOffset=False, axis='y')
            lo, hi = min(ys), max(ys)
            if hi - lo < 1e-3:
                ax.set_ylim(lo - 1, hi + 1)
            ax.axvline(target, color='#d9534f', ls='--', lw=1)
            ax.set_xlabel(mpl(TARGET_LABEL))
            ax.set_ylabel(mpl(title))
            ax.set_title(mpl('How each plant sets: ' + title), fontsize=11)
            style_axes(ax); ax.legend(frameon=False)
            st.pyplot(fig)

with st.expander("How to read these numbers"):
    calc_names = [qty_text(q, UNITS) for q in CALC_QTYS if q in QTYS]
    text = (
        "**Every total on this page is the sum over the plants that report that quantity.**\n\n"
        "- **Amounts** (tons/hr, MW, \\$/hr): the sum is the true cluster figure.\n"
        "- **Rates and ratios** (lbs/kWh, \\$/ton, \\$/MWh): a plain sum is *not* a cluster rate. It only adds the "
        "plants' rates together, so it has no physical meaning on its own.\n"
        "- **Calculated columns:** when a rate has been turned into an amount in cluster.py "
        "(for example \\$/ton × tons/hr = \\$/hr), the sum of that amount *is* the true cluster total. "
        "The cluster-wide rate is then that total divided by the total production it is based on "
        "(total \\$/hr ÷ total tons/hr = \\$/ton).\n"
    )
    if calc_names:
        text += "\nCalculated in this run: " + "; ".join(calc_names).replace("$", "\\$") + ".\n"
    text += ("\nThe objective and constraints use these sums. They are fixed in cluster.py; "
             "change the target in the sidebar to re-solve.")
    st.markdown(text)
'''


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
        items = ", ".join(f"{q!r}: {fmt(path)}" for q, path in p["qtys"].items())
        lines.append(f"        'qtys': {{{items}}},")
        if p["bounds_override"]:
            lines.append(f"        'bounds_override': {({k: tuple(v) for k, v in p['bounds_override'].items()})!r},")
        lines.append("    },")
    return "\n".join(lines)


def fixed_literal(cfg):
    # the FIXED block: per plant, every input that is not a knob, with the value held fixed (median or typed value)
    lines = []
    for n, p in cfg["plants"].items():
        lines.append(f"    {n!r}: {{")
        for f, v in p["fixed"].items():
            lines.append(f"        {f!r}: {float(v)!r},")
        lines.append("    },")
    return "\n".join(lines)


# ---------- quantities: every target you track becomes a quantity ----------
def qty_name(col):
    # a column's quantity name: the text after the last ':' (the group prefix is dropped), unit kept
    return col.split(":")[-1].strip()

def qty_key(col):
    # the key that matches the same quantity across plants: its name + unit, lower case
    return re.sub(r"\s+", " ", qty_name(col)).lower()

def qty_label(col):
    # the quantity's display name: its name with the unit removed
    return re.sub(r"\s*\([^()]*\)", "", qty_name(col), count=1).strip()

def quantity_registry(cfg):
    # {key: {'label', 'unit', 'plants'}} for the tracked targets, across all plants
    reg = {}
    for n, p in cfg["plants"].items():
        for q, col in p["qty_cols"].items():
            e = reg.setdefault(q, {"label": qty_label(col), "unit": unit_of(col), "plants": []})
            e["plants"].append(n)
    return reg


def copy_support_files(root, out_dir, cfg):
    # a run saved in its own folder needs the plant CSVs and equation files, because the notebook and app read them
    if os.path.abspath(out_dir) == os.path.abspath(root):
        return
    for n, p in cfg["plants"].items():
        os.makedirs(os.path.join(out_dir, n), exist_ok=True)
        for rel_path in [p["csv"], *p["qtys"].values()]:
            shutil.copy(os.path.join(root, rel_path), os.path.join(out_dir, rel_path))


def write_outputs(root, out_dir, cfg, t_lo, t_hi, step):
    os.makedirs(out_dir, exist_ok=True)
    copy_support_files(root, out_dir, cfg)
    names = list(cfg["plants"])
    units, obj, cons = cfg["units"], cfg["objective"], cfg["constraints"]

    md = lambda s: s.replace("$", "\\$")          # a literal $ in a notebook markdown cell
    calc_q = []
    for q in cfg.get("calc_keys", []):
        if q in cfg["qtys"] and q not in calc_q:
            calc_q.append(q)
    calc_log = cfg.get("calc_log", [])
    calc_text = ("\n\n**Calculated columns** (built in cluster.py and saved in each plant's CSV):\n\n"
                 + "\n".join("- " + md(l) for l in calc_log)) if calc_log else ""

    common = dict(PLANT_LIST=", ".join(names),
                  T_MIN=repr(float(t_lo)), T_MAX=repr(float(t_hi)), STEP=repr(float(step)),
                  UNITS=repr(units), OBJECTIVE=repr(obj), CONSTRAINTS=repr(cons),
                  FIXED=fixed_literal(cfg),
                  OBJ_TEXT=md(objective_text(obj, units)),
                  CONS_TEXT=md("; ".join(constraint_text(c, units) for c in cons)),
                  CALC_TEXT=calc_text, CALC_QTYS=repr(calc_q),
                  KNOB_SHORT=repr(KNOB_SHORT), QTY_LABEL=repr(QTY_LABEL), HELPERS=HELPERS,
                  SOLVER=repr(SOLVER_NAME), SOLVER_OPTIONS=repr(SOLVER_OPTIONS),
                  SWEEP_N=SWEEP_POINTS, N_STARTS=N_STARTS)

    cells = [
        ("markdown", fill(NB_INTRO, **common)),
        ("code", NB_IMPORTS),
        ("code", fill(NB_CONFIG, PLANTS=plants_literal(cfg), **common)),
        ("code", NB_EQUATION),
        ("code", NB_LOAD),
        ("code", NB_MODEL),
        ("code", CORE),
        ("code", NB_SOLVE),
        ("code", NB_SWEEP),
        ("code", NB_EXCEL),
        ("code", NB_PLOT1),
        ("code", NB_PLOT2),
    ]

    # notebook
    import nbformat as nbf
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "markdown" else nbf.v4.new_code_cell(s) for k, s in cells]
    with open(os.path.join(out_dir, "cluster_opt.ipynb"), "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    # the same cells as a plain script (# %% cell markers)
    parts = []
    for kind, src in cells:
        if kind == "markdown":
            parts.append("# %% [markdown]\n" + "\n".join(("# " + l).rstrip() for l in src.split("\n")))
        else:
            parts.append("# %%\n" + src)
    with open(os.path.join(out_dir, "cluster_opt.py"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")

    # Streamlit app
    with open(os.path.join(out_dir, "cluster_app.py"), "w", encoding="utf-8") as f:
        f.write(fill(APP, PLANTS=plants_literal(cfg, app=True), CORE=CORE, **common))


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


def ask_choice(prompt, valid):
    while True:
        a = ask(prompt).lower()
        if a in valid:
            return a
        print(f"  type one of: {', '.join(valid)}")


def new_run_dir(root):
    # a new folder INSIDE the current one, named <folder>_2, <folder>_3 ...
    base = os.path.basename(root.rstrip(os.sep))
    k = 2
    while os.path.exists(os.path.join(root, f"{base}_{k}")):
        k += 1
    return os.path.join(root, f"{base}_{k}")


def collect_csvs():
    print("Drag your plant dataset CSVs here (one or several at a time).")
    print("Press Enter on an empty line when you are done.\n")
    paths = []
    while True:
        hint = ". Press Enter to proceed" if paths else ""
        raw = input(f"  CSV(s) [{len(paths)} added]{hint}: ").strip()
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


def ask_columns(prompt, parser, ncols, keep=None, echo=None, add_col=False):
    # keep: what Enter gives (None = Enter is not allowed); echo: what to print after '>' on Enter
    # add_col: when there is no 'keep', Enter returns ADD_COLUMN (go back and add a calculated column)
    p = prompt
    while True:
        s = ask(p)
        p = "> "
        if s == "":
            if keep is not None:
                if echo:
                    echo_enter(echo)
                return keep
            if add_col:
                echo_enter("[add another column]")
                return ADD_COLUMN
        try:
            return parser(s, ncols)
        except ValueError as e:
            print(f"  ERROR: {e}")


def find_eq(root, plant, base):
    # newest of {base}_poly_eq.json / {base}_linear_eq.json, as a '/' path relative to root
    found = []
    for kind in ("poly", "linear"):
        rel_path = f"{plant}/{base}_{kind}_eq.json"
        full = os.path.join(root, plant, f"{base}_{kind}_eq.json")
        if os.path.isfile(full):
            found.append((os.path.getmtime(full), rel_path))
    return max(found)[1] if found else None


def pick_numbers(prompt, upper, optional=False, allowed=None, menu=False, default=None, echo=None):
    # one or several numbers, like: 3   or   3,5   or   all   (kept in the order typed, no repeats)
    # optional: Enter gives an empty list | allowed: only these 0-based positions can be picked
    # default: what Enter gives (a list of 0-based positions) | menu: typing 'menu' raises GoMenu
    ok = set(range(upper)) if allowed is None else set(allowed)
    p = prompt
    while True:
        toks = ask(p, menu=menu).replace(",", " ").split()
        p = "> "
        if not toks and default is not None:
            if echo:
                echo_enter(echo)
            return list(default)
        if not toks and optional:
            return []
        if toks == ["all"]:
            return sorted(ok)
        if toks and all(t.isdigit() and int(t) - 1 in ok for t in toks):
            return list(dict.fromkeys(int(t) - 1 for t in toks))
        shown = ", ".join(str(i + 1) for i in sorted(ok))
        print(f"  type number(s) from: {shown}   (like: 3   or   3,5   or   all)")


def ask_float_pair(prompt, menu=False, echo=None):
    p = prompt
    while True:
        s = ask(p, menu=menu)
        p = "> "
        if s == "":
            if echo:
                echo_enter(echo)
            return None
        try:
            a, b = [float(x) for x in s.replace(",", " ").split()]
            return a, b
        except ValueError:
            print("  type two numbers, like: 70 99")


# =====================================================================
# CALCULATED COLUMNS: formulas typed with column letters, with unit algebra
# A formula like  O*F  is worked out row by row. Every column carries its unit (read from its name),
# units multiply and cancel the way they should, and you confirm the resulting unit before naming the column.
# Numbers can carry units too (multipliers / constants), e.g.  1 MWh / 1000 kWh   2000 lb / 1 ton   77.01 $/MWh
# =====================================================================
class FormulaError(Exception):
    pass

UNIT_ALIAS = {"tons": "ton", "tonne": "ton", "tonnes": "ton", "lbs": "lb", "hrs": "hr", "hour": "hr", "hours": "hr"}
UNIT_EXPAND = {"MWh": {"MW": 1.0, "hr": 1.0}, "kWh": {"kW": 1.0, "hr": 1.0}}   # so $/MWh x MW cancels to $/hr
FUNCS = {"sqrt", "abs", "ln", "log10", "exp", "frac", "sum", "mean", "min", "max"}

OPS_HELP = """
Operations you can use (type the column letters, e.g.  B*D   or   sqrt(F)   or   (B*D)/1000 ):
  +  -  *  /             add, subtract, multiply, divide   (add / subtract need the same unit)
  ^                      power, with a plain number, e.g. F^2   (sqrt(F) is F^0.5)
  ( )                    brackets
  sqrt(x)  abs(x)        square root, absolute value
  ln(x) log10(x) exp(x)  logs and e^x   (x must be unitless, e.g. F/G with the same unit)
  sum(A,B,C)  mean(A,B,C)  min(A,B)  max(A,B)   row by row across columns (same unit)
  frac(A)                a % column -> plain fraction (divides by 100 and drops the %)
  plain numbers          e.g. *8760 hours per year, /1000   (a number added to a column takes that column's unit)
  numbers with units     multipliers and constants can carry units, e.g.  1 MWh / 1000 kWh   2000 lb / 1 ton   77.01 $/MWh
                         ("1000 kWh", "1000 (kWh)" and "(1000 kWh)" all work; the units cancel with the columns' units)
"""


def u_clean(u):
    return {k: v for k, v in u.items() if abs(v) > 1e-9}

def u_add(a, b, sign=1.0):
    r = dict(a)
    for k, v in b.items():
        r[k] = r.get(k, 0.0) + sign * v
    return u_clean(r)

def u_scale(a, p):
    return u_clean({k: v * p for k, v in a.items()})

def same_unit(a, b):
    return not u_add(a, b, -1.0)

def parse_unit(s):
    # 'tons/hr' -> {'ton': 1, 'hr': -1};  '$/MWh' -> {'$': 1, 'MW': -1, 'hr': -1};  '% MWg' -> {'%': 1, 'MWg': 1}
    u = {}
    for i, part in enumerate(s.split("/")):
        sign = 1.0 if i == 0 else -1.0
        for tok in re.split(r"[\s*·]+", part.strip()):
            m = re.match(r"^(.*?)(?:\^(-?\d+(?:\.\d+)?))?$", tok)
            base, power = m.group(1), float(m.group(2) or 1.0)
            if base in ("", "1"):
                continue
            base = UNIT_ALIAS.get(base, base)
            for t, e in UNIT_EXPAND.get(base, {base: 1.0}).items():
                u[t] = u.get(t, 0.0) + sign * power * e
    return u_clean(u)

def compact_unit(u):
    # MW and hr together read better as MWh (same for kW)
    u = dict(u)
    for base, comb in (("MW", "MWh"), ("kW", "kWh")):
        if base in u and "hr" in u and abs(u[base] - u["hr"]) < 1e-9:
            e = u.pop(base)
            u.pop("hr")
            u[comb] = e
    return u

def unit_text(u):
    u = compact_unit(u)
    def one(t, e):
        e = abs(e)
        return t if abs(e - 1) < 1e-9 else f"{t}^{e:g}"
    num = [one(t, e) for t, e in u.items() if e > 0]
    den = [one(t, e) for t, e in u.items() if e < 0]
    if not num and not den:
        return ""
    s = "·".join(num) if num else "1"
    if len(den) == 1:
        s += "/" + den[0]
    elif den:
        s += "/(" + "·".join(den) + ")"
    return s


class Quant:
    # a column's values (or a plain number) together with its unit; num is set when it is a plain number
    def __init__(self, val, unit=None, num=None):
        self.val, self.unit, self.num = val, u_clean(unit or {}), num


def q_addsub(a, b, op):
    sign = 1.0 if op == "+" else -1.0
    if a.num is not None and b.num is not None:
        unit = {}
    elif a.num is not None:
        unit = b.unit                       # a plain number takes the other side's unit
    elif b.num is not None:
        unit = a.unit
    elif same_unit(a.unit, b.unit):
        unit = a.unit
    else:
        raise FormulaError(f"cannot {'add' if sign > 0 else 'subtract'} "
                           f"{unit_text(a.unit) or 'unitless'} and {unit_text(b.unit) or 'unitless'}: the units differ")
    num = a.num + sign * b.num if (a.num is not None and b.num is not None) else None
    return Quant(a.val + sign * b.val, unit, num)

def q_muldiv(a, b, op):
    both = a.num is not None and b.num is not None
    if op == "*":
        return Quant(a.val * b.val, u_add(a.unit, b.unit), a.num * b.num if both else None)
    if both and b.num == 0:
        raise FormulaError("division by zero")
    return Quant(a.val / b.val, u_add(a.unit, b.unit, -1.0), a.num / b.num if both else None)

def q_pow(a, b):
    if b.num is None or b.unit:
        raise FormulaError("the power (after ^) must be a plain number, like 2 or 0.5")
    p = b.num
    return Quant(np.power(a.val, p), u_scale(a.unit, p), float(np.power(a.num, p)) if a.num is not None else None)

def _q_func(name, args):
    if name in ("sum", "mean", "min", "max"):
        need = 2 if name in ("min", "max") else 1
        if len(args) < need:
            raise FormulaError(f"{name}() needs at least {need} value(s)")
        for x in args[1:]:
            if not same_unit(args[0].unit, x.unit):
                raise FormulaError(f"{name}() needs the same unit for every value, but got "
                                   f"{unit_text(args[0].unit) or 'unitless'} and {unit_text(x.unit) or 'unitless'}")
        stack = np.stack(np.broadcast_arrays(*[np.asarray(x.val, dtype=float) for x in args]))
        out = {"sum": stack.sum(axis=0), "mean": stack.mean(axis=0),
               "min": stack.min(axis=0), "max": stack.max(axis=0)}[name]
        return Quant(out, args[0].unit)
    if len(args) != 1:
        raise FormulaError(f"{name}() takes exactly one value")
    a = args[0]
    if name == "sqrt":
        return Quant(np.sqrt(a.val), u_scale(a.unit, 0.5))
    if name == "abs":
        return Quant(np.abs(a.val), a.unit)
    if name == "frac":
        e = a.unit.get("%", 0.0)
        if not e:
            raise FormulaError("frac() needs a column with a % unit")
        return Quant(a.val / 100.0 ** e, {k: v for k, v in a.unit.items() if k != "%"})
    if a.unit:
        raise FormulaError(f"{name}() needs a unitless value, but got {unit_text(a.unit)}. "
                           "Divide by a column with the same unit first.")
    return Quant({"ln": np.log, "log10": np.log10, "exp": np.exp}[name](a.val), {})

def q_func(name, args):
    r = _q_func(name, args)
    if all(a.num is not None for a in args):
        r.num = float(r.val)
    return r


class Formula:
    # reads a formula such as  B*D/1000  and works it out with units. lookup(letter) gives a column's Quant.
    # letters = the valid column letters (so a word after a number counts as a unit only if it is not a column letter)
    TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|([A-Za-z]+)|(\*\*|[-+*/^(),]))")
    UNIT_PAREN = re.compile(r"\s*\(\s*([^()]+?)\s*\)")
    UNIT_WORD = re.compile(r"\s*([A-Za-z$°%][A-Za-z0-9$°%]*(?:\^-?\d+)?)")
    UNIT_NEXT = re.compile(r"\s*/\s*([A-Za-z$°%][A-Za-z0-9$°%]*(?:\^-?\d+)?)")

    def __init__(self, text, lookup, letters=None):
        self.lookup, self.used, self.toks, self.i = lookup, [], [], 0
        self.letters = {x.upper() for x in (letters or [])}      # the valid column letters
        text = text.replace("×", "*").replace("÷", "/")
        pos = 0
        while pos < len(text):
            if text[pos:].strip() == "":
                break
            m = self.TOKEN.match(text, pos)
            if not m:
                raise FormulaError(f"unexpected character '{text[pos:].strip()[0]}'")
            pos = m.end()
            if m.group(1):
                self.toks.append(("num", m.group(1)))
                found = self._read_unit(text, pos)               # a unit right after the number?
                if found:
                    self.toks.append(("unit", found[0]))
                    pos = found[1]
            elif m.group(2):
                self.toks.append(("id", m.group(2)))
            else:
                self.toks.append(("op", "^" if m.group(3) == "**" else m.group(3)))

    def _word_ok(self, w):
        # a unit word is any word that is not a column letter
        return re.sub(r"\^.*", "", w).upper() not in self.letters

    def _read_unit(self, text, pos):
        # reads  (kWh)  or  kWh  or  lb/ton  straight after a number; returns (unit text, end position) or None
        m = self.UNIT_PAREN.match(text, pos)
        if m and re.fullmatch(r"[A-Za-z0-9$°%^\-/·*\s]+", m.group(1)):
            words = re.findall(r"[A-Za-z$°%][A-Za-z0-9$°%]*", m.group(1))
            if words and all(w.upper() not in self.letters for w in words):
                return m.group(1).strip(), m.end()
        m = self.UNIT_WORD.match(text, pos)
        if not m or not self._word_ok(m.group(1)):
            return None
        unit, end = m.group(1), m.end()
        while True:
            m = self.UNIT_NEXT.match(text, end)
            if not m or not self._word_ok(m.group(1)):
                break
            unit += "/" + m.group(1)
            end = m.end()
        return unit, end

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def _take(self):
        t = self._peek()
        self.i += 1
        return t

    def _is(self, *ops):
        k, t = self._peek()
        return k == "op" and t in ops

    def _expect(self, op):
        if not self._is(op):
            k, t = self._peek()
            raise FormulaError(f"expected '{op}'" + (f" but found '{t}'" if k else " before the end"))
        self.i += 1

    def run(self):
        with np.errstate(all="ignore"):
            q = self._expr()
            if self.i < len(self.toks):
                raise FormulaError(f"unexpected '{self.toks[self.i][1]}' (is a * missing between two parts?)")
            if not self.used:
                raise FormulaError("the calculation does not use any column")
            val = np.asarray(q.val, dtype=float)
        if not np.all(np.isfinite(val)):
            raise FormulaError("the result has blank or invalid values "
                               "(a blank cell, a division by zero, or a root/log of a negative?)")
        return Quant(val, q.unit)

    def _expr(self):
        a = self._term()
        while self._is("+", "-"):
            op = self._take()[1]
            a = q_addsub(a, self._term(), op)
        return a

    def _term(self):
        a = self._unary()
        while self._is("*", "/"):
            op = self._take()[1]
            a = q_muldiv(a, self._unary(), op)
        return a

    def _unary(self):
        if self._is("-"):
            self.i += 1
            a = self._unary()
            return Quant(-a.val, a.unit, -a.num if a.num is not None else None)
        if self._is("+"):
            self.i += 1
            return self._unary()
        return self._power()

    def _power(self):
        a = self._atom()
        if self._is("^"):
            self.i += 1
            return q_pow(a, self._unary())
        return a

    def _atom(self):
        k, t = self._take()
        if k == "num":
            x = float(t)
            if self._peek()[0] == "unit":                        # a number with a unit, like 1000 kWh
                return Quant(x, parse_unit(self._take()[1]))
            return Quant(x, {}, x)
        if k == "op" and t == "(":
            q = self._expr()
            self._expect(")")
            return q
        if k == "id":
            if self._is("("):
                name = t.lower()
                if name not in FUNCS:
                    raise FormulaError(f"unknown function '{t}' (see the list above)")
                self.i += 1
                args = [self._expr()]
                while self._is(","):
                    self.i += 1
                    args.append(self._expr())
                self._expect(")")
                return q_func(name, args)
            letter = t.upper()
            q = self.lookup(letter)
            if letter not in self.used:
                self.used.append(letter)
            return q
        raise FormulaError("the calculation ends too early" if k is None else f"unexpected '{t}'")


def formula_display(text, names):
    # the formula with each column letter replaced by that column's name, for printing and the notebook
    toks = Formula(text, None, names).toks
    out = []
    for j, (k, t) in enumerate(toks):
        nxt = toks[j + 1] if j + 1 < len(toks) else (None, None)
        if k == "unit":
            continue
        if k == "num" and nxt[0] == "unit":
            out.append(f"({t} {nxt[1]})")
        elif k == "id" and nxt == ("op", "("):
            out.append(t.lower())
        elif k == "id":
            out.append(names[t.upper()])
        elif k == "op" and t in ("+", "-", "*", "/"):
            out.append(f" {'×' if t == '*' else '÷' if t == '/' else t} ")
        elif k == "op" and t == ",":
            out.append(", ")
        else:
            out.append(t)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def letter_of(i):
    # 0 -> A, 25 -> Z, 26 -> AA ...
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s

def show_letters(cols, roles=None):
    # roles: {column: text} shown after the name, e.g. '[input]' or '(calculated, new)'
    for i, c in enumerate(cols):
        tag = f"   {roles[c]}" if roles and roles.get(c) else ""
        print(f"  {letter_of(i)}: {c}{tag}")

def column_quant(frame, col):
    vals = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
    return Quant(vals, parse_unit(unit_of(col)))


def ask_new_name(frame, unit):
    # returns the new column's name, or None when you type done
    existing = {short_target_name(c) for c in frame.columns}
    p = prompt_block("\nName for the new column?", "If you leave out the unit in brackets, it is added for you",
                     "Type 'done' to cancel this column")
    while True:
        name = ask(p)
        p = "> "
        if name.lower() == "done":
            return None
        if not name:
            print("  type a name.")
            continue
        if ":" in name:
            print("  please do not use ':' in the name.")
            continue
        if name in frame.columns or not short_target_name(name) or short_target_name(name) in existing:
            print("  that name is the same as, or too close to, an existing column. Pick another.")
            continue
        ut = unit_text(unit)
        if not unit_of(name):
            if ut:
                name = f"{name} ({ut})"
        elif not same_unit(parse_unit(unit_of(name)), unit):
            print(f"  note: you typed ({unit_of(name)}) but the math gave ({ut or 'no unit'}). Keeping what you typed.")
        return name


def calc_one(n, frame):
    # one new calculated column: formula -> unit check -> name. Adds the column to frame and returns the step.
    cols = list(frame.columns)
    lmap = {letter_of(i): c for i, c in enumerate(cols)}
    last = letter_of(len(cols) - 1)

    def lookup(L):
        if L not in lmap:
            raise FormulaError(f"'{L}' is not a column letter (the letters go from A to {last})")
        return column_quant(frame, lmap[L])

    print(OPS_HELP)
    p = prompt_block("Calculation, using the letters above?", "Like: B*D", "Type 'done' to go back to the columns list")
    while True:
        text = ask(p)
        p = "> "
        if text.lower() == "done":
            print("  OK, no column added.")
            return None
        if not text:
            print("  type a calculation.")
            continue
        try:
            f = Formula(text, lookup, lmap)
            q = f.run()
        except FormulaError as e:
            print(f"  ERROR: {e}")
            continue
        refs = {L: lmap[L] for L in f.used}
        disp = formula_display(text, refs)
        ut = unit_text(q.unit)
        print(f"\n  {disp}")
        print(f"  Unit from the math: {ut if ut else '(none, the units cancel completely)'}")
        if not yes_no("  Is this the unit you intend?"):
            print("  OK, enter the calculation again.")
            continue
        name = ask_new_name(frame, q.unit)
        if name is None:
            print("  OK, no column added.")
            return None
        frame[name] = q.val
        print(f"  added: {name}")
        return {"text": text, "refs": refs, "name": name, "disp": disp, "udict": q.unit}


def replay_steps(n, frame, steps):
    # repeat calculations typed for another plant, in the order given. The formulas are matched by COLUMN NAME,
    # not by letter, because the same letter can be a different column in another plant's file.
    # A column is found by its exact name first, then by the name after the ':' (qty_key), so
    # 'Cost of CO2 Captured ($/ton)' matches 'Costs of CO2 Avoided & Captured: Cost of CO2 Captured ($/ton)'.
    # A calculation that cannot be repeated is skipped (with the reason); the others are still applied.
    new, done = frame.copy(), []
    print(f"\n  Applying to {n}:")
    for step in steps:
        actual, missing = {}, []
        for L, c in step["refs"].items():
            if c in new.columns:
                actual[L] = c
                continue
            hits = [x for x in new.columns if qty_key(x) == qty_key(c)]
            if len(hits) == 1:
                actual[L] = hits[0]
            else:
                missing.append(c)
        if missing:
            print(f"      {step['name']}   cannot repeat (no column '{missing[0]}')")
            continue
        if step["name"] in new.columns:
            print(f"      {step['name']}   cannot repeat ({n} already has a column with this name)")
            continue

        def lookup(L, refs=actual, fr=new):
            if L not in refs:
                raise FormulaError(f"'{L}' is not available")
            return column_quant(fr, refs[L])

        try:
            q = Formula(step["text"], lookup, actual).run()
        except FormulaError as e:
            print(f"      {step['name']}   cannot repeat ({e})")
            continue
        new[step["name"]] = q.val
        disp = formula_display(step["text"], actual)
        note = "" if same_unit(q.unit, step["udict"]) else \
            f"   (note: here the unit is {unit_text(q.unit) or 'unitless'}, before it was {unit_text(step['udict']) or 'unitless'})"
        print(f"      {step['name']}  =  {disp}   unit: {unit_text(q.unit) or 'none'}{note}")
        done.append(dict(step, udict=q.unit, refs=actual, disp=disp))
    if not done:
        print("  nothing could be repeated.")
        return None
    if yes_no(f"  Is this right for {n}?"):
        return new, done
    print("  OK, enter them yourself.")
    return None


def resolve_ref(c, cols):
    # the column of a plant that a calculation's column stands for: the exact name, else the name after the ':'
    if c in cols:
        return c
    hits = [x for x in cols if qty_key(x) == qty_key(c)]
    return hits[0] if len(hits) == 1 else None


def offer_repeat(n, frame, recipes, names):
    # one list of the calculations typed for the OTHER plants. The same calculation in several plants is listed once,
    # with the plants that have it. Calculations that n already has, or cannot build, are left out.
    others = {p: recipes[p] for p in names if p != n and recipes.get(p)}
    if not others:
        return None
    # columns a calculation can use here: this plant's columns, plus calculated ones that could be added before it
    avail = list(frame.columns) + [s["name"] for ss in others.values() for s in ss]
    groups, hidden = {}, []
    for p, steps in others.items():
        for s in steps:
            actual = {L: resolve_ref(c, avail) for L, c in s["refs"].items()}
            if None in actual.values() or s["name"] in frame.columns:
                hidden.append(s["name"])
                continue
            g = groups.setdefault((s["name"], formula_display(s["text"], actual)), {"step": s, "plants": []})
            if p not in g["plants"]:
                g["plants"].append(p)
    hidden = [h for h in dict.fromkeys(hidden) if h not in {k[0] for k in groups}]
    entries = list(groups.items())
    if not entries:
        if hidden:
            print(f"\nNo calculation from the other plants can be repeated in {n} ({n} already has it, or lacks a column it needs): "
                  + ", ".join(hidden))
        return None

    print("\nCalculated columns already entered in other plants:")
    for i, ((name, disp), g) in enumerate(entries, 1):
        print(f"  {i}: {name}   =  {disp}")
        print(f"       {'same in' if len(g['plants']) > 1 else 'entered in'}: {', '.join(g['plants'])}")
    if hidden:
        print(f"\n  Not listed ({n} already has it, or lacks a column it needs): " + ", ".join(hidden))

    p = prompt_block(f"\nWhich to repeat in {n}?", "1,2,3... or type 'all' to repeat everything",
                     "Press 'Enter' to repeat none and write your own calculation")
    while True:
        s = ask(p).lower()
        p = "> "
        if s == "":
            echo_enter("[none, write my own]")
            return None
        if s == "all":
            picks = list(range(len(entries)))
            echo_enter("all [" + ", ".join(str(i + 1) for i in picks) + "]")
            break
        toks = s.replace(",", " ").split()
        if toks and all(t.isdigit() and 1 <= int(t) <= len(entries) for t in toks):
            picks = sorted({int(t) - 1 for t in toks})          # in list order, so a calculation comes after the ones it uses
            break
        print(f"  type number(s) from 1 to {len(entries)}, or all, or press Enter for none.")
    return replay_steps(n, frame, [entries[i][1]["step"] for i in picks])


# =====================================================================
# objective + constraints  (menu = go back to the plant stages; it clears this section)
# =====================================================================
MENU_LINE = "Type 'menu' (this clears this section)"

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


def ask_objective_and_constraints(cfg, units, bands):
    # the quantities offered are exactly the targets you chose to track
    # bands: {quantity: (lowest, highest)} worked out once per Pyomo layer, so asking again is instant
    qtys = list(cfg["qtys"])
    calc = set(cfg.get("calc_keys", []))

    print("\n=== QUANTITIES (used by the objective and the constraints) ===")
    print("Note: every total is the sum of the plants that have that quantity. That is the true cluster figure")
    print("for amounts (tons/hr, MW, $/hr), but for rates (lbs/kWh, $/ton, $/MWh) it is only the plants' rates")
    print("added together, unless the quantity is a calculated amount you built (rate x production, such as")
    print("$/ton x tons/hr = $/hr).")
    print("The objective and the constraints use these sums.")
    print("Reachable = the lowest and highest value that sum can take across the knobs.\n")
    for i, q in enumerate(qtys, 1):
        lo, hi = bands[q]
        tag = "   [calculated]" if q in calc else ""
        print(f"  {i}: {qty_text(q, units)}{tag}   reachable sum: {fmt_num(lo)} to {fmt_num(hi)}")

    print("\n=== OBJECTIVE ===")
    ex = min(2, len(qtys))
    p = prompt_block("Which objective (min or max, then the quantity number)?",
                     f"Like: min {ex}   ({objective_text({'sense': 'min', 'qty': qtys[ex - 1]}, units)})", MENU_LINE)
    while True:
        parsed = parse_objective(ask(p, menu=True), len(qtys))
        p = "> "
        if parsed:
            break
        print(f"  type it like:  min {ex}   or   max 1")
    objective = {"sense": parsed[0], "qty": qtys[parsed[1]]}
    print("  objective: " + objective_text(objective, units))

    print("\n=== CONSTRAINTS ===")
    lo0, hi0 = bands[qtys[0]]
    mid = (lo0 + hi0) / 2
    example = f"{mid:.0f}" if abs(mid) >= 100 else f"{mid:.3g}"
    print("Type each constraint as: number symbol value   (symbol is ==, >= or <=)")
    print(f"  e.g.  1 >= {example}   means   {sum_text(qtys[0], units)} >= {example}")
    print("Keep each value inside its reachable range above. Two constraints together can still conflict.")
    print("The FIRST constraint is the target that gets swept; the others stay fixed.")
    constraints = []
    retry = False
    while True:
        p = "> " if retry else prompt_block(f"\nConstraint {len(constraints) + 1} (number symbol value)?",
                                             f"Like: 1 >= {example}   ({sum_text(qtys[0], units)} >= {example})",
                                             "Press 'Enter' to finish" if constraints else "", MENU_LINE)
        retry = True
        s = ask(p, menu=True)
        if s == "":
            if constraints:
                echo_enter(f"[done, {len(constraints)} constraint{'s' if len(constraints) > 1 else ''}]")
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
            print(f"  not reachable: the {sum_text(q, units)} only ranges from {fmt_num(lo)} to {fmt_num(hi)} "
                  f"across the knobs, so '{op} {val:,.2f}' can never be met. Try a value inside that range.")
            continue
        constraints.append({"qty": q, "op": op, "value": val})
        retry = False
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
    # lowest and highest value the knobs can give for the SUM of one quantity over the plants that have it
    lo = hi = 0.0
    for n, p in cfg["plants"].items():
        if q not in p["qtys"]:
            continue
        eq = json.load(open(os.path.join(root, p["qtys"][q])))
        vals = [eq_eval(eq, {**p["fixed"], **pt}) for pt in knob_points(p)]
        lo += min(vals)
        hi += max(vals)
    return lo, hi


def smoke_test(out_dir):
    # run the generated script end to end, without opening plot windows
    print("\nSmoke test: running cluster_opt.py once (no plot windows) ...")
    env = dict(os.environ, MPLBACKEND="Agg")
    try:
        r = subprocess.run([sys.executable, "cluster_opt.py"], cwd=out_dir, env=env,
                           capture_output=True, text=True, timeout=1800)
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


# =====================================================================
# SESSION STATE + PLANT STAGES (columns, inputs/targets, training, knobs) and the MENU that jumps between them
# st = one dict that holds everything typed so far; every stage reads and writes it.
#   knob_state[plant]: 'todo' (not reached) | 'progress' (left with menu) | 'redo' (cleared, needs redo) | 'done'
# =====================================================================
def role_map(st, n, cols, new=()):
    # {column: '[input]' / '[target]' / '(calculated)' / '(calculated, new)'} for the column lists
    ins, tgs = st["plant_inputs"].get(n, []), st["plant_targets"].get(n, [])
    calc = {s["name"] for s in st["recipes"][n]}
    out = {}
    for c in cols:
        tags = []
        if c in ins:
            tags.append("[input]")
        elif c in tgs:
            tags.append("[target]")
        if c in calc:
            tags.append("(calculated, new)" if c in new else "(calculated)")
        out[c] = " ".join(tags)
    return out


def ask_add_column(another):
    # Enter = add a calculated column (the operations list and the calculation prompt follow), 'done' = move on
    p = prompt_block("\nAdd another calculated column?" if another else "\nAdd a calculated column to this list?",
                     "Press 'Enter' to add another one" if another else "Press 'Enter' to add one",
                     "Type 'done' to move on")
    while True:
        a = ask(p).lower()
        p = "> "
        if a == "":
            echo_enter("[add a calculated column]")
            return True
        if a in ("done", "d", "n", "no"):
            return False
        print("  press Enter to add a calculated column, or type done to move on.")


def columns_stage(st, n, first):
    # calculated columns for one plant: repeat calculations of other plants (you pick), then add new ones.
    # returns the set of new column names
    frame = st["frames"][n]
    before = set(frame.columns)
    while True:
        new = set(frame.columns) - before
        print(f"\n{n} columns:")
        show_letters(list(frame.columns), role_map(st, n, frame.columns, new))
        if not ask_add_column(bool(new)):
            break
        # every time you press Enter to add a column, the calculations of the other plants are offered first;
        # if you pick none of them, you type your own
        copied = offer_repeat(n, frame, st["recipes"], st["names"])
        if copied:                                       # repeated ones are added: show the updated list first
            frame, steps = copied
            st["recipes"][n] += steps
            continue
        step = calc_one(n, frame)
        if step:
            st["recipes"][n].append(step)
    st["frames"][n] = frame
    new = [c for c in frame.columns if c not in before]
    folder = os.path.join(st["root"], n)
    os.makedirs(folder, exist_ok=True)
    st["plant_csv"][n] = os.path.join(folder, os.path.basename(st["src"][n]))
    if first or new:
        # the plant's CSV (with any new columns) is saved in the plant's folder; the original is left alone
        frame.to_csv(st["plant_csv"][n], index=False)
        if new:
            print(f"\nSaved {n}'s CSV with the new column(s) in {n}/{os.path.basename(st['src'][n])}  (your original file is untouched).")
    return set(new)


def eq_base(n, t):
    return f"{n}_{short_target_name(t)}"


def sig_path(st, n, t):
    return os.path.join(st["root"], n, f"{eq_base(n, t)}_sig.json")


def signature(st, n, t):
    # what an equation was trained on: the inputs, the target and a hash of the data in those columns
    cols = sorted(st["plant_inputs"][n])
    data = np.ascontiguousarray(st["frames"][n][cols + [t]].to_numpy(dtype=float))
    return {"inputs": cols, "target": t, "hash": hashlib.md5(data.tobytes()).hexdigest()}


def needs_training(st, n, t):
    # True when there is no equation yet, or it was trained on other inputs / another target / other data
    if not find_eq(st["root"], n, eq_base(n, t)):
        return True
    try:
        with open(sig_path(st, n, t)) as f:
            return json.load(f) != signature(st, n, t)
    except (OSError, ValueError):
        return True


def train_targets(st, n, targets):
    if not targets:
        return
    folder = os.path.join(st["root"], n)
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)
    try:
        for t in targets:
            base = eq_base(n, t)
            for kind in ("poly", "linear"):                  # drop the old equation so it can never be picked up by mistake
                old = f"{base}_{kind}_eq.json"
                if os.path.isfile(old):
                    os.remove(old)
            print(f"\n########## {n}: {t} ##########")
            run_surrogates(st["plant_csv"][n], st["plant_inputs"][n], t)
            with open(sig_path(st, n, t), "w") as f:
                json.dump(signature(st, n, t), f, indent=2)
    finally:
        os.chdir(st["root"])


def train_plant(st, n):
    todo = [t for t in st["plant_targets"][n] if needs_training(st, n, t)]
    for t in st["plant_targets"][n]:
        if t not in todo:
            print(f"\n[{n}] {t}: equation already exists for these inputs and data, skipping training.")
    train_targets(st, n, todo)


def inputs_stage(st, n, first, new=()):
    # inputs and targets of one plant. first=True: the first time (Enter = go back and add a calculated column).
    # Later: Enter keeps the current choice. A change retrains what is affected and clears the plant's knobs.
    added_new = set(new)
    while True:                                           # outer: restarts after you go back to add a column
        cols = list(st["frames"][n].columns)
        old_in, old_tg = st["plant_inputs"].get(n), st["plant_targets"].get(n)
        roles = role_map(st, n, cols, added_new)
        print(f"\n{n} columns:" if not first else f"\n{n}: pick the inputs and targets by number")
        for i, c in enumerate(cols, 1):
            print(f"  {i:>2}: {c}" + (f"   {roles[c]}" if roles[c] else ""))
        keep_in = keep_tg = None
        if not first:
            keep_in = [cols.index(c) for c in old_in]
            keep_tg = [cols.index(c) for c in old_tg]
            print(f"\n{n} inputs now: " + ",".join(str(i + 1) for i in keep_in))
            print(f"{n} targets now: " + "".join(f"[{i + 1}]" for i in keep_tg))
        go_add = False
        while True:
            if first:
                in_idx = ask_columns(prompt_block(f"\n{n} inputs", "1,2,3... or press 'Enter' to add another column"),
                                     parse_columns, len(cols), add_col=True)
                if in_idx is ADD_COLUMN:
                    go_add = True
                    break
                tg_idx = ask_columns(prompt_block(f"\n{n} targets, each wrapped in [] (like [6][7][8])",
                                                  "[6][7]... or press 'Enter' to add another column"),
                                     parse_targets, len(cols), add_col=True)
                if tg_idx is ADD_COLUMN:
                    go_add = True
                    break
            else:
                in_idx = ask_columns(prompt_block(f"\n{n} inputs (1,2,3...)?", "Press 'Enter' to keep the current inputs"),
                                     parse_columns, len(cols), keep=keep_in,
                                     echo="[existing inputs " + ", ".join(str(i + 1) for i in keep_in) + "]")
                tg_idx = ask_columns(prompt_block(f"\n{n} targets, each wrapped in [] (like [6][7][8])?",
                                                  "Press 'Enter' to keep the current targets"),
                                     parse_targets, len(cols), keep=keep_tg,
                                     echo="[existing targets " + ", ".join(str(i + 1) for i in keep_tg) + "]")
            if not in_idx:
                print("  ERROR: pick at least one input. Try again.")
                continue
            overlap = set(in_idx) & set(tg_idx)
            if overlap:
                print(f"  ERROR: column(s) {sorted(i + 1 for i in overlap)} are both an input and a target. Try again.")
                continue
            break
        if go_add:                                        # Enter at inputs/targets: go add more calculated columns
            before_cols = set(st["frames"][n].columns)
            columns_stage(st, n, first=False)
            added_new |= set(st["frames"][n].columns) - before_cols
            continue
        break
    new_in = [cols[i] for i in dict.fromkeys(in_idx)]
    new_tg = [cols[i] for i in dict.fromkeys(tg_idx)]
    st["plant_inputs"][n], st["plant_targets"][n] = new_in, new_tg
    if first:
        return

    num = lambda cs: ", ".join(str(cols.index(c) + 1) for c in cs)
    lines = []
    for label, a, b in (("input added", new_in, old_in), ("input dropped", old_in, new_in),
                        ("target added", new_tg, old_tg), ("target dropped", old_tg, new_tg)):
        diff = [c for c in a if c not in b]
        if diff:
            lines.append(f"  {label}: {num(diff)}")
    changed = set(new_in) != set(old_in) or set(new_tg) != set(old_tg)
    to_train = [t for t in new_tg if needs_training(st, n, t)]
    if lines or to_train:
        print(f"\nChanges for {n}:")
        for l in lines:
            print(l)
        if to_train:
            print(f"  retraining: {num(to_train)}")
    if changed:
        # the old knob answers may not match any more: clear them
        if st["knob_state"][n] != "todo":
            print(f"  {n} knobs/fixed/bounds cleared")
            st["knob_state"][n] = "redo"
        st["plant_cfg"].pop(n, None)
        st["old_knobs"][n] = []
        st["old_tracked"][n] = []
        st["cache"] = None
    train_targets(st, n, to_train)


def knobs_stage(st, n):
    # knobs, tracked targets, fixed values and bounds of one plant. 'menu' can be typed at every prompt
    # (the answers of this stage are then dropped and the stage starts again later).
    root = st["root"]
    cols = list(st["frames"][n].columns)
    ins, tgs = st["plant_inputs"][n], st["plant_targets"][n]
    old_cfg = st["plant_cfg"].pop(n, None)
    if old_cfg:
        st["old_knobs"][n] = list(old_cfg["knobs"])
        st["old_tracked"][n] = list(old_cfg["qty_cols"].values())
    st["cache"] = None
    st["knob_state"][n] = "redo" if st["knob_state"][n] in ("done", "redo") else "progress"
    old = [k for k in st["old_knobs"].get(n, []) if k in ins]
    old_tr = [c for c in st["old_tracked"].get(n, []) if c in tgs]
    in_pos = [cols.index(c) for c in ins]
    tg_pos = [cols.index(c) for c in tgs]
    frame = st["frames"][n]

    while True:
        print(f"\n---------------- {n} ----------------")
        print("Inputs:")
        for i in in_pos:
            print(f"  {i + 1:>2}: {cols[i]}" + ("   [knob] (old)" if cols[i] in old else ""))
        if old:
            prompt = prompt_block("\nWhich input numbers are the new KNOBS?",
                                  "1,2,3... or type 'all' to make all inputs knobs",
                                  "Press 'Enter' to use the existing knobs", "Type 'menu'")
        else:
            prompt = prompt_block("\nWhich input numbers are the KNOBS?",
                                  "1,2,3... or type 'all' to make all inputs knobs", "Type 'menu'")
        old_pos = [cols.index(k) for k in old]
        knob_idx = pick_numbers(prompt, len(cols), allowed=in_pos, menu=True,
                                default=old_pos if old else None,
                                echo="[existing knobs " + ", ".join(str(i + 1) for i in old_pos) + "]")
        knobs = [cols[i] for i in knob_idx]

        # every target can be tracked: it becomes a quantity you can report,
        # minimise, maximise or constrain, matched across plants by name and unit
        print("\nTargets the optimiser can track (reported, and usable as the objective or a constraint):")
        for i in tg_pos:
            print(f"  {i + 1:>2}: {cols[i]}" + ("   [tracked] (old)" if cols[i] in old_tr else ""))
        tprompt = prompt_block("\nWhich targets to track?", "1,2,3... or type 'all' to track all targets",
                               "Press 'Enter' to use the existing tracked targets" if old_tr else "", "Type 'menu'")
        old_tr_pos = [cols.index(c) for c in old_tr]
        track_idx = pick_numbers(tprompt, len(cols), allowed=tg_pos, menu=True,
                                 default=old_tr_pos if old_tr else None,
                                 echo="[existing tracked targets " + ", ".join(str(i + 1) for i in old_tr_pos) + "]")

        qtys, qty_cols = {}, {}
        for i in track_idx:
            col = cols[i]
            q = qty_key(col)
            if q in qtys:
                print(f"  WARNING: '{col}' has the same quantity name as '{qty_cols[q]}', so it was skipped.")
                continue
            rel_path = find_eq(root, n, eq_base(n, col))
            if rel_path is None:
                sys.exit(f"ERROR: no *_eq.json for {n} / {col}.")
            qtys[q] = rel_path
            qty_cols[q] = col

        print("\nEquation files read:")
        for rel_path in qtys.values():
            print(f"  {rel_path}")

        fixed = {}
        print()
        for f in ins:
            if f in knobs:
                continue
            med = float(frame[f].median())
            p = prompt_block(f"Fixed value for '{f}'  [median {med:.4g}]",
                             "Press 'Enter' to use the median, or type a number", "Type 'menu'")
            while True:
                s = ask(p, menu=True)
                if s == "":
                    echo_enter(f"[median {med:.4g}]")
                try:
                    fixed[f] = float(s) if s else med
                    break
                except ValueError:
                    print("  type a number, or press Enter for the median.")
                    p = "> "

        bounds, bounds_override = {}, {}
        for k in knobs:
            lo_b, hi_b = float(frame[k].min()), float(frame[k].max())
            ov = ask_float_pair(prompt_block(f"\nBounds for '{k}' from the {n} dataset: {lo_b:.4g} to {hi_b:.4g}",
                                             "Press 'Enter' to use these bounds, or type 'lo hi' to override", "Type 'menu'"),
                                menu=True, echo=f"[bounds {lo_b:.4g} to {hi_b:.4g}]")
            if ov:
                lo_b, hi_b = ov
                bounds_override[k] = [lo_b, hi_b]
            bounds[k] = [lo_b, hi_b]

        cfg_n = {"knobs": knobs, "inputs": ins, "bounds": bounds,
                 "fixed": fixed, "bounds_override": bounds_override,
                 "qtys": qtys, "qty_cols": qty_cols,
                 "csv": f"{n}/{os.path.basename(st['plant_csv'][n])}"}

        print(f"\n--- {n} summary ---")
        for k in knobs:
            print(f"  knob:     {k}   ({bounds[k][0]:.4g} to {bounds[k][1]:.4g})")
        print(f"  tracked targets:  {', '.join(qty_cols.values())}")
        print(f"  fixed:    {fixed}")
        if yes_no(f"Is {n} correct?"):
            break
        print(f"  redoing {n} ...")

    st["plant_cfg"][n] = cfg_n
    st["knob_state"][n] = "done"
    st["old_knobs"].pop(n, None)
    st["old_tracked"].pop(n, None)
    st["menu_seen"] = False


KNOB_MARK = {"done": "✓", "progress": "(in progress)", "redo": "✗ (needs redo)", "todo": "(not yet)"}


def show_menu(st):
    names = st["names"]
    w = max(len(n) for n in names)
    pending = [n for n in names if st["knob_state"][n] != "done"]
    print("\n=== MENU ===")
    for n in names:
        print(f"  {n:<{w}}   columns ✓   inputs/targets ✓   trained ✓   knobs {KNOB_MARK[st['knob_state'][n]]}")
    if st["pyomo"] == "cleared":
        py = "✗ cleared: you will retype it"
    elif pending and st["pyomo"] == "todo":
        py = "not yet reached"
    else:
        py = "✗ (needs redo)"
    print(f"\n  Pyomo section (objective, constraints, sweep range)   {py}\n")
    print("Commands")
    print("  <plant> columns    add calculated columns, then pick inputs/targets (retrains what changed)")
    print("  <plant> inputs     change the inputs and targets (retrains what changed)")
    print("  <plant> knobs      redo the knobs, tracked targets, fixed values and bounds")
    print("  add                add a new dataset (columns, inputs/targets, training, then knobs)")
    if len(names) > 1:
        print("  delete             delete a dataset and every file made from it")
    if pending:
        print(f"  Enter              go back to {pending[0]} knobs")
    else:
        print("  Enter              continue to the Pyomo section")


def dataset_files(st, n):
    # every file made from this dataset: everything in its folder, except your original CSV if it happens to live there
    folder = os.path.join(st["root"], n)
    src = os.path.abspath(st["src"][n])
    out = []
    if os.path.isdir(folder):
        for dirpath, dirs, files in os.walk(folder):
            out += [os.path.join(dirpath, f) for f in files if os.path.abspath(os.path.join(dirpath, f)) != src]
    return folder, out


def delete_dataset(st, n):
    # remove a dataset from this session AND delete every file derived from it (its folder: CSV copy, equations,
    # SHAP plots, notebooks, xlsx). Your original CSV is never touched.
    # The lists are changed in place because main() shares them.
    folder, files = dataset_files(st, n)
    src = os.path.abspath(st["src"][n])
    for f in files:
        os.remove(f)
    for dirpath, dirs, fs in sorted(os.walk(folder), key=lambda t: -len(t[0])):     # remove the emptied folders, deepest first
        if not os.listdir(dirpath) and os.path.abspath(dirpath).startswith(os.path.abspath(st["root"]) + os.sep):
            os.rmdir(dirpath)
    st["names"].remove(n)
    for key in ("frames", "src", "recipes", "plant_inputs", "plant_targets", "plant_csv",
                "plant_cfg", "knob_state", "old_knobs", "old_tracked"):
        st[key].pop(n, None)
    st["cache"] = None
    st["menu_seen"] = False
    print(f"  deleted dataset {n} and {len(files)} file(s) made from it")


def add_datasets(st):
    # add new datasets from the menu, in the same order as at the start: drag the CSVs, Enter to proceed, then for each
    # dataset the columns list, the calculated columns, inputs/targets and training. Its knobs are asked for when you
    # leave the menu, so it joins the pipeline like the first ones.
    print("\nDrag the new dataset CSVs here (one or several at a time).")
    print("Press Enter on an empty line when you are done.\n")
    taken = {os.path.abspath(p) for p in st["src"].values()}
    used = {x.lower() for x in st["names"]}
    paths = []
    while True:
        hint = ". Press Enter to proceed" if paths else ". Press Enter to cancel"
        raw = input(f"  CSV(s) [{len(paths)} added]{hint}: ").strip()
        if raw == "":
            break
        for tok in shlex.split(raw):
            path = os.path.abspath(os.path.expanduser(tok))
            n = plant_from_filename(path)
            if not os.path.isfile(path):
                print(f"  not found: {path}")
            elif path in taken or n.lower() in used:
                print(f"  there is already a dataset called {n}. Plant name = text before the first '_' in the file name; rename the file to add it.")
            else:
                paths.append(path)
                taken.add(path)
                used.add(n.lower())
                print(f"  added {os.path.basename(path)}")
    for path in paths:
        n = plant_from_filename(path)
        st["names"].append(n)                                   # in place: main() shares this list
        st["frames"][n] = pd.read_csv(path).dropna(how="all").reset_index(drop=True)
        st["src"][n] = path
        st["recipes"][n] = []
        st["knob_state"][n] = "todo"
        print(f"\n================ {n} ================")
        columns_stage(st, n, first=True)
        inputs_stage(st, n, first=True)
        train_plant(st, n)
        st["cache"] = None
        st["menu_seen"] = False
        print(f"\n  {n} is added. Its knobs are asked for when you leave the menu.")


def menu_loop(st):
    # jump to any plant stage, or delete a dataset by its number. Enter (or 'resume') leaves the menu.
    while True:
        by = {n.lower(): n for n in st["names"]}
        show_menu(st)
        s = input("> ").strip().lower()
        if s in ("", "resume"):
            return
        if s == "add":
            add_datasets(st)
            continue
        if s == "delete":
            if len(st["names"]) == 1:
                print("  at least one dataset has to stay, so it cannot be deleted.")
                continue
            print("\nWhich dataset to delete?")
            for i, x in enumerate(st["names"], 1):
                print(f"  {i}: {x}")
            while True:
                num = input("Number (Enter to cancel): ").strip()
                if num == "" or (num.isdigit() and 1 <= int(num) <= len(st["names"])):
                    break
                print(f"  type a number from 1 to {len(st['names'])}, or Enter to cancel.")
            if num == "":
                continue
            n = st["names"][int(num) - 1]
            folder, files = dataset_files(st, n)
            print(f"\n  WARNING: deleting {n} also deletes every file made from it: the {len(files)} file(s) in the folder")
            print(f"  {folder}")
            print("  (its CSV copy, trained equations, SHAP plots, notebooks, xlsx). Your original CSV is not touched.")
            print("  Runs already saved in other folders are not touched either. This cannot be undone.")
            if yes_no(f"  Delete {n}?"):
                delete_dataset(st, n)
            else:
                print(f"  OK, {n} is kept.")
            continue
        toks = s.split()
        if len(toks) != 2 or toks[0] not in by or toks[1] not in ("columns", "inputs", "knobs"):
            print("  type a command from the list, like:  PC inputs   or   add   or   delete")
            continue
        n, stage = by[toks[0]], toks[1]
        if stage == "columns":
            new = columns_stage(st, n, first=False)
            inputs_stage(st, n, first=False, new=new)          # finishing the columns goes straight on to inputs/targets
        elif stage == "inputs":
            inputs_stage(st, n, first=False)
        else:
            try:
                knobs_stage(st, n)
            except GoMenu:
                pass


def get_cfg(st):
    # the full cluster setup from the finished plants, plus the reachable range of every quantity
    if st["cache"] is None:
        cfg = {"plants": {n: st["plant_cfg"][n] for n in st["names"]}}
        cfg["qtys"] = quantity_registry(cfg)
        QTY_LABEL.clear()                       # a rerun may track different targets, so start from an empty list
        QTY_LABEL.update({q: e["label"] for q, e in cfg["qtys"].items()})
        cfg["units"] = {q: e["unit"] for q, e in cfg["qtys"].items()}
        cfg["calc_keys"] = [qty_key(s["name"]) for n in st["names"] for s in st["recipes"][n]]
        cfg["calc_log"] = [f"{n}: {s['name']} = {s['disp']}" for n in st["names"] for s in st["recipes"][n]]
        print("\nQuantities the optimiser can use (matched across plants by name and unit):")
        for q, e in cfg["qtys"].items():
            print(f"  {with_unit(e['label'], e['unit'])}   (plants: {', '.join(e['plants'])})")
        # the reachable range of every quantity, worked out once and reused for every new objective / constraint
        bands = {q: qty_band(st["root"], cfg, q) for q in cfg["qtys"]}
        st["cache"] = (cfg, bands)
    return st["cache"]


# =====================================================================
# main
# =====================================================================
def main():
    global confirm_pick
    print("cluster.py: surrogates + Pyomo optimisation layer (draft 24, one file)\n")
    root = os.getcwd()
    print(f"Everything will be saved in: {root}\n")

    csvs = collect_csvs()
    names = [plant_from_filename(p) for p in csvs]
    if len(set(names)) != len(names):
        sys.exit(f"ERROR: two files give the same plant name {names}. Plant name = text before the first '_' in the file name.")
    frames = {n: pd.read_csv(p).dropna(how="all").reset_index(drop=True) for n, p in zip(names, csvs)}

    st = {"root": root, "names": names, "frames": frames, "src": dict(zip(names, csvs)),
          "recipes": {n: [] for n in names}, "plant_inputs": {}, "plant_targets": {}, "plant_csv": {},
          "plant_cfg": {}, "knob_state": {n: "todo" for n in names}, "old_knobs": {}, "old_tracked": {},
          "cache": None, "menu_seen": False, "pyomo": "todo"}

    # ---------- Part 1a: plant by plant: calculated columns, then inputs and targets ----------
    for n in names:
        print(f"\n================ {n} ================")
        columns_stage(st, n, first=True)
        inputs_stage(st, n, first=True)

    auto = yes_no("\nAuto-accept the best-model picks for every plant and target?")
    if auto:
        confirm_pick = lambda kind, auto_name, numbered: auto_name

    # ---------- Part 1b: surrogates for every plant (only what is missing or out of date) ----------
    for n in names:
        train_plant(st, n)

    # ---------- Part 2: knobs plant by plant, then the Pyomo section, as many runs as you like ----------
    # 'menu' can be typed at the knob prompts and at every prompt of the Pyomo section (which it clears).
    # out_dir is where the current run's files are written. The first run goes in the folder you started in.
    # After each run a menu lets you rerun the Pyomo layer, try a new objective, or finish.
    out_dir = root
    runs = []
    while True:
        pending = [n for n in names if st["knob_state"][n] != "done"]
        if pending:
            try:
                knobs_stage(st, pending[0])
            except GoMenu:
                menu_loop(st)
            continue
        if not st["menu_seen"]:                     # every plant is done: the menu shows once more before the Pyomo section
            menu_loop(st)
            st["menu_seen"] = True
            continue

        try:
            cfg, bands = get_cfg(st)
            units = cfg["units"]
            cfg["objective"], cfg["constraints"] = ask_objective_and_constraints(cfg, units, bands)
            c0 = cfg["constraints"][0]

            # sweep range for the first constraint's quantity, from what the knobs can reach
            lo, hi = bands[c0["qty"]]
            margin = MARGIN * (hi - lo)
            nd = 0 if (hi - lo) >= 100 else 3                 # decimals for rounding the range
            t_lo, t_hi = float(round(lo + margin, nd)), float(round(hi - margin, nd))
            print(f"\nThe knobs can give the {sum_text(c0['qty'], units)} from {fmt_num(lo)} to {fmt_num(hi)}.")
            if hi - lo < 1e-9:
                print("  WARNING: that quantity does not change with the knobs, so the sweep has nothing to vary.")
            ov = ask_float_pair(prompt_block(f"\nWhich sweep range for the {sum_text(c0['qty'], units)}?",
                                             f"Press 'Enter' to use {fmt_num(t_lo)} to {fmt_num(t_hi)} ({MARGIN:.0%} inside each end of the range above), or type 'lo hi' to override",
                                             MENU_LINE),
                                menu=True, echo=f"[sweep range {fmt_num(t_lo)} to {fmt_num(t_hi)}]")
        except GoMenu:
            st["pyomo"] = "cleared"                 # the objective, constraints and sweep range typed so far are dropped
            menu_loop(st)
            continue
        if ov:
            t_lo, t_hi = ov
        step = (t_hi - t_lo) / SWEEP_STEP_COUNT
        step = float(round(step)) if step >= 1 else (step or 1.0)

        # write outputs (notebook, script, app) into out_dir + smoke test (which writes cluster_sweep.xlsx there)
        write_outputs(root, out_dir, cfg, t_lo, t_hi, step)
        smoke_test(out_dir)
        st["pyomo"] = "done"
        if out_dir not in runs:
            runs.append(out_dir)
        print(f"\nThis run is saved in: {out_dir}")

        print("\nSimulation done. What next?")
        print("  1: Rerun the Pyomo optimisation layer (knobs, tracked targets, fixed values, bounds, then a new objective and constraints)")
        print("  2: Simulate a new objective and constraints (keep the same knobs, fixed values and bounds)")
        print("  3: Save and end this run")
        choice = ask_choice("Type 1, 2 or 3: ", ("1", "2", "3"))
        if choice == "3":
            break

        print("\nBefore going on: what should happen to the run you just finished?")
        print("  s: save it (its files stay as they are, and the next run is saved in a new folder inside this one)")
        print("  o: overwrite it (the next run replaces its files)")
        keep = ask_choice("Type s or o: ", ("s", "o"))
        if keep == "s":
            out_dir = new_run_dir(root)
            print(f"  OK. The next run will be saved in: {out_dir}")
        else:
            print("  OK. The next run will overwrite the files of this run.")

        st["pyomo"] = "todo"
        if choice == "1":
            for n in names:                          # every plant goes through its knob stage again (old knobs can be kept with Enter)
                st["old_knobs"][n] = list(st["plant_cfg"][n]["knobs"])
                st["old_tracked"][n] = list(st["plant_cfg"][n]["qty_cols"].values())
                st["knob_state"][n] = "todo"
            st["plant_cfg"].clear()
            st["cache"] = None
            st["menu_seen"] = False
        # choice 2: straight back to a new objective and constraints

    print(f"\nDone. Everything is saved under: {root}")
    print("Every run folder holds its own cluster_opt.ipynb, cluster_opt.py, cluster_app.py, cluster_sweep.xlsx")
    print("and the plant CSVs and equation files they read, so each can be run on its own.")
    if len(runs) == 1:
        print("\nTo run it:")
    else:
        print(f"\n{len(runs)} runs were saved. Pick the folder of the run you want to open:")
    for i, d in enumerate(runs, 1):
        if len(runs) > 1:
            print(f"\n  Run {i}{' (latest)' if i == len(runs) else ''}: {d}")
        print(f'    cd "{d}"')
        print("    python3 cluster_opt.py                       (same cells as the notebook)")
        print("    python3 -m streamlit run cluster_app.py      (app)")
    print("\n(each folder holds the objective and constraints of its last run)")


if __name__ == "__main__":
    main()
