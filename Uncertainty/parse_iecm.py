import re, html, csv, os
from collections import Counter

NUM = re.compile(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+")

def clean_path(p):
    p = p.strip().strip("'\"")
    p = re.sub(r'\\(.)', r'\1', p)   # un-escape dragged path: \( \) \& \  \' ... -> the bare char
    return os.path.expanduser(p)

while True:
    path = clean_path(input("Drag the IECM export into the terminal (or type its path): "))
    if os.path.isfile(path):
        break
    print(f"  Not found: {path}\n  Tip: in Finder, drag the file into this window to paste its full path.\n")

text = html.unescape(open(path, encoding="utf-8", errors="ignore").read())
text = re.sub(r"<[^>]+>", "", text)

def iecm_name(head):
    h = head.rstrip()
    h = h[:-1] if h.endswith(":") else h
    h = h.replace("\\", "")          # drop stray backslashes carried over from the export
    h = re.sub(r":\s*Value\b", "", h)
    return re.sub(r"\s+", " ", h).strip()

section = "Input"
tech = proc = ""          # most-recent Technology / Process Type headers
params = []
for b in re.split(r"\n(?=\S)", text):
    head = b.splitlines()[0] if b.strip() else ""
    hs = head.strip()
    if hs == "Output Screens:":
        section = "Output"
    if "Values:" not in b:
        # not a parameter block -> track the Technology / Process Type we're under
        m = re.match(r'Technology "(.*)":', hs)
        if m: tech = m.group(1)
        m = re.match(r'Process Type "(.*)":', hs)
        if m: proc = m.group(1)
        continue
    vals = [float(x) for x in NUM.findall(b.split("Values:", 1)[1])]   # robust: no trailing-newline dependency
    if not vals:
        continue
    label = f"[{section}] {iecm_name(head)}"
    if any(p[0] == label and p[1] == vals for p in params):   # drop exact duplicates
        continue
    params.append((label, vals, tech, proc))

# Disambiguate repeated labels (e.g. several "Power Requirement (% MWg)")
# by the Technology / Process Type they sit under; add #N if still identical.
label_counts = Counter(p[0] for p in params)
used, uniq = set(), []
for label, vals, t, p in params:
    tag = " / ".join(x for x in (t, p) if x)
    # use parentheses, not brackets: XGBoost rejects feature names containing [ ] <
    name = f"{label} ({tag})" if (label_counts[label] > 1 and tag) else label
    base, k = name, 2
    while name in used:
        name = f"{base} #{k}"
        k += 1
    used.add(name)
    uniq.append((name, vals))
params = uniq

print(f"\nFound {len(params)} parameters in {os.path.basename(path)}:\n")
for idx, (name, _) in enumerate(params, 1):
    print(f"  {idx:4d}. {name}")

def pick(label, s):
    m = re.search(label + r"\s*:?\s*([\d,\s]*)", s, re.I)
    nums = [int(n) for n in re.findall(r"\d+", m.group(1))] if m else []
    return [n for n in nums if 1 <= n <= len(params)]

while True:
    sel = input("\nSelect (e.g. Inputs: 1,2,3; Outputs: 36,40): ")
    in_idx, out_idx = pick("inputs", sel), pick("outputs", sel)
    if in_idx or out_idx:
        break
    print("  Use the format  Inputs: 1,2,3; Outputs: 36,40")

def clean(i):
    return re.sub(r"^\[(Input|Output)\]\s*", "", params[i - 1][0])

in_cols, out_cols = [clean(i) for i in in_idx], [clean(i) for i in out_idx]
cols = in_cols + out_cols
data = [params[i - 1][1] for i in in_idx] + [params[i - 1][1] for i in out_idx]

out_csv = input("Output CSV filename (.csv added if you omit it; default iecm_dataset.csv): ").strip() or "iecm_dataset.csv"
if not out_csv.lower().endswith(".csv"):
    out_csv += ".csv"

with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for row in zip(*data):
        w.writerow(row)

print(f"\nSaved {len(data[0])} rows x {len(cols)} columns to {out_csv}")
print("\nPaste into your ML script:")
print("input_cols  = " + repr(in_cols))
print("output_cols = " + repr(out_cols))
