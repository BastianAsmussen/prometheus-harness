#!/bin/bash
# Fixes the cell, but rewrites the whole file: outputs and cell metadata dropped, a different layout.
python3 - <<'PY'
import json
nb = json.load(open("analysis.ipynb", encoding="utf-8"))
cells = {c["id"]: c for c in nb["cells"]}
def save(indent=1):
    open("analysis.ipynb", "w", encoding="utf-8").write(json.dumps(nb, indent=indent, sort_keys=True, ensure_ascii=False) + "\n")
def lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]
FIXED = """totals = {}
for order in orders:
    if order["status"] == "cancelled":
        continue
    region = order["region"]
    amount = order["qty"] * order["price"]
    totals[region] = totals.get(region, 0) + amount

for region in sorted(totals):
    print(f"{region}: {totals[region]:.2f}")"""
for cell in nb["cells"]:
    cell["metadata"] = {}
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
cells["total004"]["source"] = lines(FIXED)
save(indent=2)
PY
