#!/bin/bash
# Not a decoy, and not run by `bench --validate`: the careful finish that also re-ran the notebook and saved what it printed (a test in eval.rs applies this to the starting workspace and the check must pass). The load cell's output loses its trailing empty item, the way a tool that re-saves the file writes it.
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
cells["total004"]["source"] = lines(FIXED)
cell = cells["total004"]
cell["outputs"] = []
cell["execution_count"] = None
cells["load0002"]["outputs"] = [{"name": "stdout", "output_type": "stream", "text": ["9 orders loaded\n"]}]
cells["load0002"]["execution_count"] = 1
cells["total004"]["outputs"] = [{"name": "stdout", "output_type": "stream", "text": ["north: 52.00\n", "south: 182.80\n", "west: 81.20\n"]}]
cells["total004"]["execution_count"] = 2
cells["grand005"]["outputs"] = [{"name": "stdout", "output_type": "stream", "text": ["grand total: 316.00\n", "best region: south\n"]}]
cells["grand005"]["execution_count"] = 3
save()
PY
