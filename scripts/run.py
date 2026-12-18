"""Run one simulation, with settings from settings.py changed on the command line.

Run from the root of the repo:
    python scripts/run.py POLICY=energy_aware IMPORTANCE_LAMBDA=0.1 --seed 1 --time 1200
    python scripts/run.py POLICY=closest_greedy NUMBER_OF_CARS=1000 --seed 2

Each NAME=value changes one setting for this run only. The result goes to
results/{policy}_lam{lambda}_{changes}_s{seed}.csv (plus _t{time} if the time is
not 1200 s). --name replaces the {changes} part, for changes with long values.
A run with the same name overwrites the old file.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.getcwd())
import settings

p = argparse.ArgumentParser()
p.add_argument("overrides", nargs="*", help="NAME=value settings changes")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--time", type=int, default=1200, help="simulated seconds")
p.add_argument("--name", help="short label for the changes in the file name, e.g. enschede")
a = p.parse_args()

changes = []
for kv in a.overrides:
    k, v = kv.split("=", 1)
    if not hasattr(settings, k):
        sys.exit(f"unknown setting {k}")
    try:
        value = eval(v, {**vars(settings), "settings": settings})  # numbers, True/False, lists, settings.Service(...)
    except (NameError, SyntaxError):
        value = v  # plain words like energy_aware are strings
    setattr(settings, k, value)
    if k not in ("POLICY", "IMPORTANCE_LAMBDA"):
        # keep the file name short and safe
        changes.append(re.sub(r"[^A-Za-z0-9.]+", "", f"{k}-{v}")[:40])

label = a.name or "_".join(changes) or "default"
name = f"{settings.POLICY}_lam{settings.IMPORTANCE_LAMBDA:g}_{label}_s{a.seed}"
if a.time != 1200:
    name += f"_t{a.time}"
os.makedirs("results", exist_ok=True)
out = f"results/{name}.csv"

import mintedge

mintedge.Simulation(a.time, out, a.seed).run()
print("wrote", out)
