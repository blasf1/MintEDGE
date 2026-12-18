"""Compare result files, one row per file. Run from the root of the repo:
    python scripts/summary.py results/*.csv

Delays are the 95th percentile per simulated second, averaged over the run.
Columns that a file does not have (older runs, or greedy) stay empty.
"""
import sys

import pandas as pd

rows = []
for f in sys.argv[1:]:
    d = pd.read_csv(f)
    req, rej = d.total_requests.sum(), d.total_rejected.sum()
    late = d[[c for c in d if c.startswith("unsatisf_req_")]].sum().sum()
    energy = (d.dynamic_W_servers + d.idle_W_servers + d.W_links).sum() / 1e3
    r = {
        "run": f.split("/")[-1][:-4],
        "seconds": len(d),
        "requests": int(req),
        "accepted %": 100 * (1 - rej / req) if req else 0,
        "on time %": 100 * (1 - (rej + late) / req) if req else 0,
        "energy kJ": energy,
        "mean W": energy * 1e3 / len(d),
        "idle W": d.idle_W_servers.mean(),
        "link W": d.W_links.mean(),
    }
    if "link_util_mean" in d:
        r["link use %"] = 100 * d.link_util_mean.mean()
        r["peak link %"] = 100 * d.link_util_max.max()
    for c in [c for c in d if c.startswith("p95_delay_")]:
        r["p95 ms " + c[len("p95_delay_"):][:6]] = 1e3 * d[c].mean()
    if "servers_active" in d:
        r["active"] = d.servers_active.mean()
        r["standby"] = d.servers_standby.mean()
        r["off"] = d.servers_off.mean()
    rows.append(r)

pd.set_option("display.width", 250)
print(pd.DataFrame(rows).set_index("run").round(2).to_string())
