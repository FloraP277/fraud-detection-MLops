import os
import platform

import pandas as pd

rows = []
for u in (1, 5, 10, 20):
    s = pd.read_csv(f"reports/load/u{u}_stats.csv")
    r = s[s.Name == "Aggregated"].iloc[0]
    rows.append(f"| {u} | {r['Requests/s']:.0f} | {r['50%']:.0f} | {r['95%']:.0f} | {r['99%']:.0f} | "
                f"{int(r['Failure Count'])} / {int(r['Request Count'])} |")
cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), platform.processor())
hdr = ["| concurrent users | req/s | p50 ms | p95 ms | p99 ms | failures / requests |", "|---|---|---|---|---|---|"]
txt = "\n".join(hdr + rows) + f"\n\nHardware: {os.cpu_count()} vCPU ({cpu}), 1 uvicorn worker, no GPU.\n"
open("reports/load/summary.md", "w").write(txt)
print(txt)
