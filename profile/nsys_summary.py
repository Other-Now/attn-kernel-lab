"""Per NVTX range of an nsys report (exported to SQLite): kernels launched, GPU busy time, GPU idle gaps between the
first and last kernel, and wall time of the range. Medians over iterations.

python profile/nsys_summary.py results/nsys/rmsnorm.sqlite > results/nsys/rmsnorm_summary.md
"""
import sqlite3, statistics, sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
strings = dict(db.execute("SELECT id, value FROM StringIds"))
ranges = db.execute("SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start").fetchall()
kernels = db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()

stats = defaultdict(list)
names = defaultdict(set)
for s, e, text, tid in ranges:
    label = text or strings.get(tid, "?")
    ks = [k for k in kernels if s <= k[0] and k[1] <= e]
    if not ks:
        continue
    busy = sum(k[1] - k[0] for k in ks)
    span = ks[-1][1] - ks[0][0]
    stats[label].append((len(ks), busy / 1e3, (span - busy) / 1e3, (e - s) / 1e3))
    names[label].update(strings.get(k[2], "?") for k in ks)

print("| range | iterations | kernels | GPU busy us | GPU idle between kernels us | wall us (incl. sync) |")
print("|---|---|---|---|---|---|")
for label, rows in stats.items():
    med = [statistics.median(c) for c in zip(*rows)]
    print(f"| {label} | {len(rows)} | {med[0]:.0f} | {med[1]:.1f} | {med[2]:.1f} | {med[3]:.1f} |")
print()
for label, ns in names.items():
    print(f"- {label}: {', '.join(sorted(ns))}")
