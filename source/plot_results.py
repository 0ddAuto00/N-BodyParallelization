#!/usr/bin/env python3
"""Plot runtime and speedup from results.csv (threads, sequential, rowwise, tiled).
TODO: Split to 2 plots, check speedup eq

Usage:
    python plot_results.py [path/to/results.csv]
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

csv_path = Path(sys.argv[1] if len(sys.argv) > 1 else "../docs/prelim_report/results.csv")

threads, seq, row, tiled = [], [], [], []
with open(csv_path, newline="") as f:
    for r in csv.DictReader(f):
        threads.append(int(r["threads"]))
        seq.append(float(r["sequential"]))
        row.append(float(r["rowwise"]))
        tiled.append(float(r["tiled"]))

# Speedup relative to each implementation's sequential baseline (1 thread)
row_speedup = [row[0] / t for t in row]
tiled_speedup = [tiled[0] / t for t in tiled]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4.5))

# Runtime
ax1.plot(threads, seq, "k-", label="Sequential", color = "black")
ax1.plot(threads, row, "o-", label="Rowwise", color = "blue")
ax1.plot(threads, tiled, "s-", label="Tiled", color = "orange")
ax1.set_xlabel("Threads")
ax1.set_ylabel("Time (s)")
ax1.set_title("Runtime vs. threads")
ax1.set_xticks(threads)
ax1.grid(True, alpha=0.3)
ax1.legend()

# Speedup
ax2.plot(threads, threads, "k--", label="Ideal")
ax2.plot(threads, tiled_speedup, "s-", label="Tiled", color = "orange")
ax2.set_xlabel("Threads")
ax2.set_ylabel("Speedup (vs. sequential)")
ax2.set_title("Tiled: Speedup vs. threads")
ax2.set_xticks(threads)
ax2.grid(True, alpha=0.3)
ax2.legend()

ax3.plot(threads, threads, "k--", label="Ideal")
ax3.plot(threads, row_speedup, "o-", label="Rowwise", color = "blue")
ax3.set_xlabel("Threads")
ax3.set_ylabel("Speedup (vs. sequential)")
ax3.set_title("Rowwise: Speedup vs. threads")
ax3.set_xticks(threads)
ax3.grid(True, alpha=0.3)
ax3.legend()



fig.tight_layout()
out = csv_path.with_name("results.png")
fig.savefig(out, dpi=150)
print(f"Saved {out}")
plt.show()
