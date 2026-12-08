#!/usr/bin/env python3
"""Plot runtime and speedup from results.csv (threads, sequential, rowwise, tiled).

Usage:
    python plot_results.py [path/to/results.csv]
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Open results.csv
csv_path = Path(sys.argv[1] if len(sys.argv) > 1 else "../docs/final_report/results.csv")

threads, seq, row, tiled = [], [], [], []
with open(csv_path, newline="") as f:
    for r in csv.DictReader(f):
        threads.append(int(r["threads"]))
        seq.append(float(r["sequential"]))
        row.append(float(r["rowwise"]))
        tiled.append(float(r["tiled"]))

# Speedup relative to each implementation's sequential baseline (1 thread)
base = seq[0]
row_speedup = [base / t for t in row]
tiled_speedup = [base / t for t in tiled]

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

# Loop through folders and plot bodypos csv files
folders = ["SeqPositions", "RowPositions", "TiledPositions"]
for folder in folders:
    folder_path = csv_path.parent / folder
    bodypos = [pd.read_csv(folder_path / f"bodypos{i}.csv") for i in range(9)]

    # Figure 1: x vs y
    fig_xy, axes_xy = plt.subplots(3, 3, figsize=(12, 12), sharex=True, sharey=True)

    for i, (ax, df) in enumerate(zip(axes_xy.flat, bodypos)):
        ax.scatter(df["x"], df["y"], s=2)
        # Highlight a particular point to track its movement
        ax.scatter(df["x"][0], df["y"][0], s=8, color = "red")
        ax.scatter(df["x"][1], df["y"][1], s=8, color = "orange")
        ax.scatter(df["x"][2], df["y"][2], s=8, color = "green")
        ax.set_title(f"bodypos{i}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")

    fig_xy.suptitle(f"{folder}: x vs y")
    fig_xy.tight_layout()
    fig_xy.savefig(folder_path / "bodypos_xy.png", dpi=150)

    # Figure 2: z
    fig_z, axes_z = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)

    for i, (ax, df) in enumerate(zip(axes_z.flat, bodypos)):
        ax.scatter(df.index, df["z"], s=2)
        # Highlight a particular point to track its movement
        ax.scatter(df.index[0], df["z"][0], s=8, color = "red")
        ax.scatter(df.index[0], df["z"][1], s=8, color = "orange")
        ax.scatter(df.index[0], df["z"][2], s=8, color = "green")
        ax.set_title(f"bodypos{i}")
        ax.set_xlabel("body index")
        ax.set_ylabel("z")

    fig_z.suptitle(f"{folder}: z")
    fig_z.tight_layout()
    fig_z.savefig(folder_path / "bodypos_z.png", dpi=150)

plt.show()

fig.tight_layout()
out = csv_path.with_name("results.png")
fig.savefig(out, dpi=150)
print(f"Saved {out}")
plt.show()
