"""Throughput against the number of workers (task 2.13a).

Run from src/:  python3 bench/plots/john_throughput.py
Reads bench/results/throughput.csv, writes bench/plots/john-throughput.png.
"""
import csv

from john_style import BLUE, MUTED, TEXT, figure, save

rows = list(csv.DictReader(open("bench/results/throughput.csv")))
workers = [int(r["workers"]) for r in rows]
tput = [float(r["throughput_tok_s"]) for r in rows]

fig, ax = figure()
ax.plot(workers, tput, color=BLUE, linewidth=2, marker="o", markersize=7,
        markeredgecolor="#fcfcfb", markeredgewidth=2)
for w, t in zip(workers, tput):
    ax.annotate(f"{t:.0f}", (w, t), textcoords="offset points", xytext=(0, -16), ha="center", color=TEXT)
ax.set_xticks(workers)
ax.set_xlim(0.5, workers[-1] + 0.6)
ax.set_ylim(0, max(tput) * 1.1)
ax.set_xlabel("Workers")
ax.set_ylabel("Tokens per second")
r = rows[0]
ax.set_title("Throughput grows in step with the number of workers", loc="left", fontweight="bold")
fig.text(0.012, 0.012,
         f"Stand-in model, {r['decode_ms_per_token']} ms per generated token. {r['requests']} requests, "
         f"{r['concurrency']} at a time, {r['prompt']}-token prompts, {r['max_tokens']} tokens each.\n"
         f"{workers[-1]} workers give {tput[-1] / tput[0]:.1f} times the one-worker rate.",
         color=MUTED, fontsize=8)
fig.subplots_adjust(bottom=0.24, left=0.1, right=0.97, top=0.9)
save(fig, "bench/plots/john-throughput.png")
