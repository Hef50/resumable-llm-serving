"""What checkpointing every k tokens costs, and what it saves after a crash (2.13b and F3).

Run from src/:  python3 bench/plots/haresh_checkpoint.py
Reads bench/results/cache-k.csv and gpt2-k.csv, writes bench/plots/haresh-checkpoint.png.

The two files come from (the second with -model gpt2 -python <python with torch>):
    go run ./cmd/cachebench -exp k -prompt 600 -csv-k bench/results/cache-k.csv
"""
from statistics import median

from haresh_style import BLUE, ORANGE, TEXT, finish, line, panels, read

SERIES = [("Stand-in model with GPT-2's measured costs", "cache-k.csv", BLUE), ("GPT-2", "gpt2-k.csv", ORANGE)]
MEASURES = [
    ("Speed with no crash (tokens per second)", "throughput_tok_s", 1, "{:.0f}"),
    ("Longest pause when the worker is killed (s)", "pause_ms", 1000, "{:.2f}"),
]
KS = ["16", "32", "64", "128", "0"]  # 0 = no checkpoints

DATA = {file: read(file) for _, file, _ in SERIES}
rows = DATA["cache-k.csv"]  # both files have the same trials and kill point

fig, axes = panels(2)
for ax, (title, column, scale, fmt) in zip(axes, MEASURES):
    lines = []
    for name, file, color in SERIES:
        lines.append([median(float(r[column]) for r in DATA[file] if r["k"] == k) / scale for k in KS])
        line(ax, range(len(KS)), lines[-1], color, name)
    for i in (0, len(KS) - 1):  # label the two ends: the smallest k, and no checkpoints
        top, bottom = max(ys[i] for ys in lines), min(ys[i] for ys in lines)
        ax.annotate(fmt.format(top), (i, top), textcoords="offset points", xytext=(0, 9), ha="center", color=TEXT)
        ax.annotate(fmt.format(bottom), (i, bottom), textcoords="offset points", xytext=(0, -18), ha="center", color=TEXT)
    ax.set_xticks(range(len(KS)), KS[:-1] + ["none"])
    ax.set_xlim(-0.4, len(KS) - 0.6)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("Tokens between checkpoints (k)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
trials = max(int(r["trial"]) for r in rows) + 1
fig.subplots_adjust(left=0.05, right=0.98, bottom=0.2, top=0.77, wspace=0.14)
finish(fig, "Checkpoints shorten the pause after a crash",
       f"600-token prompt, 256 tokens generated, worker killed after {rows[0]['killed_at']} of them. Medians of {trials} runs. "
       "The pause includes about 0.9 s to detect the crash.",
       axes[0].get_legend_handles_labels()[0], "bench/plots/haresh-checkpoint.png")
