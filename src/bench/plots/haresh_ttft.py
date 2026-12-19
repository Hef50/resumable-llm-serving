"""Time to first token with a cold and a cached shared prefix (tasks 2.13b and F3).

Run from src/:  python3 bench/plots/haresh_ttft.py
Reads bench/results/cache-ttft.csv and gpt2-ttft.csv, writes bench/plots/haresh-ttft.png.

cache-ttft.csv comes from
    go run ./cmd/cachebench -exp ttft -prefixes 256,512,768,1024 -trials 10 -csv-ttft bench/results/cache-ttft.csv
gpt2-ttft.csv joins four runs with different -seed values of
    go run ./cmd/cachebench -model gpt2 -python <python with torch> -exp ttft -prefixes 256,512,768 -trials 4 -csv-ttft <file>
"""
from statistics import median

from haresh_style import BLUE, ORANGE, TEXT, finish, line, panels, read

PANELS = [("Stand-in model with GPT-2's measured costs", "cache-ttft.csv"), ("GPT-2", "gpt2-ttft.csv")]

fig, axes = panels(2, sharey=True)
for ax, (name, file) in zip(axes, PANELS):
    rows = read(file)
    prefixes = sorted({int(r["prefix"]) for r in rows})
    for cached, color, label in (("false", ORANGE, "Nothing cached"), ("true", BLUE, "Prefix cached")):
        ys = [median(float(r["ttft_ms"]) for r in rows if int(r["prefix"]) == p and r["cached"] == cached) for p in prefixes]
        line(ax, prefixes, ys, color, label)
        ax.annotate(f"{ys[-1]:.0f} ms", (prefixes[-1], ys[-1]), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=TEXT)
    trials = max(int(r["trial"]) for r in rows) + 1
    ax.set_title(f"{name} ({trials} runs)", loc="left", fontsize=10, color=TEXT)
    ax.set_xticks(prefixes)
    ax.set_xlim(prefixes[0] - 100, prefixes[-1] + 130)
    ax.set_xlabel("Shared prefix (tokens)")
axes[0].set_ylim(0, 2200)
axes[0].set_ylabel("Time to first token (ms)")
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.2, top=0.77, wspace=0.08)
finish(fig, "A cached prefix cuts the time to the first token",
       "Two workers, three cache nodes, 16 tokens after the prefix. Medians; every run has a fresh prefix. Four blocks are fetched at once.",
       axes[0].get_legend_handles_labels()[0], "bench/plots/haresh-ttft.png")
