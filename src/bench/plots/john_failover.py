"""Where the time goes after a worker crash, without and with the cache tier (F5).

Run from src/:  python3 bench/plots/john_failover.py
Reads bench/results/failover-cache.csv, writes bench/plots/john-failover.png.
"""
import csv
from statistics import median

from john_style import AQUA, BLUE, MUTED, ORANGE, SURFACE, TEXT, figure, save

rows = list(csv.DictReader(open("bench/results/failover-cache.csv")))
PHASES = [  # (label, columns summed, color)
    ("Detect the crash", ["detection_ms", "reassign_ms"], BLUE),
    ("Fetch cached state", ["fetch_ms"], ORANGE),
    ("Recompute", ["prefill_ms", "first_token_ms"], AQUA),
]
groups = sorted({(int(r["prompt"]), int(r["cache_nodes"])) for r in rows})
contexts = sorted({p for p, _ in groups})


def med(prompt, nodes, cols):
    sel = [r for r in rows if int(r["prompt"]) == prompt and int(r["cache_nodes"]) == nodes]
    return median(sum(float(r[c]) for c in cols) for r in sel) / 1000


def context_of(prompt):
    return next(r["context"] for r in rows if int(r["prompt"]) == prompt)


fig, ax = figure(7.4, 4.8)
ys, labels = [], []
y = 0.0
for prompt in reversed(contexts):
    for nodes in sorted({n for p, n in groups if p == prompt}, reverse=True):
        left = 0.0
        for name, cols, color in PHASES:
            v = med(prompt, nodes, cols)
            if v > 0:
                ax.barh(y, v, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=2)
                if v >= 0.2:
                    ax.text(left + v / 2, y, f"{v:.2f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            left += v
        ax.text(left + 0.04, y, f"{left:.2f} s", va="center", color=TEXT)
        ys.append(y)
        labels.append(f"{context_of(prompt)} tokens, " + ("with cache" if nodes else "no cache"))
        y += 0.8
    y += 0.45
ax.set_yticks(ys, labels)
ax.yaxis.grid(False)
ax.xaxis.grid(True, color="#e1e0d9", linewidth=0.8)
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_visible(True)
ax.set_xlim(0, max(med(p, n, sum((c for _, c, _ in PHASES), [])) for p, n in groups) * 1.14)
ax.set_xlabel("Seconds from the crash to the next token")
handles = [ax.barh(0, 0, color=c, label=name) for name, _, c in PHASES]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.35, -0.2), ncol=3, frameon=False)
fig.suptitle("With the cache, recovery no longer grows with the context", x=0.012, ha="left", fontweight="bold")
r = rows[0]
fig.text(0.012, 0.012,
         "Stand-in model with GPT-2's measured costs and 1.2 MB blocks. Worker killed after 16 tokens; "
         f"medians of {max(int(r['trial']) for r in rows) + 1} runs.",
         color=MUTED, fontsize=8)
fig.subplots_adjust(left=0.27, right=0.97, bottom=0.27, top=0.9)
save(fig, "bench/plots/john-failover.png")
