"""Shared look for Haresh's benchmark plots (task F6). Same colors as john_style.py."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # a colorblind-checked pair


def read(name):
    with open(f"bench/results/{name}") as f:
        return list(csv.DictReader(f))


def panels(n, width=9.0, height=4.4, **kwargs):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": TEXT, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })
    fig, axes = plt.subplots(1, n, figsize=(width, height), **kwargs)
    for ax in axes:
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    return fig, axes


def line(ax, xs, ys, color, label):
    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2, label=label)


def finish(fig, title, note, handles, path):
    fig.suptitle(title, x=0.012, ha="left", fontweight="bold")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.94), ncol=2, frameon=False)
    fig.text(0.012, 0.015, note, color=MUTED, fontsize=8)
    fig.savefig(path, dpi=160)
    print("wrote", path)
