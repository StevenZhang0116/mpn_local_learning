#!/usr/bin/env python
# coding: utf-8
"""
Illustration of what scripts/analysis/top1_chains.py trains: a network under
--mp-input-routing fixed_random_top1 with equal widths, drawn as the independent chains
it is.

  left    the network as built: an embedding and two MP layers, each MP unit reading one
          unit of the layer below through a random permutation
  right   the same units, with the three units of every chain put on one row

One chain is drawn in ink in both panels. The wiring is read from the network
train_mpn.py builds (top1_chains.reference_network and chain_index), so the panels show
one real network and its reordering.

    python scripts/analysis/illustrations/plot_top1_chains.py
    python scripts/analysis/illustrations/plot_top1_chains.py --width 8 --symbols 4

Writes top1_chains.png next to this file; --output chooses another path.
"""
import argparse
import contextlib
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # scripts/analysis: top1_chains and its imports
import top1_chains  # noqa: E402

# The colors of the two-hop task figure (scripts/tasks/illustrations/plot_twohop_task.py):
# one per symbol set. Text, outlines and the chain that is followed stay in ink.
SET_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
SURFACE, TEXT, MUTED, GRID, EDGE = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2", "#b5b4ae"
UNIT, BAND = "#eceae4", "#f3f2ee"            # a unit's fill, and the band behind one chain
COLUMNS = {"input": 0.0, "embedding": 1.3, "mp1": 2.5, "mp2": 3.7, "output": 5.0}
UNIT_SIZE, UNIT_RADIUS = 430, 11.7           # scatter area in points^2, and that radius in points


def tint(color, weight):
    """Mix a hex color with the surface: weight 0 is the color, 1 is the surface."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple((1.0 - weight) * rgb + weight * np.array(matplotlib.colors.to_rgb(SURFACE)))


def example_wiring(symbols, width, seed):
    """The routing of the network train_mpn.py builds for the reference command. Chain k
    ends in unit k of the second MP layer, which reads unit i[k] of the first, which
    reads embedding unit j[k]. `followed` is the chain with the longest way through the
    network as built."""
    with contextlib.redirect_stdout(io.StringIO()):
        net, _, _ = top1_chains.reference_network(symbols, width, delay=2, seed=seed)
    j, i, k = (index.numpy() for index in top1_chains.chain_index(net))
    return {"K": symbols, "N": width, "j": j, "i": i,
            "followed": int(np.argmax(np.abs(j - i) + np.abs(i - k)))}


def draw_network(ax, wiring, reordered):
    """The network, one column per layer. `reordered` puts the units of chain k on row k;
    otherwise every unit sits at its own index."""
    K, N, j, i = wiring["K"], wiring["N"], wiring["j"], wiring["i"]
    followed = wiring["followed"]
    chains = np.arange(N)
    row = {"mp2": chains.copy(), "mp1": np.empty(N, int), "embedding": np.empty(N, int)}
    if reordered:
        row["mp1"][i], row["embedding"][j] = chains, chains
    else:
        row["mp1"], row["embedding"] = chains.copy(), chains.copy()

    ax.set_xlim(-0.75, 5.7)                                # set first: before() reads the transform
    ax.set_ylim(-1.75, N + 0.75)
    ax.axis("off")

    def y(r):
        return N - 1 - r                                   # row 0 at the top

    def before(start, end, points):
        """The place `points` short of `end` on the way from `start`, in data coordinates."""
        a, b = ax.transData.transform([start, end])
        back = points * ax.figure.dpi / 72.0 * (b - a) / np.linalg.norm(b - a)
        return ax.transData.inverted().transform(b - back)

    top, bottom = N - 1 + 0.3, -0.3
    inputs = np.linspace(top, bottom, 3 * K)               # y of the 3K input channels
    outputs = np.linspace(y((N - 1) / 2) + 0.55 * (K - 1) / 2, y((N - 1) / 2) - 0.55 * (K - 1) / 2, K)

    if reordered:                                          # a band behind every chain
        for k in chains:
            ax.add_patch(FancyBboxPatch(
                (COLUMNS["embedding"] - 0.28, y(k) - 0.33), COLUMNS["mp2"] - COLUMNS["embedding"] + 0.56, 0.66,
                boxstyle="round,pad=0,rounding_size=0.3", zorder=0, facecolor=BAND,
                edgecolor=TEXT if k == followed else GRID, linewidth=1.4 if k == followed else 0.8))

    # dense weights: every input channel to every embedding unit, every chain to every logit
    for unit in chains:
        on = unit == j[followed]
        for channel in range(3 * K):
            ax.plot([COLUMNS["input"], COLUMNS["embedding"]], [inputs[channel], y(row["embedding"][unit])],
                    color=MUTED if on else EDGE, lw=0.9 if on else 0.45, zorder=2 if on else 1,
                    alpha=1.0 if on else 0.75)
        on = unit == followed
        for out in range(K):
            ax.plot([COLUMNS["mp2"], COLUMNS["output"]], [y(row["mp2"][unit]), outputs[out]],
                    color=MUTED if on else EDGE, lw=0.9 if on else 0.45, zorder=2 if on else 1,
                    alpha=1.0 if on else 0.75)

    # routed, plastic synapses: one per MP unit, marked by a dot where the line reaches the unit
    for k in chains:
        on = k == followed
        style = dict(color=TEXT if on else MUTED, lw=2.6 if on else 1.3, zorder=4 if on else 3,
                     solid_capstyle="round")
        for (a, ya), (b, yb) in ((("embedding", y(row["embedding"][j[k]])), ("mp1", y(row["mp1"][i[k]]))),
                                 (("mp1", y(row["mp1"][i[k]])), ("mp2", y(row["mp2"][k])))):
            ax.plot([COLUMNS[a], COLUMNS[b]], [ya, yb], **style)
            dot = before((COLUMNS[a], ya), (COLUMNS[b], yb), UNIT_RADIUS + 6.5)
            ax.scatter([dot[0]], [dot[1]], s=46 if on else 24, color=TEXT if on else MUTED,
                       zorder=style["zorder"] + 0.5)

    members = {"embedding": j[followed], "mp1": i[followed], "mp2": followed}
    for layer in ("embedding", "mp1", "mp2"):
        for unit in chains:
            on = unit == members[layer]
            ax.scatter([COLUMNS[layer]], [y(row[layer][unit])], s=UNIT_SIZE, zorder=6, facecolor=UNIT,
                       edgecolor=TEXT if on else MUTED, linewidth=2.2 if on else 1.0)
            ax.text(COLUMNS[layer], y(row[layer][unit]), str(unit), ha="center", va="center", zorder=7,
                    fontsize=9.5, color=TEXT, fontweight="bold" if on else "normal")
    for channel in range(3 * K):
        name = "ABC"[channel // K]
        ax.scatter([COLUMNS["input"]], [inputs[channel]], s=150, marker="s", zorder=6,
                   facecolor=SET_COLORS[name], edgecolor="none")
        ax.text(COLUMNS["input"] - 0.2, inputs[channel], f"{name}{channel % K}", ha="right", va="center",
                fontsize=8, color=MUTED)
    for out in range(K):
        ax.scatter([COLUMNS["output"]], [outputs[out]], s=150, marker="s", zorder=6,
                   facecolor=tint(SET_COLORS["C"], 0.55), edgecolor=SET_COLORS["C"], linewidth=1.2)
        ax.text(COLUMNS["output"] + 0.2, outputs[out], f"C{out}", ha="left", va="center", fontsize=8,
                color=MUTED)

    headers = (("input", "input\n$u(t)$"), ("embedding", "embedding\n$x$"), ("mp1", "MP layer 1\n$a_1$"),
               ("mp2", "MP layer 2\n$a_2$"), ("output", "readout\nlogits"))
    for layer, label in headers:
        ax.text(COLUMNS[layer], N - 0.2, label, ha="center", va="bottom", fontsize=9.5, color=TEXT,
                linespacing=1.25)
    captions = ((("input", "embedding"), "dense\n$E,\\ \\beta$"),
                (("embedding", "mp1"), "plastic\n$w_1,\\ m_1$"),
                (("mp1", "mp2"), "plastic\n$w_2,\\ m_2$"),
                (("mp2", "output"), "dense, linear\n$V$"))
    for (a, b), label in captions:
        ax.text((COLUMNS[a] + COLUMNS[b]) / 2, -0.75, label, ha="center", va="top", fontsize=8.5,
                color=MUTED, linespacing=1.3)


def plot(wiring):
    N = wiring["N"]
    height = 6.2                                           # inches; the header keeps its size in inches
    fig = plt.figure(figsize=(13.6, height), facecolor=SURFACE)
    grid = fig.add_gridspec(1, 2, left=0.04, right=0.985, top=1 - 1.51 / height, bottom=0.2 / height,
                            wspace=0.08)
    titles = (f"As built: an embedding and two MP layers of width N = {N}",
              f"The same units, reordered: {N} chains")
    for column, reordered in enumerate((False, True)):
        ax = fig.add_subplot(grid[0, column], facecolor=SURFACE)
        draw_network(ax, wiring, reordered)
        ax.set_title(titles[column], fontsize=12, color=TEXT, fontweight="bold", loc="left", pad=4)

    fig.suptitle("fixed_random_top1 with equal widths: the network is a set of independent chains",
                 x=0.04, y=1 - 0.16 / height, ha="left", va="top", fontsize=15, color=TEXT,
                 fontweight="bold")
    fig.text(0.04, 1 - 0.52 / height,
             "Every MP unit reads one unit of the layer below, through a random permutation fixed at "
             "initialization. Putting the three units of each chain on one row\nuntangles the wiring. "
             "The chains meet only in the dense embedding in front and in the linear readout behind. "
             "The numbers are unit indices in both panels.",
             ha="left", va="top", fontsize=10.5, color=MUTED, linespacing=1.3)
    handles = [
        Line2D([], [], color=EDGE, lw=0.8, label="dense weight"),
        Line2D([], [], color=MUTED, lw=1.3, marker="o", markersize=4.5,
               label="plastic synapse $w\\,(1 + m)$, one per MP unit"),
        Line2D([], [], color=TEXT, lw=2.6, marker="o", markersize=6.5,
               label="one chain, the same in both panels"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 1 - 0.99 / height), ncol=3,
               frameon=False, fontsize=9.5, labelcolor=TEXT, handlelength=2.6, columnspacing=2.0)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw a fixed_random_top1 network of equal widths as "
                                                 "built and with its units reordered into chains.")
    parser.add_argument("--width", type=int, default=6, help="units per layer, N (default 6)")
    parser.add_argument("--symbols", type=int, default=3, help="symbols per set, K (default 3)")
    parser.add_argument("--seed", type=int, default=2, help="seed of the network (default 2)")
    parser.add_argument("--output", type=Path, default=HERE / "top1_chains.png",
                        help="output image (default: top1_chains.png next to this script)")
    args = parser.parse_args(argv)
    fig = plot(example_wiring(args.symbols, args.width, args.seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {args.output}")
    return args.output


if __name__ == "__main__":
    main()
