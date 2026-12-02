#!/usr/bin/env python
# coding: utf-8
"""
Illustration of the successor tasks (train_mpn.py --task succ_sym / succ_pair).

One trial is drawn once and shown the way each of the two paired tasks codes it.
Top to bottom:

  the hidden table   the follower of every symbol in this trial, and how the next
                     symbol is drawn
  next symbol        the target: what the network names at every step
  current symbol     the first group of input channels, the same for both tasks
  previous symbol    the second group of input channels: filled for succ_pair, blank
                     for succ_sym
  what can be known  the probability given to the current symbol's follower from the
                     last follower alone, and from every symbol so far (the optimal
                     filter)

The trial and both inputs come from the task's own code (successor_tasks), so the
figure shows exactly what training feeds the network.

    python scripts/tasks/illustrations/plot_successor_task.py
    python scripts/tasks/illustrations/plot_successor_task.py --params K5_p90

--params takes the fragments of the task name (as in succ_sym_K5_p90). Writes
successor_task.png next to this file (successor_task_K5_p90.png for the second
command); --output chooses another path.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # scripts/tasks: the task modules and their _bootstrap
import _bootstrap  # noqa: E402,F401  (puts core/ on sys.path for the task registry)
import tasks  # noqa: E402
from successor_tasks import (last_follower_probabilities, optimal_probabilities, score,  # noqa: E402
                             seen_before)

# One color per symbol, in fixed order (the first three are the A / B / C colors of
# the other task illustrations). Every row and chip also carries the symbol's letter,
# so nothing is read from telling two colors apart. Text stays in ink, except the
# letter inside a chip.
SYMBOL_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
DARK_LETTER = {"#f2a600"}       # fills that take a dark letter
NAMES = "ABCDEFGH"
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2"
NEW_BAND = "#ecebe6"            # behind the steps whose symbol appears for the first time

# Layout, in inches.
WIDTH, LEFT, PLOT_WIDTH, NOTE_GAP = 14.5, 1.05, 9.9, 0.3


def tint(color, weight):
    """Mix a hex color with the surface: weight 0 is the color, 1 is the surface."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple((1.0 - weight) * rgb + weight * np.array(matplotlib.colors.to_rgb(SURFACE)))


def example(params="", seed=1, n_pool=4000):
    """One trial, as both tasks code it. Returns a dict with the two tasks ('tasks'),
    the trial ('table' (K,), 'symbol' (T + 1,), 'followed' (T + 1,)), what each task
    feeds the network ('inputs': {'sym': (T, 2K), 'pair': (T, 2K)}, 'target' (T, K)),
    per step whether the symbol has appeared before ('seen') and whether the next
    symbol is the follower of the current one ('follows'), the probability the two
    reference predictors give to that follower ('p_last', 'p_optimal') and their
    scores over a pool of n_pool other trials ('pool': {name: {'accuracy', 'loss'}})."""
    suffix = f"_{params}" if params else ""
    made = {v: tasks.make_task(f"succ_{v}{suffix}") for v in ("sym", "pair")}
    task = made["sym"]
    K, p = task.n_symbols, task.p_follow
    trial = task._sample(1, np.random.RandomState(seed))
    pool = task._sample(n_pool, np.random.RandomState(seed + 1))["symbol"]
    batches = {v: made[v]._make_batch(trial, "cpu", torch.float64) for v in made}
    symbol, table = trial["symbol"], trial["table"][0]
    follower = table[symbol[0, :-1]]                    # of the symbol shown at each step

    def to_follower(probabilities):
        return np.take_along_axis(probabilities[0], follower[:, None], axis=-1)[:, 0]

    return {"params": params, "tasks": made, "n_pool": int(n_pool),
            "table": table, "symbol": symbol[0], "followed": trial["followed"][0],
            "inputs": {v: batches[v][0][0].numpy() for v in made},
            "target": batches["sym"][1][0].numpy(),
            "seen": seen_before(symbol, K)[0],
            "follows": symbol[0, 1:] == follower,
            "p_last": to_follower(last_follower_probabilities(symbol, K, p)),
            "p_optimal": to_follower(optimal_probabilities(symbol, K, p)),
            "pool": {"last follower": score(last_follower_probabilities(pool, K, p), pool),
                     "optimal filter": score(optimal_probabilities(pool, K, p), pool)}}


def percent(value):
    return f"{100.0 * value:g} %"


def chip(ax, x, y, k, size=12):
    """A symbol's letter on its color, at axes-fraction (x, y)."""
    color = SYMBOL_COLORS[k]
    ax.text(x, y, NAMES[k], transform=ax.transAxes, ha="center", va="center", fontsize=size,
            fontweight="bold", color=TEXT if color in DARK_LETTER else "white",
            bbox=dict(boxstyle="round,pad=0.36,rounding_size=0.18", facecolor=color, edgecolor="none"))


def draw_table(ax, task, table):
    """This trial's table of followers, and how the next symbol is drawn."""
    K, p = task.n_symbols, task.p_follow
    ax.axis("off")
    ax.text(0.0, 0.93, "This trial's hidden table", transform=ax.transAxes, ha="left", va="center",
            fontsize=10, color=TEXT, fontweight="bold")
    span = min(0.125, 0.56 / K)
    for u in range(K):
        left = 0.022 + u * span
        chip(ax, left, 0.48, u)
        ax.annotate("", xy=(left + 0.062 - 0.019, 0.48), xytext=(left + 0.019, 0.48),
                    xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color=TEXT, mutation_scale=11,
                                    shrinkA=0, shrinkB=0))
        chip(ax, left + 0.062, 0.48, int(table[u]))
    ax.text(0.0, 0.07, "Every symbol has one follower. A new table is drawn for every trial; "
                       "the network never sees it.",
            transform=ax.transAxes, ha="left", va="center", fontsize=9.5, color=MUTED)
    rule_left = 0.022 + K * span + 0.03
    ax.text(rule_left, 0.62, f"The next symbol is the follower: {percent(p)}",
            transform=ax.transAxes, ha="left", va="center", fontsize=10.5, color=TEXT)
    ax.text(rule_left, 0.34, f"It is any of the {K} symbols, each as likely: {percent(1 - p)}",
            transform=ax.transAxes, ha="left", va="center", fontsize=10.5, color=MUTED)


def style_time_axis(ax, T, last=False):
    ax.set_xlim(-0.5, T - 0.5)
    every = 5 if T <= 40 else 10 if T <= 80 else 20
    ax.set_xticks(np.arange(0, T, every))
    ax.tick_params(length=0, labelsize=8, labelcolor=MUTED)
    ax.tick_params(axis="x", labelbottom=last)
    if last:
        ax.set_xlabel("time step", fontsize=9, color=MUTED)
    for name, spine in ax.spines.items():
        spine.set_visible(last and name == "bottom")
        spine.set_color(GRID)


def draw_cells(ax, rows, T):
    """A raster of T steps. rows: [(label, {step: color})], top row first; one filled
    cell per listed step, with a gap of surface around it."""
    for r, (_, cells) in enumerate(rows):
        for t, color in cells.items():
            ax.add_patch(Rectangle((t - 0.40, r + 0.12), 0.80, 0.76, facecolor=color,
                                   edgecolor="none", zorder=3))
    for r in range(len(rows) + 1):
        ax.plot([-0.5, T - 0.5], [r, r], color=GRID, lw=0.8, zorder=1)
    ax.set_ylim(len(rows), 0)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels([label for label, _ in rows])
    style_time_axis(ax, T)
    ax.tick_params(axis="y", labelsize=9, labelcolor=TEXT)


def heading(ax, text):
    ax.set_title(text, loc="left", fontsize=10, color=TEXT, fontweight="bold", pad=5)


def note(ax, text):
    ax.axis("off")
    ax.text(0.0, 0.5, text, transform=ax.transAxes, ha="left", va="center", fontsize=8.8,
            color=MUTED, linespacing=1.45)


def symbol_rows(code, K, colors=None):
    """Raster rows for a (T, K) one-hot array: one row per symbol, a cell where it is
    lit. colors: {step: color} to override the symbol's own color at some steps."""
    return [(NAMES[k], {t: (colors or {}).get(t, SYMBOL_COLORS[k])
                        for t in np.flatnonzero(code[:, k] > 0)}) for k in range(K)]


def plot(data):
    task = data["tasks"]["sym"]
    T, K, p = task.seq_len, task.n_symbols, task.p_follow
    steps = np.arange(T)
    known = p + (1.0 - p) / K

    # Rows, top to bottom: (height of the panel, space above it), in inches.
    raster = 0.25 * K
    title_block = 1.2
    layout = {"table": (1.05, 0.0), "target": (raster, 0.55), "current": (raster, 0.55),
              "previous": (raster, 0.55), "known": (1.9, 0.85)}
    bottom_block = 0.95
    height = title_block + sum(h + gap for h, gap in layout.values()) + bottom_block
    fig = plt.figure(figsize=(WIDTH, height), facecolor=SURFACE)
    note_left = LEFT + PLOT_WIDTH + NOTE_GAP
    axes, notes, cursor = {}, {}, height - title_block
    for name, (panel, gap) in layout.items():
        cursor -= gap + panel
        axes[name] = fig.add_axes([LEFT / WIDTH, cursor / height, PLOT_WIDTH / WIDTH, panel / height],
                                  facecolor=SURFACE)
        if name != "table":
            notes[name] = fig.add_axes([note_left / WIDTH, cursor / height,
                                        (WIDTH - note_left - 0.15) / WIDTH, panel / height])

    draw_table(axes["table"], task, data["table"])

    # The target: the next symbol. Paler where it is not the current symbol's follower.
    off_table = {t: tint(SYMBOL_COLORS[int(data["symbol"][t + 1])], 0.62)
                 for t in steps if not data["follows"][t]}
    draw_cells(axes["target"], symbol_rows(data["target"], K, off_table), T)
    heading(axes["target"], "Next symbol: the target at every step")
    note(notes["target"], "Scored at every step. Paler: the next symbol\nis not the follower. "
                          "Those steps cannot be\nforeseen, even with the table in hand.")

    # What each task feeds the network.
    current, previous = data["inputs"]["pair"][:, :K], data["inputs"]["pair"][:, K:]
    draw_cells(axes["current"], symbol_rows(current, K), T)
    heading(axes["current"], f"Input of both tasks, channels 1 to {K}: the current symbol")
    note(notes["current"], "One symbol per step. The raster above shows\nwhat comes after it. "
                           "Its follower has been\nshown only if the symbol appeared before.")
    draw_cells(axes["previous"], symbol_rows(previous, K), T)
    heading(axes["previous"], f"Input of succ_pair only, channels {K + 1} to {2 * K}: the symbol of the "
                              "step before (blank in succ_sym)")
    note(notes["previous"], "With it, one step shows a whole pair: this\nsymbol came after that "
                            "one. succ_sym has to\nremember the symbol of the step before.")

    # What the symbols so far say about the follower of the current symbol.
    ax = axes["known"]
    for t in steps[~data["seen"]]:
        ax.axvspan(t - 0.5, t + 0.5, color=NEW_BAND, lw=0, zorder=0)
    for level, text in ((1.0 / K, "a guess"), (known, "the table known")):
        ax.axhline(level, color=GRID, lw=0.9, zorder=1)
        ax.annotate(text, xy=(T - 0.6, level), xytext=(0, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.plot(steps, data["p_last"], "o", color=MUTED, ms=5.5, mec=SURFACE, mew=1.2, zorder=3,
            label="from the last follower alone")
    ax.plot(steps, data["p_optimal"], color=TEXT, lw=2.0, solid_joinstyle="round", zorder=4,
            label="from every symbol so far (the optimal filter)")
    ax.set_ylim(-0.04, 1.0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    style_time_axis(ax, T, last=True)
    ax.legend(frameon=False, fontsize=8.8, labelcolor=TEXT, handlelength=1.6, borderaxespad=0.2,
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.8)
    ax.set_title("What can be known: probability given to the current symbol's follower", loc="left",
                 fontsize=10, color=TEXT, fontweight="bold", pad=24)
    last, optimal = data["pool"]["last follower"], data["pool"]["optimal filter"]
    note(notes["known"],
         f"Shaded: the symbol appears for the first time.\nThe optimal filter can still rule "
         f"out the\nfollowers that other symbols have taken.\n\n"
         f"Right on {100 * last['accuracy']:.0f} % of the steps from the last\nfollower alone, "
         f"on {100 * optimal['accuracy']:.0f} % from every symbol\nso far (cross-entropy "
         f"{last['loss']:.2f} against {optimal['loss']:.2f}\nnats; {data['n_pool']} other trials). "
         f"Nothing does\nbetter than the second. With the table\nknown from the start: "
         f"{100 * known:.0f} %.")

    fig.suptitle("Which symbol comes next: one trial, coded two ways", x=LEFT / WIDTH,
                 y=1 - 0.2 / height, ha="left", va="top", fontsize=15, color=TEXT, fontweight="bold")
    fig.text(LEFT / WIDTH, 1 - 0.58 / height,
             "A hidden table gives every symbol one follower, and the network names the next "
             "symbol at every step. It can learn the table only from the symbols of this trial.\n"
             "succ_sym gives it the current symbol; succ_pair adds the symbol of the step before. "
             "The trial and the target are the same.",
             ha="left", va="top", fontsize=10.5, color=MUTED, linespacing=1.3)
    handles = [Patch(facecolor=SYMBOL_COLORS[k], edgecolor="none", label=f"symbol {NAMES[k]}")
               for k in range(K)]
    handles += [Patch(facecolor=tint(MUTED, 0.62), edgecolor="none",
                      label="paler: the next symbol is not the follower"),
                Patch(facecolor=NEW_BAND, edgecolor="none", label="the symbol appears for the first time")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(LEFT / WIDTH, 0.08 / height),
               ncol=len(handles), frameon=False, fontsize=9, labelcolor=TEXT, handlelength=1.3,
               columnspacing=1.6)
    return fig


def default_output(params=""):
    return HERE / f"successor_task{'_' + params if params else ''}.png"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw one successor-table trial as succ_sym and "
                                                 "succ_pair code it.")
    parser.add_argument("--params", default="",
                        help="task-name fragments shared by both tasks, e.g. K5_p90 or "
                             "K3_p70_T24 (default: the tasks' defaults)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the example trial (default 1)")
    parser.add_argument("--output", type=Path, default=None,
                        help="output image (default: successor_task[_<params>].png next "
                             "to this script)")
    args = parser.parse_args(argv)
    output = args.output or default_output(args.params)
    fig = plot(example(args.params, args.seed))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {output}")
    return output


if __name__ == "__main__":
    main()
