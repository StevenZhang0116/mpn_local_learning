#!/usr/bin/env python
# coding: utf-8
"""
Illustration of the repeat/alternate tasks (train_mpn.py --task repalt_sym /
repalt_trans).

One trial is drawn once and shown the way each of the two paired tasks codes it.
Top to bottom:

  the process       the two hidden states, what each does to the next symbol, and
                    how the state changes
  hidden state      the target: what the network reports at every step from the
                    second on
  repalt_sym        its input, the symbols
  repalt_trans      its input, whether each symbol repeats the one before it
  what can be known the probability of the 'repeat' state given the latest
                    transition alone, and given every transition so far (the
                    optimal filter)

The trial and both inputs come from the task's own code (repeat_alternate_tasks), so
the figure shows exactly what training feeds the network.

    python scripts/tasks/illustrations/plot_repeat_alternate_task.py
    python scripts/tasks/illustrations/plot_repeat_alternate_task.py --params p65_h1

--params takes the fragments of the task name (as in repalt_sym_p65_h1). Writes
repeat_alternate_task.png next to this file (repeat_alternate_task_p65_h1.png for
the second command); --output chooses another path.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # scripts/tasks: the task modules and their _bootstrap
import _bootstrap  # noqa: E402,F401  (puts core/ on sys.path for the task registry)
import tasks  # noqa: E402
from repeat_alternate_tasks import (ALTERNATE, REPEAT, latest_transition_log_odds,  # noqa: E402
                                    optimal_log_odds, score)

# Reference palette of the dataviz skill: categorical slots 1-2, one per hidden state.
# A transition takes the color of the state it speaks for. Symbols stay neutral: which
# symbol it is says nothing about the state. Text and outlines stay in ink.
STATE_COLORS = {REPEAT: "#2a78d6", ALTERNATE: "#eb6834"}
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2"

# Layout, in inches.
WIDTH, LEFT, PLOT_WIDTH, NOTE_GAP = 14.5, 1.05, 9.9, 0.3


def tint(color, weight):
    """Mix a hex color with the surface: weight 0 is the color, 1 is the surface."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple((1.0 - weight) * rgb + weight * np.array(matplotlib.colors.to_rgb(SURFACE)))


def probability(log_odds):
    return 1.0 / (1.0 + np.exp(-np.asarray(log_odds, dtype=np.float64)))


def example(params="", seed=0, n_pool=4000):
    """One trial, as both tasks code it. Returns a dict with the two tasks ('tasks'),
    the trial ('state', 'symbol', 'transition', each (T,)), what each task feeds the
    network ('inputs': {'sym': (T, 2), 'trans': (T, 2)}, 'target' (T, 2), 'scored'
    (T,) bool), the two reference predictors' probability of 'repeat' on this trial
    ('p_latest', 'p_optimal') and their scores over a pool of n_pool other trials
    ('pool': {name: {'accuracy', 'loss'}})."""
    suffix = f"_{params}" if params else ""
    made = {v: tasks.make_task(f"repalt_{v}{suffix}") for v in ("sym", "trans")}
    task = made["sym"]
    trial = task._sample(1, np.random.RandomState(seed))
    pool = task._sample(n_pool, np.random.RandomState(seed + 1))
    batches = {v: made[v]._make_batch(trial, "cpu", torch.float64) for v in made}

    def log_odds(drawn):
        return {"latest transition": latest_transition_log_odds(drawn["transition"], task.p_repeat),
                "optimal filter": optimal_log_odds(drawn["transition"], task.p_repeat, task.hazard)}

    on_trial, on_pool = log_odds(trial), log_odds(pool)
    return {"params": params, "tasks": made, "n_pool": int(n_pool),
            "state": trial["state"][0], "symbol": trial["symbol"][0],
            "transition": trial["transition"][0],
            "inputs": {v: batches[v][0][0].numpy() for v in made},
            "target": batches["sym"][1][0].numpy(),
            "scored": batches["sym"][2][0, :, 0].numpy() > 0,
            "p_latest": probability(on_trial["latest transition"][0]),
            "p_optimal": probability(on_trial["optimal filter"][0]),
            "pool": {name: score(values, pool["state"]) for name, values in on_pool.items()}}


def percent(value):
    return f"{100.0 * value:g} %"


def draw_process(ax, task):
    """The two hidden states, what each does to the next symbol, and how the state changes."""
    p, width, y0, height = task.p_repeat, 0.33, 0.28, 0.62
    boxes = ((0.03, REPEAT, "state: repeat",
              f"the next symbol repeats the last one: {percent(p)}", f"it differs: {percent(1 - p)}"),
             (0.64, ALTERNATE, "state: alternate",
              f"the next symbol differs from the last one: {percent(p)}", f"it repeats it: {percent(1 - p)}"))
    for left, state, name, likely, unlikely in boxes:
        ax.add_patch(FancyBboxPatch((left, y0), width, height, transform=ax.transAxes,
                                    boxstyle="round,pad=0,rounding_size=0.025", clip_on=False,
                                    facecolor=tint(STATE_COLORS[state], 0.86),
                                    edgecolor=STATE_COLORS[state], linewidth=1.6))
        middle = left + width / 2
        ax.text(middle, y0 + 0.76 * height, name, transform=ax.transAxes, ha="center", va="center",
                fontsize=11.5, color=TEXT, fontweight="bold")
        ax.text(middle, y0 + 0.45 * height, likely, transform=ax.transAxes, ha="center", va="center",
                fontsize=9.5, color=TEXT)
        ax.text(middle, y0 + 0.19 * height, unlikely, transform=ax.transAxes, ha="center", va="center",
                fontsize=9.5, color=MUTED)
    start, stop, level = 0.03 + width + 0.012, 0.64 - 0.012, y0 + height / 2
    ax.annotate("", xy=(stop, level), xytext=(start, level), xycoords="axes fraction",
                textcoords="axes fraction",
                arrowprops=dict(arrowstyle="<|-|>", lw=1.5, color=TEXT, mutation_scale=13,
                                shrinkA=0, shrinkB=0))
    ax.text((start + stop) / 2, level + 0.13, "before every step the state switches",
            transform=ax.transAxes, ha="center", va="center", fontsize=9.5, color=TEXT)
    ax.text((start + stop) / 2, level - 0.14, f"with probability {task.hazard:g}",
            transform=ax.transAxes, ha="center", va="center", fontsize=9.5, color=TEXT)
    ax.text(0.5, 0.08, "The first state and the first symbol are each a fair coin flip.",
            transform=ax.transAxes, ha="center", va="center", fontsize=9.5, color=MUTED)
    ax.axis("off")


def style_time_axis(ax, T, last=False):
    ax.set_xlim(-0.5, T - 0.5)
    every = 10 if T <= 80 else 20 if T <= 160 else 50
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


def state_runs(state):
    """[(first step, last step, state)] for every run of one state."""
    edges = [0] + [t for t in range(1, len(state)) if state[t] != state[t - 1]] + [len(state)]
    return [(a, b - 1, int(state[a])) for a, b in zip(edges[:-1], edges[1:])]


def plot(data):
    task = data["tasks"]["sym"]
    T = task.seq_len
    steps = np.arange(T)
    state, scored = data["state"], data["scored"]
    switches = [first for first, _, _ in state_runs(state)[1:]]

    # Rows, top to bottom: (height of the panel, space above it), in inches.
    title_block = 1.2
    layout = {"process": (1.1, 0.0), "state": (0.26, 0.5), "sym": (0.5, 0.52),
              "trans": (0.5, 0.52), "known": (1.9, 0.82)}
    bottom_block = 0.95
    height = title_block + sum(h + gap for h, gap in layout.values()) + bottom_block
    fig = plt.figure(figsize=(WIDTH, height), facecolor=SURFACE)
    note_left = LEFT + PLOT_WIDTH + NOTE_GAP
    axes, notes, cursor = {}, {}, height - title_block
    for name, (panel, gap) in layout.items():
        cursor -= gap + panel
        axes[name] = fig.add_axes([LEFT / WIDTH, cursor / height, PLOT_WIDTH / WIDTH, panel / height],
                                  facecolor=SURFACE)
        if name != "process":
            notes[name] = fig.add_axes([note_left / WIDTH, cursor / height,
                                        (WIDTH - note_left - 0.15) / WIDTH, panel / height])

    draw_process(axes["process"], task)

    # The target: the hidden state, step by step. Step 0 is not scored.
    draw_cells(axes["state"], [("", {t: (STATE_COLORS[int(state[t])] if scored[t]
                                         else tint(STATE_COLORS[int(state[t])], 0.62))
                                     for t in steps})], T)
    heading(axes["state"], "Hidden state: the target at every step")
    note(notes["state"], "Never shown to the network. Scored at every\nstep but the first "
                         "(paler), which has no\ntransition to go by. Vertical lines: a switch.")

    # What each task feeds the network.
    symbol_in, transition_in = data["inputs"]["sym"], data["inputs"]["trans"]
    draw_cells(axes["sym"], [(name, {t: MUTED for t in steps if symbol_in[t, k] > 0})
                             for k, name in enumerate(("A", "B"))], T)
    heading(axes["sym"], "Input of repalt_sym: the symbol")
    note(notes["sym"], "One symbol per step. Whether it repeats the\none before has to be "
                       "worked out, which takes\nremembering that symbol.")
    draw_cells(axes["trans"], [(name, {t: STATE_COLORS[k] for t in steps if transition_in[t, k] > 0})
                               for k, name in ((REPEAT, "repeats"), (ALTERNATE, "differs"))], T)
    heading(axes["trans"], "Input of repalt_trans: does the symbol repeat the one before it?")
    note(notes["trans"], "The same trial with that comparison handed\nover. Step 0 is blank. "
                         "Same target, same best\nachievable score.")

    # What the transitions say about the state.
    ax = axes["known"]
    for first, last, kind in state_runs(state):
        ax.axvspan(first - 0.5, last + 0.5, color=tint(STATE_COLORS[kind], 0.88), lw=0, zorder=0)
    ax.axhline(0.5, color=GRID, lw=0.9, zorder=1)
    ax.plot(steps[1:], data["p_latest"][1:], "o", color=MUTED, ms=5.5, mec=SURFACE, mew=1.2,
            zorder=3, label="from the latest transition alone")
    ax.plot(steps[1:], data["p_optimal"][1:], color=TEXT, lw=2.0, solid_joinstyle="round",
            zorder=4, label="from every transition so far (the optimal filter)")
    ax.set_ylim(-0.06, 1.06)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    style_time_axis(ax, T, last=True)
    ax.legend(frameon=False, fontsize=8.8, labelcolor=TEXT, handlelength=1.6, borderaxespad=0.2,
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.8)
    ax.set_title("What the transitions say: probability that the state is 'repeat'", loc="left",
                 fontsize=10, color=TEXT, fontweight="bold", pad=24)
    latest, optimal = data["pool"]["latest transition"], data["pool"]["optimal filter"]
    note(notes["known"],
         f"Shaded: the true state. Above 0.5 the guess is\n'repeat', below it 'alternate'.\n\n"
         f"Right on {100 * latest['accuracy']:.0f} % of the steps from the latest\ntransition "
         f"alone, on {100 * optimal['accuracy']:.0f} % from all of them\n(cross-entropy "
         f"{latest['loss']:.2f} against {optimal['loss']:.2f} nats;\n{data['n_pool']} other "
         "trials). Nothing does better\nthan the second.")

    for name in ("state", "sym", "trans", "known"):
        for t in switches:
            axes[name].axvline(t - 0.5, color=TEXT, lw=1.0, zorder=5)

    fig.suptitle("Repeat or alternate: one trial, coded two ways", x=LEFT / WIDTH,
                 y=1 - 0.2 / height, ha="left", va="top", fontsize=15, color=TEXT, fontweight="bold")
    fig.text(LEFT / WIDTH, 1 - 0.58 / height,
             "A hidden state decides whether each symbol tends to repeat the one before it or to "
             "differ from it. The network reports that state at every step.\nrepalt_sym gives it "
             "the symbols; repalt_trans gives it the comparison of each symbol with the one "
             "before. The trial and the target are the same.",
             ha="left", va="top", fontsize=10.5, color=MUTED, linespacing=1.3)
    handles = [Patch(facecolor=STATE_COLORS[REPEAT], edgecolor="none",
                     label="the 'repeat' state, and a symbol that repeats the one before"),
               Patch(facecolor=STATE_COLORS[ALTERNATE], edgecolor="none",
                     label="the 'alternate' state, and a symbol that differs from it"),
               Patch(facecolor=MUTED, edgecolor="none", label="a symbol"),
               Line2D([], [], color=TEXT, lw=1.0, label="the state switches")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(LEFT / WIDTH, 0.08 / height),
               ncol=4, frameon=False, fontsize=9, labelcolor=TEXT, handlelength=1.3,
               columnspacing=1.8)
    return fig


def default_output(params=""):
    return HERE / f"repeat_alternate_task{'_' + params if params else ''}.png"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw one repeat/alternate trial as repalt_sym "
                                                 "and repalt_trans code it.")
    parser.add_argument("--params", default="",
                        help="task-name fragments shared by both tasks, e.g. p65_h1 or "
                             "p60_h0p5_T128 (default: the tasks' defaults)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the example trial (default 0)")
    parser.add_argument("--output", type=Path, default=None,
                        help="output image (default: repeat_alternate_task[_<params>].png next "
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
