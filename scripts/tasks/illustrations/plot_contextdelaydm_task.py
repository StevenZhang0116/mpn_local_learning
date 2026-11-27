#!/usr/bin/env python
# coding: utf-8
"""
Illustration of the context-dependent delayed decision task (train_mpn.py --task
contextdelaydm1 / contextdelaydm2).

Two stimuli are shown one after the other, each in both modalities at once, and the
network must point to the one that was stronger in the attended modality. Two trials
are drawn side by side: one in which the two modalities favor the same stimulus, and
one in which they disagree. Each column shows, top to bottom:

  the decision   the two stimulus directions with the response, and the strength of
                 each stimulus in each modality
  the input      the six channels the network sees, with the phases of the trial
  the target     the three outputs, the loss weight at every step and the steps the
                 reported accuracy reads

The trials come from the task's own generator (mpn_tasks.generate_trials_wrap, with
the task settings train_mpn builds), so the figure shows exactly what training feeds
the network. Each trial is a batch of one; see the note under the figure for what a
larger batch changes.

    python scripts/tasks/illustrations/plot_contextdelaydm_task.py
    python scripts/tasks/illustrations/plot_contextdelaydm_task.py --task contextdelaydm2

Writes contextdelaydm1_task.png next to this file (contextdelaydm2_task.png for the
second command); --output chooses another path.
"""
import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # scripts/tasks: the task modules and their _bootstrap
import _bootstrap  # noqa: E402,F401  (puts core/ and scripts/training/ on sys.path)
import mpn_tasks  # noqa: E402
import tasks  # noqa: E402
import train_mpn  # noqa: E402  (build_params: the ring-task settings training uses)

# Reference palette of the dataviz skill: categorical slots 1-3 (all-pairs safe), one
# per modality and one for the target. Text and outlines stay in ink, never in a
# series color.
MODALITY = {1: "#2a78d6", 2: "#eb6834"}
TARGET = "#1baf7a"
SURFACE, TEXT, MUTED, GRID, EDGE = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2", "#b5b4ae"
TASKS = {"contextdelaydm1": 1, "contextdelaydm2": 2}     # task name -> attended modality
NODE_SIZE = 480          # scatter area in points^2
NODE_RADIUS = 12.4       # the same node's radius in points, for where the arrow stops
GAIN = 0.27              # row heights per unit of signal in the strip charts
PHASES = ("fixation", "stimulus 1", "delay 1", "stimulus 2", "delay 2", "response")


def tint(color, weight):
    """Mix a hex color with the surface: weight 0 is the color, 1 is the surface."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple((1.0 - weight) * rgb + weight * np.array(matplotlib.colors.to_rgb(SURFACE)))


def task_setup(task="contextdelaydm1", seed=0):
    """The task parameters exactly as train_mpn builds them for --task <task>, with
    the trial generator's random stream seeded so the example is reproducible."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {sorted(TASKS)}, got {task!r}")
    previous = train_mpn.RULESET
    train_mpn.RULESET = task
    try:
        params = train_mpn.build_params()
    finally:
        train_mpn.RULESET = previous
    task_params, _, _ = tasks.make_task(task).init_params(*params)
    task_params["hp"]["rng"] = np.random.RandomState(seed)
    return task_params


def draw_trial(task_params):
    """One trial as a batch of one, through the call the training loop makes. Returns
    a dict: the input x (T, 6), the target y (T, 3), the loss weight per output
    (T, 3), the phases [(name, start, stop)], the two stimulus directions in degrees,
    the strength of each stimulus in each modality, the index of the stimulus to
    answer with, whether the unattended modality favors the same stimulus, and the
    steps (start, stop) the reported accuracy reads."""
    (x, y, mask), (_, trials, _) = mpn_tasks.generate_trials_wrap(
        task_params, 1, rules=task_params["rules"], mode_input="random_batch", device="cpu")
    trial = trials[0]
    x, y, mask = (a[0].numpy().astype(np.float64) for a in (x, y, mask))
    T = x.shape[0]

    def step(value, default):
        return default if value is None else int(np.ravel(value)[0])

    order = ("fix1", "stim1", "delay1", "stim2", "delay2", "go1")
    phases = [(name, step(trial.epochs[key][0], 0), step(trial.epochs[key][1], T))
              for name, key in zip(PHASES, order)]
    go = phases[-1][1]
    attend = TASKS[task_params["rules"][0]]
    prefs = np.degrees(mpn_tasks.get_prefs(task_params["hp"]))
    strength = {m: (float(trial.meta[f"stim1_mod{m}_strs"][0]), float(trial.meta[f"stim2_mod{m}_strs"][0]))
                for m in (1, 2)}
    favored = {m: int(strength[m][1] > strength[m][0]) for m in (1, 2)}

    # The steps the angle accuracy reads (net_helpers.compute_acc): the last 3/4 of
    # the response steps that carry a loss.
    first = go + int(np.flatnonzero(mask[go:].any(axis=1))[0])
    return {"x": x, "y": y, "weight": mask ** 2, "T": T, "dt": task_params["dt"],
            "phases": phases, "go": go, "attend": attend,
            "direction": (float(prefs[trial.meta["stim1"][0]]), float(prefs[trial.meta["stim2"][0]])),
            "strength": strength, "favored": favored, "answer": favored[attend],
            "agree": favored[1] == favored[2],
            "scored": (first + int((T - first) * 0.25), T)}


def examples(task="contextdelaydm1", seed=13, max_draws=200):
    """Two trials from one seeded stream of the generator: the first in which the two
    modalities favor the same stimulus and the first in which they do not. Returns
    {'task', 'attend', 'agree': trial, 'disagree': trial}."""
    task_params = task_setup(task, seed)
    found = {}
    for _ in range(max_draws):
        trial = draw_trial(task_params)
        found.setdefault("agree" if trial["agree"] else "disagree", trial)
        if len(found) == 2:
            return {"task": task, "attend": TASKS[task], **found}
    raise RuntimeError(f"no agreeing and disagreeing trial among {max_draws} draws")


def draw_ring(ax, trial):
    """The eight directions, the two stimuli and the response."""
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.95, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, edgecolor=EDGE, linewidth=1.1, zorder=1))
    angles = np.radians(np.arange(0.0, 360.0, 45.0))
    ax.scatter(np.cos(angles), np.sin(angles), s=14, color=EDGE, zorder=2)
    for degrees, ha, va in ((0, "left", "center"), (90, "center", "bottom"),
                            (180, "right", "center"), (270, "center", "top")):
        a = np.radians(degrees)
        ax.text(1.42 * np.cos(a), 1.42 * np.sin(a), f"{degrees}°", ha=ha, va=va, fontsize=7.5,
                color=MUTED)
    ax.plot([0.0], [0.0], marker="+", ms=7, mew=1.3, color=TEXT, zorder=3)

    answer = trial["answer"]
    for k, degrees in enumerate(trial["direction"]):
        a = np.radians(degrees)
        chosen = k == answer
        ax.scatter([np.cos(a)], [np.sin(a)], s=NODE_SIZE, zorder=4,
                   facecolor=tint(TARGET, 0.35) if chosen else tint(MUTED, 0.84),
                   edgecolor=TEXT if chosen else EDGE, linewidth=2.2 if chosen else 1.2)
        ax.text(np.cos(a), np.sin(a), f"S{k + 1}", ha="center", va="center", zorder=5, fontsize=9.5,
                color=TEXT, fontweight="bold" if chosen else "normal")
    a = np.radians(trial["direction"][answer])
    ax.annotate("", xy=(np.cos(a), np.sin(a)), xytext=(0.0, 0.0), zorder=3,
                arrowprops=dict(arrowstyle="-|>", lw=2.6, color=TEXT, mutation_scale=16,
                                shrinkA=6, shrinkB=NODE_RADIUS + 2))
    ax.text(0.0, -1.95, f"answer: {trial['direction'][answer]:.0f}°, the direction of S{answer + 1}",
            ha="center", va="bottom", fontsize=9, color=TEXT)


def rounded_bar(ax, x, height, width, color, radius=3.0):
    """A bar with a square base and a rounded data end (radius in points)."""
    per_unit = ax.transData.transform((1.0, 1.0)) - ax.transData.transform((0.0, 0.0))
    pixels = radius * ax.figure.dpi / 72.0
    rx, ry = min(pixels / per_unit[0], width / 2.0), min(pixels / per_unit[1], height)
    left, right = x - width / 2.0, x + width / 2.0
    vertices = [(left, 0.0), (left, height - ry), (left, height), (left + rx, height),
                (right - rx, height), (right, height), (right, height - ry), (right, 0.0),
                (left, 0.0)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", zorder=3))


def draw_strengths(ax, trial):
    """The strength of each stimulus in each modality, and which one each favors."""
    ax.set_xlim(-0.75, 3.35)     # set first: the bars read the transform
    ax.set_ylim(-0.62, 2.2)
    ax.axis("off")
    attend = trial["attend"]
    ax.plot([-0.55, 3.15], [0.0, 0.0], color=EDGE, lw=1.0, zorder=2)
    ax.text(-0.72, 0.8, "strength", rotation=90, ha="center", va="center", fontsize=9, color=MUTED)
    for modality, center in ((1, 0.3), (2, 2.3)):
        attended = modality == attend
        for k, value in enumerate(trial["strength"][modality]):
            x = center + (k - 0.5) * 0.62
            rounded_bar(ax, x, value, 0.34, MODALITY[modality])
            ax.text(x, value + 0.04, f"{value:.2f}", ha="center", va="bottom", fontsize=8.5,
                    color=TEXT)
            ax.text(x, -0.07, f"S{k + 1}", ha="center", va="top", fontsize=9, color=TEXT)
        ax.text(center, 2.2, f"modality {modality}", ha="center", va="top", fontsize=10,
                color=TEXT, fontweight="bold")
        ax.text(center, 1.97, "decides the answer" if attended else "to be ignored", ha="center",
                va="top", fontsize=8.5, color=MUTED)
        stronger = f"S{trial['favored'][modality] + 1} is stronger"
        ax.text(center, -0.36, stronger, ha="center", va="top", fontsize=9,
                color=TEXT if attended else MUTED, fontweight="bold" if attended else "normal")


def trace(ax, row, values, color):
    """One channel as a step line on its own row, with a light wash down to zero."""
    edges = np.arange(len(values) + 1)
    ax.plot([0, len(values)], [-row, -row], color=GRID, lw=0.9, zorder=1)
    ax.stairs(-row + GAIN * values, edges, baseline=-row, fill=True, color=color, alpha=0.14,
              lw=0, zorder=2)
    ax.stairs(-row + GAIN * values, edges, baseline=None, color=color, lw=2.0, zorder=3)


def style_strip(ax, trial, span, labels, ylabel, last):
    """Shared look of the two strip charts: the stimulus bands, the moment the
    fixation input turns off, one labelled row per channel."""
    T = trial["T"]
    rows = len(labels)
    for name, start, stop in trial["phases"]:
        if name.startswith("stimulus"):
            ax.axvspan(start, stop, color=tint(MUTED, 0.9), lw=0, zorder=0)
    ax.plot([trial["go"]] * 2, [0.5, 0.5 - rows], color=TEXT, lw=1.1, zorder=4)
    ax.set_xlim(0, span)
    ax.set_ylim(0.5 - rows, 0.5)
    ax.set_yticks(-np.arange(rows))
    ax.set_yticklabels(labels, fontsize=8.5, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    every = 10 if span <= 85 else 20
    ax.set_xticks(np.arange(0, T, every) + 0.5)
    ax.set_xticklabels([str(t) for t in range(0, T, every)] if last else [], fontsize=8,
                       color=MUTED)
    if last:
        ax.set_xlabel(f"time step ({trial['dt']} ms each)", fontsize=9, color=MUTED)
        ax.xaxis.set_label_coords(0.5 * T / span, -0.16)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # What one unit of signal is, beside the first row.
    ax.plot([T + 1.6] * 2, [0.0, GAIN], color=TEXT, lw=1.3, clip_on=False, solid_capstyle="butt")
    ax.text(T + 2.4, GAIN / 2.0, "1", ha="left", va="center", fontsize=8, color=MUTED, clip_on=False)


def isotonic(values):
    """The non-decreasing sequence closest to `values` in the least-squares sense
    (pool adjacent violators)."""
    blocks = []                                  # [mean, count] of each pooled run
    for value in values:
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (m1, n1), (m2, n2) = blocks[-2], blocks[-1]
            blocks[-2:] = [[(m1 * n1 + m2 * n2) / (n1 + n2), n1 + n2]]
    return np.concatenate([np.full(count, mean) for mean, count in blocks])


def label_phases(ax, trial):
    """Bracket the phases above the input strip and name them on one line, each name
    tied to its bracket by a leader. A phase can be shorter than its name, so the
    names are spread out just enough to keep their order and a clear gap."""
    renderer = ax.figure.canvas.get_renderer()
    line, height, gap = 0.70, 1.10, 9.0
    shown = {"stimulus 1": f"S1 at {trial['direction'][0]:.0f}°",
             "stimulus 2": f"S2 at {trial['direction'][1]:.0f}°"}
    texts, middles, widths = [], [], []
    for name, start, stop in trial["phases"]:
        ax.plot([start + 0.3, stop - 0.3], [line, line], color=MUTED, lw=1.2, clip_on=False,
                solid_capstyle="butt")
        middles.append((start + stop) / 2.0)
        texts.append(ax.text(middles[-1], height, shown.get(name, name), ha="center", va="bottom",
                             fontsize=8.5, color=TEXT, clip_on=False))
        widths.append(texts[-1].get_window_extent(renderer).width)
    # Pixel positions: the closest ones to the bracket centres that leave `gap`
    # between neighbouring names.
    centres = np.array([ax.transData.transform((middle, 0.0))[0] for middle in middles])
    steps = [(left + right) / 2.0 + gap for left, right in zip(widths[:-1], widths[1:])]
    offsets = np.concatenate([[0.0], np.cumsum(steps)])
    placed = isotonic(centres - offsets) + offsets
    for text, middle, pixel in zip(texts, middles, placed):
        x = ax.transData.inverted().transform((pixel, 0.0))[0]
        text.set_x(x)
        ax.plot([middle, x], [line, height - 0.06], color=MUTED, lw=0.7, clip_on=False)


def draw_inputs(ax, trial, span):
    """The six input channels over time, with the phases of the trial."""
    x = trial["x"]
    colors = (MUTED, MODALITY[1], MODALITY[1], MODALITY[2], MODALITY[2], MUTED)
    for row, color in enumerate(colors):
        trace(ax, row, x[:, row], color)
    labels = ["fixation", "modality 1 · sin", "modality 1 · cos", "modality 2 · sin",
              "modality 2 · cos", "rule"]
    style_strip(ax, trial, span, labels, "input channel", last=False)
    label_phases(ax, trial)


def draw_targets(ax, trial, span):
    """The three target outputs, the loss weight per step and the accuracy window."""
    y, weight, T = trial["y"], trial["weight"], trial["T"]
    for row in range(3):
        trace(ax, row, y[:, row], TARGET)
    # Loss weight of the two response outputs (the fixation output carries half).
    base, height = -3.42, 0.84 / 5.0
    edges = np.arange(T + 1)
    ax.stairs(base + height * weight[:, 1], edges, baseline=base, fill=True,
              color=tint(MUTED, 0.6), lw=0, zorder=2)
    ax.plot([0, T], [base, base], color=GRID, lw=0.9, zorder=1)
    for start, stop in ((0, trial["go"]), (trial["go"], T)):
        value = weight[start:stop, 1].max()
        ax.text((start + stop) / 2.0 + 1.0, base + height * value / 2.0 if value > 2 else
                base + height * value + 0.06, f"{value:g}", ha="center",
                va="center" if value > 2 else "bottom", fontsize=8, color=TEXT, zorder=5)
    scored = trial["scored"]
    ax.plot(scored, [-4.0, -4.0], color=TEXT, lw=3.0, solid_capstyle="butt", zorder=3)
    labels = ["fixation", "sin of answer", "cos of answer", "loss weight", "accuracy read"]
    style_strip(ax, trial, span, labels, "target output", last=True)


def note(fig, box, text, width=31):
    ax = fig.add_axes(box, facecolor=SURFACE)
    ax.axis("off")
    wrapped = "\n\n".join(textwrap.fill(paragraph, width) for paragraph in text.split("\n\n"))
    ax.text(0.0, 1.0, wrapped, transform=ax.transAxes, ha="left", va="top", fontsize=8.8,
            color=MUTED, linespacing=1.45)


def plot(data):
    attend, other = data["attend"], 3 - data["attend"]
    width, height = 14.5, 10.0
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)

    def box(left, top, w, h):
        """Axes rectangle from inches: left edge, distance of the top from the top."""
        return [left / width, 1.0 - (top + h) / height, w / width, h / height]

    strip, gap, notes = 4.5, 1.55, 2.2
    lefts = (1.45, 1.45 + strip + gap)
    row = 0.33                                   # height of one strip row, inches
    tops = {"decision": 1.85, "inputs": 4.85, "targets": 4.85 + 6 * row + 0.12}
    span = max(trial["T"] for trial in (data["agree"], data["disagree"])) + 5.0
    titles = {"agree": "Trial 1: the two modalities agree",
              "disagree": "Trial 2: the two modalities disagree"}
    for left, kind in zip(lefts, ("agree", "disagree")):
        trial = data[kind]
        fig.text((left + strip / 2.0) / width, 1.0 - 1.52 / height, titles[kind], ha="center",
                 va="center", fontsize=12, color=TEXT, fontweight="bold")
        draw_ring(fig.add_axes(box(left - 0.25, tops["decision"], 2.1, 2.22), facecolor=SURFACE), trial)
        draw_strengths(fig.add_axes(box(left + 1.95, tops["decision"] + 0.02, 2.6, 2.1),
                                    facecolor=SURFACE), trial)
        draw_inputs(fig.add_axes(box(left, tops["inputs"], strip, 6 * row), facecolor=SURFACE),
                    trial, span)
        draw_targets(fig.add_axes(box(left, tops["targets"], strip, 5 * row), facecolor=SURFACE),
                     trial, span)

    right = lefts[1] + strip + 0.3
    note(fig, box(right, tops["decision"], notes, 2.3),
         f"Answer: the direction of the stimulus that is stronger in modality {attend}.\n\n"
         "Per modality the two strengths are m + c and m − c (m between 0.8 and 1.2; "
         "c = 0.08, 0.16 or 0.32), drawn independently for each modality.\n\n"
         f"Modality {other} therefore favors the other stimulus in half of the trials. Adding "
         "the two modalities gives the right answer in only 75 %.")
    note(fig, box(right, tops["inputs"] - 0.35, notes, 2.4),
         "While a stimulus is on, each modality carries its strength × (sin θ, cos θ). "
         "θ is one of 8 directions; the two stimuli are at least 90° apart. The rule "
         "channel is constant.\n\n"
         "Phase lengths are random: fixation 0.2–0.6 s, each stimulus and delay 1 "
         "0.2–1.6 s, delay 2 0.1–0.3 s, response 0.3–0.7 s.")
    note(fig, box(right, tops["targets"] + 0.05, notes, 2.2),
         "Outputs: fixation, 1 until the fixation input turns off; then (sin, cos) of the "
         "answer.\n\n"
         "Loss: squared error, weight 1 before and 5 during the response (half of it on "
         "the fixation output), none in the first two steps of the trial and of the "
         "response.\n\n"
         "Accuracy: the direction read from (sin, cos), rounded to the 8 directions, over "
         "the last ¾ of the weighted response steps.")

    fig.suptitle(f"Context-dependent delayed decision ({data['task']}): which stimulus was "
                 f"stronger in modality {attend}?", x=lefts[0] / width - 0.07, y=1 - 0.2 / height,
                 ha="left", va="top", fontsize=15, color=TEXT, fontweight="bold")
    fig.text(lefts[0] / width - 0.07, 1 - 0.58 / height,
             "Two stimuli are shown one after the other, each at its own direction and in both "
             "modalities at once. When the fixation input turns off, the network must\npoint to "
             f"the stimulus that was stronger in modality {attend}. Modality {other} has its own "
             "strengths at the same two directions and says nothing about the answer.",
             ha="left", va="top", fontsize=10.5, color=MUTED, linespacing=1.3)
    roles = {attend: "decides the answer", other: "to be ignored"}
    handles = [Patch(facecolor=MODALITY[m], edgecolor="none", label=f"modality {m} ({roles[m]})")
               for m in (1, 2)]
    handles += [Patch(facecolor=TARGET, edgecolor="none", label="target output"),
                Patch(facecolor=tint(MUTED, 0.9), edgecolor="none", label="shaded: a stimulus is on")]
    fig.legend(handles=handles, loc="lower left",
               bbox_to_anchor=(lefts[0] / width - 0.07, 0.38 / height), ncol=4, frameon=False,
               fontsize=9.5, labelcolor=TEXT, handlelength=1.3, columnspacing=2.0)
    fig.text(lefts[0] / width - 0.07, 0.14 / height,
             "Each trial is drawn as a batch of one. In a larger batch every trial runs on to the "
             "end of the longest one, with its response target and loss weight held.",
             ha="left", va="bottom", fontsize=9, color=MUTED)
    return fig


def default_output(task="contextdelaydm1"):
    return HERE / f"{task}_task.png"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw two trials of the context-dependent "
                                                 "delayed decision task: one in which the two "
                                                 "modalities agree and one in which they do not.")
    parser.add_argument("--task", default="contextdelaydm1", choices=sorted(TASKS),
                        help="which modality decides the answer (default contextdelaydm1)")
    parser.add_argument("--seed", type=int, default=13, help="seed of the example trials (default 13)")
    parser.add_argument("--output", type=Path, default=None,
                        help="output image (default: <task>_task.png next to this script)")
    args = parser.parse_args(argv)
    output = args.output or default_output(args.task)
    fig = plot(examples(args.task, args.seed))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {output}")
    return output


if __name__ == "__main__":
    main()
