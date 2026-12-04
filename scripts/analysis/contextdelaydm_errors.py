#!/usr/bin/env python
# coding: utf-8
"""
Where the angle accuracy of a network trained on contextdelaydm1 / contextdelaydm2 is lost.

The task shows two stimuli one after the other, each in two modalities, and asks for the
direction of the stimulus that is stronger in the attended modality (the target). The
angle accuracy of the training log scores a response step as correct when the output
direction rounds to the target's, so an output that favours the target without reaching
its direction is scored like one on the wrong stimulus. This script runs the trained
networks of one run and seed on new trials and separates the two.

Each trial is reduced to the mean of its two direction outputs over the scored steps of
the response (the steps compute_acc scores: the response without its first 100 ms and
without the first quarter of the rest).
Three descriptions of that mean output are used:

    angle from the target   in degrees. The output rounds to the target's direction when
                            this is below half the spacing of the directions (22.5 for 8).
    lean toward a stimulus  where the output falls on the line from the other stimulus's
                            direction (0) to this stimulus's (1). Above 0.5 the output is
                            nearer this stimulus than the other.
    weights                 the output written as weight1 * direction1 + weight2 * direction2,
                            for the trials whose two stimuli are not opposite. The lean
                            toward stimulus 1 is 0.5 + (weight1 - weight2) / 2.

Per rule the log gives three scores

    angle accuracy     the training log's measure, per scored step (net.compute_acc); it is
                       recomputed here and the two numbers are printed together
    rounds to target   the trial's mean output rounds to the target's direction
    nearer target      the trial's mean output is nearer the target than the other
                       stimulus: its lean toward the target is above 0.5

over all trials and split by the strength difference in the attended modality, by the
mean attended strength at each difference (with the two weights), by the angle between
the two stimuli, by the difference in the unattended modality, by which stimulus is the
target and by the steps since fixation went off. Each group of trials also has its share
of all the wrong scored steps. With the strength difference the log also gives the angle
from the target and d-prime: the difference of the mean lean toward stimulus 1 between
the trials where stimulus 1 is the target and those where stimulus 2 is, over the pooled
standard deviation. A least-squares fit of the lean toward the target, with one
intercept per strength difference, gives how far each other variable of a trial moves
it.

    python scripts/analysis/contextdelaydm_errors.py dmpn_contextdelaydm1_20261201_224454_ebc133b7fe23
    python scripts/analysis/contextdelaydm_errors.py <run> --seed 1 --rules bptt --trials 5000
    python scripts/analysis/contextdelaydm_errors.py <run> --validation-set

The trials are new ones (--trials of them, seeded by --trial-seed), the same for every
run and seed. With --validation-set they are the run's own validation set instead, the
trials behind the validation accuracy of its training log: a training seed draws that
set first from a trial generator whose seed the checkpoint stores. On new trials the log
also says how far the angle accuracy of a set of that size varies with the draw.

<run> is a folder under checkpoints/ or a path to one. Nothing is trained and the run is
not modified. Writes <run>_seed<N>.log, .npz (the trial table and the per-trial results
of each rule) and .png to scripts/analysis/contextdelaydm_errors/ (or --output-dir),
replacing the files of an earlier call for the same run and seed. With --validation-set
it writes <run>_seed<N>_validation.log and .npz and no figure: that set is read for its
angle accuracy, and it has too few trials for the panels.
"""
import argparse
import sys
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))  # the training scripts and their _bootstrap
import _bootstrap  # noqa: E402  (puts core/ and scripts/tasks/ on sys.path)
import mpn_tasks  # noqa: E402
import train_mpn  # noqa: E402
from run_logging import rename_active_log, tee_output  # noqa: E402

NAME = Path(__file__).stem
# The saved contextdelaydm1 runs this was written for are listed in
# docs/contextdelaydm1_errors.md. Their networks are in checkpoints/ and their logs in
# log/, under the run's name; their training figures and .npz were moved from figure/ to
# temp_figure/ by utils/move_figures.py. The script reads the networks only.
TASKS = {"contextdelaydm1": 1, "contextdelaydm2": 2}        # task -> attended modality
SMALL = 5e-2    # compute_acc counts a direction output smaller than this as zero
SKIP = 0.25     # share of the response compute_acc leaves unscored at its start
SINCE_GO = (0, 2, 5, 10, 20, 40, 60, 80, 100)   # left edges of the bins of steps since fixation off
MIN_STEPS = 100  # the figure leaves out a bin of the response with fewer steps; the log lists it

# Slots 1 to 3 of the dataviz reference palette, one per rule whichever rules are drawn.
# With a fourth slot some pair is too close for a figure of several panels, so the script
# reads these three rules and no other.
RULE_COLOR = {"bptt": "#257de0", "local_diag_rflo": "#f47230", "local_direct": "#00b894"}
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2"


def unit(directions, prefs):
    """(.., 2) [sin, cos] of the preferred directions with these indices: the order of
    the two direction outputs."""
    angle = np.asarray(prefs)[directions]
    return np.stack([np.sin(angle), np.cos(angle)], axis=-1)


def decode(vector, prefs):
    """Index of the preferred direction a (.., 2) [sin, cos] output rounds to, as
    compute_acc rounds it: a component below SMALL in size counts as zero and the angle
    goes to the nearest preferred direction."""
    vector = np.where(np.abs(vector) < SMALL, 0.0, vector)
    angle = np.mod(np.arctan2(vector[..., 0], vector[..., 1]), 2 * np.pi)
    values = np.append(prefs, 2 * np.pi)
    return np.argmin(np.abs(angle[..., None] - values), axis=-1) % len(prefs)


def trial_table(trial, attend, prefs):
    """Per-trial variables of a batch of contextdelaydm trials, from the generator's own
    record (Trial.meta and Trial.epochs). Times are in steps."""
    meta, epochs = trial.meta, trial.epochs
    size = trial.batch_size

    def steps(value):
        return np.broadcast_to(np.asarray(value), (size,)).astype(int)

    def strengths(stimulus, modality):
        return np.asarray(meta[f"stim{stimulus}_mod{modality}_strs"], dtype=float)

    other = 3 - attend
    (on1, off1), (on2, off2) = epochs["stim1"], epochs["stim2"]
    direction1, direction2 = np.asarray(meta["stim1"]), np.asarray(meta["stim2"])
    turn = np.abs(direction1 - direction2)
    return {
        "direction1": direction1, "direction2": direction2,      # indices into prefs
        "target": np.asarray(meta["resp1"]),
        "target_first": strengths(1, attend) > strengths(2, attend),
        "diff_attended": strengths(1, attend) - strengths(2, attend),
        "diff_unattended": strengths(1, other) - strengths(2, other),
        "mean_attended": (strengths(1, attend) + strengths(2, attend)) / 2,
        "mean_unattended": (strengths(1, other) + strengths(2, other)) / 2,
        "separation": np.rint(np.minimum(turn, len(prefs) - turn) * 360.0 / len(prefs)).astype(int),
        "duration1": steps(off1) - steps(on1), "duration2": steps(off2) - steps(on2),
        "delay": steps(on2) - steps(off1), "go": steps(epochs["go1"][0]),
    }


def make_trials(task_params, attend, n_trials, seed, device, dtype):
    """((inputs, labels, mask), table, prefs): new trials with every period's length
    drawn per trial, as in the training and validation batches."""
    params = deepcopy(task_params)
    params["hp"]["rng"] = np.random.RandomState(seed)
    data, (_, trials, _) = mpn_tasks.generate_trials_wrap(
        params, n_trials, rules=params["rules"], mode_input="random_batch", device=device)
    prefs = mpn_tasks.get_prefs(params["hp"])
    return tuple(d.to(dtype) for d in data), trial_table(trials[0], attend, prefs), prefs


def scored_steps(go, n_steps, dt):
    """(B, T) mask of the steps compute_acc scores. The response starts 100 ms after
    fixation goes off and lasts to the end of the batch; its first quarter is left out."""
    start = go + int(100 / dt)
    start = start + ((n_steps - start) * SKIP).astype(int)
    return np.arange(n_steps)[None, :] >= start[:, None]


def analyse(outputs, table, prefs, dt):
    """Per-step and per-trial results of one network from its (B, T, 3) outputs."""
    direction = np.asarray(outputs)[..., 1:].astype(np.float64)       # (B, T, 2): sin, cos
    scored = scored_steps(table["go"], direction.shape[1], dt)
    first = table["target_first"]
    u1, u2 = unit(table["direction1"], prefs), unit(table["direction2"], prefs)
    gap, scale = u1 - u2, 2 * (1 - (u1 * u2).sum(-1))                 # scale = |u1 - u2|^2
    step_lean1 = 0.5 + (direction * gap[:, None, :]).sum(-1) / scale[:, None]
    mean = (direction * scored[..., None]).sum(1) / scored.sum(1)[:, None]
    lean1 = 0.5 + (mean * gap).sum(-1) / scale
    # mean = weight1 * u1 + weight2 * u2 has one solution unless the two stimuli are opposite.
    cross = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        weight1 = np.where(np.abs(cross) > 1e-9, (mean[:, 0] * u2[:, 1] - mean[:, 1] * u2[:, 0]) / cross, np.nan)
        weight2 = np.where(np.abs(cross) > 1e-9, (u1[:, 0] * mean[:, 1] - u1[:, 1] * mean[:, 0]) / cross, np.nan)
        cosine = (mean * np.where(first[:, None], u1, u2)).sum(-1) / np.linalg.norm(mean, axis=-1)
    correct = decode(direction, prefs) == table["target"][:, None]
    return {
        "scored": scored, "scored_count": scored.sum(1), "wrong_count": (scored & ~correct).sum(1),
        "step_correct": correct,
        "step_nearer": (step_lean1 > 0.5) == first[:, None],
        "mean_output": mean,
        "rounds_to": decode(mean, prefs),
        "lean_first": lean1,
        "lean_target": np.where(first, lean1, 1 - lean1),
        "angle_target": np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))),     # NaN for a zero output
        "weight_target": np.where(first, weight1, weight2), "weight_other": np.where(first, weight2, weight1),
    }


def scores(result, table, select=None):
    """(trials, angle accuracy, rounds to target, nearer target, mean lean toward the
    target, share of all the wrong scored steps) of the selected trials."""
    select = np.ones(len(table["target"]), dtype=bool) if select is None else select
    if not select.any():
        return (0,) + (float("nan"),) * 4 + (0.0,)
    lean = result["lean_target"][select]
    wrong, every_wrong = result["wrong_count"][select].sum(), result["wrong_count"].sum()
    return (int(select.sum()),
            float(1 - wrong / result["scored_count"][select].sum()),
            float((result["rounds_to"][select] == table["target"][select]).mean()),
            float((lean > 0.5).mean()), float(lean.mean()),
            float(wrong / every_wrong) if every_wrong else 0.0)


def subset_spread(result, size, draws=2000, seed=0):
    """(standard deviation, 5th percentile, 95th percentile) of the angle accuracy over
    `draws` random sets of `size` of the trials, drawn with replacement."""
    index = np.random.RandomState(seed).randint(0, len(result["scored_count"]), size=(draws, size))
    accuracy = 1 - result["wrong_count"][index].sum(1) / result["scored_count"][index].sum(1)
    return (float(accuracy.std()), *(float(value) for value in np.quantile(accuracy, [0.05, 0.95])))


def dprime(result, table, select):
    """Difference of the mean lean toward stimulus 1 between the selected trials where
    stimulus 1 is the target and those where stimulus 2 is, over the pooled standard
    deviation."""
    first = table["target_first"]
    high, low = result["lean_first"][select & first], result["lean_first"][select & ~first]
    if len(high) < 2 or len(low) < 2:
        return float("nan")
    return float((high.mean() - low.mean()) / np.sqrt((high.var() + low.var()) / 2))


def quantile_groups(values, n_groups=5):
    """[(label, mask)] splitting the trials into groups of about equal size by `values`."""
    edges = np.quantile(values, np.linspace(0, 1, n_groups + 1))
    index = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, n_groups - 1)
    return [(f"{values[index == k].min():.2f} to {values[index == k].max():.2f}", index == k)
            for k in range(n_groups) if (index == k).any()]


def level_groups(values, fmt="{:g}"):
    """[(label, mask)] for a variable with a few distinct values."""
    rounded = np.round(values, 2)
    return [(fmt.format(level), rounded == level) for level in np.unique(rounded)]


def lean_fit(result, table):
    """Least squares of the lean toward the target on the trial's other variables, with
    one intercept per strength difference. Returns ([(name, coefficient, its standard
    error, change of the lean as the variable goes from its 5th to its 95th percentile,
    standard error of that change)], R2)."""
    first = table["target_first"]
    centred = table["mean_attended"] - table["mean_attended"].mean()
    variables = [
        ("target shown first", first.astype(float)),
        ("duration of the target (steps)", np.where(first, table["duration1"], table["duration2"]).astype(float)),
        ("duration of the other stimulus (steps)", np.where(first, table["duration2"], table["duration1"]).astype(float)),
        ("delay between the stimuli (steps)", table["delay"].astype(float)),
        ("unattended difference toward the target", np.where(first, 1, -1) * table["diff_unattended"]),
        ("mean attended strength", centred),
        ("mean attended strength, squared distance from its average", centred ** 2),
        ("mean unattended strength", table["mean_unattended"] - table["mean_unattended"].mean()),
    ]
    levels = [mask.astype(float) for _, mask in level_groups(np.abs(table["diff_attended"]))]
    design = np.column_stack(levels + [values for _, values in variables])
    coefficient, *_ = np.linalg.lstsq(design, result["lean_target"], rcond=None)
    residual = result["lean_target"] - design @ coefficient
    covariance = residual.var(ddof=design.shape[1]) * np.linalg.pinv(design.T @ design)
    rows = []
    for k, (name, values) in enumerate(variables, start=len(levels)):
        low, high = np.quantile(values, [0.05, 0.95])
        error = float(np.sqrt(covariance[k, k]))
        rows.append((name, float(coefficient[k]), error, float(coefficient[k] * (high - low)),
                     error * float(high - low)))
    return rows, float(1 - residual.var() / result["lean_target"].var())


def since_go(result, table):
    """[(first step of the bin, steps, angle accuracy, nearer target)] over every response
    step, binned by the steps since fixation went off. The first bins hold steps the
    angle accuracy does not score."""
    lag = np.arange(result["scored"].shape[1])[None, :] - table["go"][:, None]
    rows = []
    for low, high in zip(SINCE_GO, SINCE_GO[1:] + (np.inf,)):
        inside = (lag >= low) & (lag < high)
        if inside.any():
            rows.append((low, int(inside.sum()), float(result["step_correct"][inside].mean()),
                         float(result["step_nearer"][inside].mean())))
    return rows


def report(label, library, result, table, n_valid=None):
    """Print every table of one rule; return the rows the figure draws. `n_valid` is the
    size of the run's validation set, when these are other trials and more of them."""
    target, opposite = table["target"], table["separation"] == 180
    everything = np.ones(len(target), dtype=bool)
    n, angle, rounds, nearer, _, _ = scores(result, table)
    other = np.where(table["target_first"], table["direction2"], table["direction1"])
    hit, near = result["rounds_to"] == target, result["lean_target"] > 0.5
    print(f"\n══ {label} ══")
    print(f"  angle accuracy per scored step: {library:.4f} from compute_acc, {angle:.4f} recomputed here "
          f"(difference {abs(library - angle):.1e})")
    if n_valid:
        spread, low, high = subset_spread(result, n_valid)
        print(f"  on random sets of {n_valid} of these trials, the size of the run's validation set: standard "
              f"deviation {spread:.3f}, 5% to 95% of the sets {low:.3f} to {high:.3f}")
    print(f"  per trial, from its mean output over the scored steps ({n} trials):")
    print(f"    rounds to the target's direction                           {rounds:.3f}")
    print(f"    nearer the target, does not round to it                    {float((near & ~hit).mean()):.3f}")
    print(f"    nearer the other stimulus, does not round to the target    {float((~near & ~hit).mean()):.3f}")
    print(f"    (nearer the target than the other stimulus: {nearer:.3f}; rounds to the other stimulus's direction: "
          f"{float((result['rounds_to'] == other).mean()):.3f}, to neither: "
          f"{float((~hit & (result['rounds_to'] != other)).mean()):.3f})")

    def table_of(title, groups, extra=None):
        """One row of scores per (name, mask). `extra` adds columns: their two header
        lines, mask -> values, and the format of the values."""
        print(f"  {title}")
        print(f"    {'':<26} {'trials':>7} {'angle acc':>10} {'rounds to':>10} {'nearer':>8} {'lean to':>8} "
              f"{'share of':>12}" + ("" if extra is None else extra[0]))
        print(f"    {'':<26} {'':>7} {'':>10} {'target':>10} {'target':>8} {'target':>8} {'wrong steps':>12}"
              + ("" if extra is None else extra[1]))
        rows = []
        for name, mask in groups:
            row = scores(result, table, mask)
            more = () if extra is None else tuple(float(value) for value in extra[2](mask))
            print(f"    {name:<26} {row[0]:>7d} {row[1]:>10.3f} {row[2]:>10.3f} {row[3]:>8.3f} {row[4]:>8.3f} "
                  f"{row[5]:>12.3f}" + ("" if extra is None else extra[3].format(*more)))
            rows.append((name, *row, *more))
        return rows

    def angles(mask):
        return (dprime(result, table, mask), *np.nanquantile(result["angle_target"][mask], [0.5, 0.95]))

    def weights(mask):
        mask = mask & ~opposite
        if not mask.any():
            return float("nan"), float("nan")
        return result["weight_target"][mask].mean(), result["weight_other"][mask].mean()

    levels = level_groups(np.abs(table["diff_attended"]))
    by_difference = table_of(
        "by the size of the strength difference in the attended modality (d-prime of the lean; angle of the mean "
        "output from the target's direction, degrees):", levels,
        extra=(f" {'d-prime':>8} {'angle,':>8} {'angle,':>8}", f" {'':>8} {'median':>8} {'95%':>8}",
               angles, " {:>8.1f} {:>8.1f} {:>8.1f}"))
    fifths = [("all", everything)] + quantile_groups(table["mean_attended"])
    rows = table_of(
        "by the mean strength in the attended modality (fifths of the trials) at each strength difference; the "
        "weights of the mean output on the two stimulus directions are over the trials whose stimuli are not opposite:",
        [(f"{level:<6} {name}", level_mask & mask) for level, level_mask in levels for name, mask in fifths],
        extra=(f" {'weight on':>10} {'weight on':>10}", f" {'target':>10} {'other':>10}", weights,
               " {:>10.3f} {:>10.3f}"))
    keys = [(level, name) for level, _ in levels for name, _ in fifths]
    by_strength = [key + row[1:] for key, row in zip(keys, rows)]
    table_of("by the angle between the two stimuli (degrees):", level_groups(table["separation"]))
    toward = np.where(table["target_first"], 1, -1) * table["diff_unattended"]
    table_of("by the difference in the unattended modality, counted toward the target:",
             level_groups(toward, "{:+g}"))
    table_of("by which stimulus is the target:",
             [("first", table["target_first"]), ("second", ~table["target_first"])])

    fit, explained = lean_fit(result, table)
    print(f"  least-squares fit of the lean toward the target, one intercept per strength difference "
          f"(R2 {explained:.3f}):")
    print(f"    {'':<58} {'per unit':>10} {'s.e.':>8} {'5% to 95%':>10}")
    for name, coefficient, error, change, _ in fit:
        print(f"    {name:<58} {coefficient:>+10.4f} {error:>8.4f} {change:>+10.3f}")

    course = since_go(result, table)
    print("  by the steps since fixation went off (every response step):")
    print(f"    {'from step':>10} {'steps':>9} {'angle acc':>10} {'nearer target':>14}")
    for low, count, correct, near in course:
        print(f"    {low:>10d} {count:>9d} {correct:>10.3f} {near:>14.3f}")
    return {"by_difference": by_difference, "by_strength": by_strength, "fit": fit, "since_go": course}


def plot(path, title, rules, results, summaries, table, limit):
    """Seven panels. Top: the angle accuracy and the share of trials nearer the target by
    strength difference, the angle of the output from the target, and the angle accuracy
    at the smallest difference by mean strength. Bottom: the fit of the lean, the angle
    accuracy through the response, and the two weights at the smallest difference by mean
    strength. `limit` is the largest angle from the target that still rounds to it."""
    labels = {rule: train_mpn.RULE_LABEL.get(rule, rule) for rule in rules}
    offsets = np.linspace(-0.18, 0.18, len(rules)) if len(rules) > 1 else np.zeros(1)
    fig = plt.figure(figsize=(19.5, 9.0), facecolor=SURFACE)
    lefts, width, height, upper, lower = (0.045, 0.295, 0.545, 0.795), 0.19, 0.30, 0.56, 0.10

    def panel(left, bottom, heading, xlabel, ylabel, right=None):
        ax = fig.add_axes((left, bottom, (left + width if right is None else right) - left, height))
        ax.set_facecolor(SURFACE)
        ax.set_title(heading, fontsize=10.5, color=TEXT, loc="left")
        ax.set_xlabel(xlabel, fontsize=9.5, color=TEXT)
        ax.set_ylabel(ylabel, fontsize=9.5, color=TEXT)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        return ax

    def marks(rule, hollow=False):
        color = RULE_COLOR[rule]
        return dict(color=color, lw=1.2 if hollow else 1.8, marker="o", ms=6.5, mew=1.4,
                    mfc=SURFACE if hollow else color, mec=color if hollow else SURFACE,
                    label=None if hollow else labels[rule])

    def ticks(ax, names, room=0.0):
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names)
        ax.set_xlim(-0.5, len(names) - 0.5 + room)

    levels = [row[0] for row in summaries[rules[0]]["by_difference"]]
    difference = "strength difference in the attended modality"
    for left, column, heading, ylabel in (
            (lefts[0], 2, "Angle accuracy, the training log's measure", "share of the scored steps"),
            (lefts[1], 4, "Trials whose output is nearer the target", "share of the trials")):
        ax = panel(left, upper, heading, difference, ylabel)
        for rule in rules:
            ax.plot([row[column] for row in summaries[rule]["by_difference"]], **marks(rule))
        ticks(ax, levels)
        ax.set_ylim(0.0, 1.04)
    handles, names = ax.get_legend_handles_labels()

    ax = panel(lefts[2], upper, "Angle of the output from the target's direction", difference,
               "degrees (median, middle 90% of trials)")
    masks = [mask for _, mask in level_groups(np.abs(table["diff_attended"]))]
    for offset, rule in zip(offsets, rules):
        low, middle, high = np.array([np.nanquantile(results[rule]["angle_target"][mask], [0.05, 0.5, 0.95])
                                      for mask in masks]).T
        ax.vlines(np.arange(len(masks)) + offset, low, high, color=RULE_COLOR[rule], lw=1.8)
        ax.plot(np.arange(len(masks)) + offset, middle, ls="none", **marks(rule))
    ax.axhline(limit, color=MUTED, lw=0.8)
    ax.annotate("rounds to the\ntarget below\nthis line", (len(masks) - 0.6, limit), xytext=(0, -4),
                textcoords="offset points", ha="left", va="top", fontsize=8, color=MUTED)
    ticks(ax, levels, room=0.8)
    ax.set_ylim(bottom=0.0)

    def at_smallest(rule):
        return [row for row in summaries[rule]["by_strength"] if row[0] == levels[0] and row[1] != "all"]

    strength = "mean attended strength (fifths of the trials)"
    fifths = [row[1].replace(" to ", " to\n") for row in at_smallest(rules[0])]
    ax = panel(lefts[3], upper, f"At difference {levels[0]}: angle accuracy", strength, "share of the scored steps")
    for rule in rules:
        ax.plot([row[3] for row in at_smallest(rule)], **marks(rule))
    ticks(ax, fifths)
    ax.set_ylim(0.0, 1.04)

    ax = panel(lefts[3], lower, f"At difference {levels[0]}: weights on the two directions", strength,
               "weight (stimuli not opposite)")
    for column, hollow, text in ((8, False, "target's\ndirection"), (9, True, "other stimulus's\ndirection")):
        for rule in rules:
            ax.plot([row[column] for row in at_smallest(rule)], **marks(rule, hollow))
        ax.annotate(text, (len(fifths) - 0.75, np.mean([at_smallest(rule)[-1][column] for rule in rules])),
                    ha="left", va="center", fontsize=8, color=MUTED)
    ticks(ax, fifths, room=1.3)

    ax = panel(0.17, lower, "Change of the lean toward the target as a variable goes from its 5th to 95th percentile",
               "change of the lean (least squares, ±2 s.e.)", "", right=lefts[1] + width)
    variables = [row[0] for row in summaries[rules[0]]["fit"]]
    rows = np.arange(len(variables))[::-1]
    for offset, rule in zip(offsets, rules):
        change, error = np.array([(row[3], 2 * row[4]) for row in summaries[rule]["fit"]]).T
        ax.hlines(rows - offset, change - error, change + error, color=RULE_COLOR[rule], lw=1.8)
        ax.plot(change, rows - offset, ls="none", **marks(rule))
    ax.axvline(0.0, color=MUTED, lw=0.8)
    ax.set_yticks(rows)
    ax.set_yticklabels([name.replace(", squared", ",\nsquared") for name in variables])
    ax.grid(axis="y", visible=False)

    ax = panel(lefts[2], lower, "Angle accuracy through the response",
               "steps since fixation went off (start of the bin)", "share of the steps")
    for rule in rules:
        ax.plot([row[2] for row in summaries[rule]["since_go"] if row[1] >= MIN_STEPS], **marks(rule))
    ticks(ax, [str(row[0]) for row in summaries[rules[0]]["since_go"] if row[1] >= MIN_STEPS])
    ax.set_ylim(0.0, 1.04)

    fig.suptitle(title, fontsize=11.5, color=TEXT, x=0.012, y=0.985, ha="left", va="top")
    fig.legend(handles, names, title="rule that trained the network", loc="upper right",
               bbox_to_anchor=(0.99, 0.995), ncol=len(names), frameon=False, fontsize=9.5, title_fontsize=9.5,
               labelcolor=TEXT)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved figure: {path}")


def find_run(run):
    """The run folder: a path, or a folder name under checkpoints/."""
    for candidate in (Path(run).expanduser(), _bootstrap.ROOT / "checkpoints" / run):
        if candidate.is_dir():
            return candidate.resolve()
    raise SystemExit(f"no run folder {run!r} (looked for the path and under checkpoints/)")


@torch.no_grad()
def run_network(net, inputs, chunk):
    return torch.cat([train_mpn.forward_outputs(net, inputs[start:start + chunk])
                      for start in range(0, len(inputs), chunk)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run folder: a name under checkpoints/ or a path")
    parser.add_argument("--seed", type=int, default=0, help="training seed of the networks (default 0)")
    parser.add_argument("--rules", nargs="+", choices=list(RULE_COLOR), default=list(RULE_COLOR),
                        help="rules to read; default: those of the three that the run saved")
    parser.add_argument("--trials", type=int, default=20000, help="new trials (default 20000)")
    parser.add_argument("--trial-seed", type=int, default=0,
                        help="seed of the trial generator (default 0, whatever --seed is)")
    parser.add_argument("--validation-set", action="store_true",
                        help="use the run's own validation set in place of new trials (--trials and "
                             "--trial-seed are not used); writes <run>_seed<N>_validation.log and .npz, "
                             "no figure")
    parser.add_argument("--chunk", type=int, default=1000, help="trials per forward pass (default 1000)")
    parser.add_argument("--device", default=None, help="default: cuda when available, else cpu")
    parser.add_argument("--output-dir", type=Path, default=HERE / NAME)
    args = parser.parse_args(argv)

    run_dir = find_run(args.run)
    folder = run_dir / f"seed{args.seed}"
    rules = list(dict.fromkeys(args.rules))
    paths = {rule: folder / f"{rule}.pt" for rule in rules if (folder / f"{rule}.pt").is_file()}
    if not paths:
        raise SystemExit(f"no checkpoint of {', '.join(args.rules)} in {folder}")
    checkpoint = torch.load(next(iter(paths.values())), map_location="cpu", weights_only=False)
    task_params = checkpoint.get("task_params") or {}
    task_rules = list(task_params.get("rules", []))
    if len(task_rules) != 1 or task_rules[0] not in TASKS:
        raise SystemExit(f"{run_dir.name} was trained on {task_rules or 'another kind of task'}; "
                         f"this analysis reads one of {', '.join(TASKS)} trained alone")
    if task_params["hp"]["in_out_mode"] != "low_dim" or task_params["hp"]["loss_type"] != "lsq":
        raise SystemExit("this analysis needs the low_dim outputs (fixation, sin, cos) trained with the MSE loss")
    ruleset, attend = task_rules[0], TASKS[task_rules[0]]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = next(value.dtype for value in checkpoint["state_dict"].values() if value.is_floating_point())
    stem = f"{run_dir.name}_seed{args.seed}"
    n_valid = (checkpoint.get("train_params") or {}).get("valid_n_batch")
    n_trials, trial_seed, trials_are = args.trials, args.trial_seed, f"{args.trials} new trials"
    if args.validation_set:
        # run_seed seeds a trial generator with hp['seed'] and draws the validation set from
        # it first, unless --input-normalize drew its sample of inputs before.
        if n_valid is None or "seed" not in task_params["hp"]:
            raise SystemExit("--validation-set needs a checkpoint that stores the size of the validation set "
                             "(train_params) and the seed of the trial generator")
        if (checkpoint.get("net_params") or {}).get("input_normalize"):
            raise SystemExit("--validation-set cannot rebuild the validation set of a run with --input-normalize: "
                             "its trial generator drew the sample for the input statistics first")
        n_trials, trial_seed, stem = int(n_valid), int(task_params["hp"]["seed"]), f"{stem}_validation"
        trials_are = f"the {n_trials} trials of the run's validation set"

    with tee_output(NAME, log_dir=args.output_dir):
        (args.output_dir / f"{stem}.log").unlink(missing_ok=True)
        log_path = rename_active_log(stem)
        (inputs, labels, mask), table, prefs = make_trials(
            task_params, attend, n_trials, trial_seed, device, dtype)
        hp = task_params["hp"]
        n_scored = scored_steps(table["go"], inputs.shape[1], hp["dt"]).sum(1)
        print(f"Run: {run_dir.name}  |  seed {args.seed}  |  task {ruleset} (attended modality {attend})  |  "
              f"device: {device}")
        for rule in rules:
            if rule not in paths:
                print(f"No checkpoint of {rule} in {folder}: left out")
        print(f"Trials: {trials_are} of {inputs.shape[1]} steps (trial seed {trial_seed}, every "
              f"period's length drawn per trial), dt {hp['dt']} ms, {hp['n_eachring']} directions, "
              f"input noise {hp['sigma_x']:g}")
        print(f"  steps: stimulus 1 {table['duration1'].min()} to {table['duration1'].max()}, delay "
              f"{table['delay'].min()} to {table['delay'].max()}, stimulus 2 {table['duration2'].min()} to "
              f"{table['duration2'].max()}, fixation off at {table['go'].min()} to {table['go'].max()}; "
              f"a trial has {n_scored.min()} to {n_scored.max()} scored steps")

        results, summaries, library = {}, {}, {}
        for rule, path in paths.items():
            net = train_mpn.load_net(path, device=device, dtype=dtype)
            outputs = run_network(net, inputs, args.chunk)
            library[rule] = float(net.compute_acc(outputs.float(), labels.float(), mask.float(), inputs.float(),
                                                  mode="angle", isvalid=False)[0])
            results[rule] = analyse(outputs.cpu().numpy(), table, prefs, hp["dt"])
            summaries[rule] = report(train_mpn.RULE_LABEL.get(rule, rule), library[rule], results[rule], table,
                                     n_valid if n_valid and n_valid < n_trials else None)
            del net, outputs

        saved = {f"trial/{key}": value for key, value in table.items()}
        saved["trial/scored_steps"] = n_scored
        for rule, result in results.items():
            saved[f"{rule}/library_angle_accuracy"] = library[rule]
            saved[f"{rule}/step_accuracy"] = 1 - result["wrong_count"] / result["scored_count"]
            saved.update({f"{rule}/{key}": result[key] for key in (
                "mean_output", "rounds_to", "lean_first", "lean_target", "angle_target", "weight_target",
                "weight_other")})
            saved[f"{rule}/since_go"] = np.array(summaries[rule]["since_go"], dtype=float)
        np.savez(log_path.with_suffix(".npz"), prefs=np.asarray(prefs), rules=np.array(list(paths)),
                 run=run_dir.name, seed=args.seed, ruleset=ruleset, trial_seed=trial_seed,
                 n_steps=inputs.shape[1], **saved)
        print(f"\nSaved per-trial results: {log_path.with_suffix('.npz')}")
        if not args.validation_set:
            plot(log_path.with_suffix(".png"),
                 f"{ruleset}: where the angle accuracy is lost\n"
                 f"{run_dir.name}, seed {args.seed}, {trials_are}", list(paths), results, summaries, table,
                 180.0 / len(prefs))


if __name__ == "__main__":
    main()
