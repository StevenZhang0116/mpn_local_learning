#!/usr/bin/env python
# coding: utf-8
"""
Which Hebbian writes must carry credit back to the input embedding?

Under a local rule the embedding learns from the loss of the same time step only. BPTT
also credits it for what its output wrote into the modulation matrices at earlier
steps. This script measures which of those writes matter. The MP layers and the readout
are trained by the local rule exactly as in train_mpn.py; only the embedding's gradient
is replaced. It is taken by autograd through the unrolled network, in which each factor
of each MP layer's write

    M <- lam * M + eta * post pre^T

is either kept in the graph or detached. A condition names the factors it keeps:

    none        nothing: the same-time three-factor rule (what --input-mode match runs)
    all         everything: the BPTT embedding gradient (what --input-mode exact runs)
    m1          both factors of MP layer 1's write, every other write detached
    m2          both factors of MP layer 2's write
    m1_pre      only the presynaptic factor of layer 1's write
    m2_post     only the postsynaptic factor of layer 2's write
    m1+m2_pre   '+' joins any of the above

Layers are counted from 1, as in the network printout. Every condition starts from the
same weights and sees the same batches as a train_mpn.py run with the same seed, so the
curves can be compared with each other and with the saved train_mpn.py runs listed at
REFERENCE below. A `bptt` entry in --rules is left untouched and is the same in every
condition.

    python scripts/analysis/embedding_credit_paths.py
    python scripts/analysis/embedding_credit_paths.py --paths m1_pre m1_post --steps 6000

Arguments other than --paths, --output-dir and --no-check are passed to train_mpn.py and
override REFERENCE below (the setting of those saved runs); --input-mode is ignored.

Before training, one batch checks the two ends: `all` must give BPTT's embedding gradient
and `none` the local pass's own. The second holds for the exact_spatial global signal;
with another learning signal pass --no-check.

Writes <name>.log, <name>.npz and <name>.png to scripts/analysis/embedding_credit_paths/
(or --output-dir), where <name> is embedding_credit_paths_<time>_<pid>.
"""
import argparse
import dataclasses
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))  # the training scripts and their _bootstrap
import _bootstrap  # noqa: E402,F401  (puts core/ and scripts/tasks/ on sys.path)
import mpn  # noqa: E402
import train_common as tc  # noqa: E402
import train_mpn  # noqa: E402
from run_logging import tee_output  # noqa: E402

NAME = Path(__file__).stem

# The setting of the saved dense two-hop runs, which differ in --input-mode (seed 0, bptt
# trained alongside). Their figures and .npz were moved from figure/ to temp_figure/ by
# utils/move_figures.py; the logs are in log/ and the networks in checkpoints/, under the
# same names:
#   dmpn_twohop_K8_d15_20261125_010212_ad9b6ab4c171   match, 15000 steps (`none` repeats it)
#   dmpn_twohop_K8_d15_20261125_172129_eb0aa7ba9f01   exact, 15000 steps (`all` repeats it)
#   dmpn_twohop_K8_d15_20261126_230619_882d63c18804   diag_mtrace, 15000 steps
#   dmpn_twohop_K8_d15_20261127_152301_f618b77989a7   diag_mtrace, 30000 steps, seeds 0 and 1
# Command-line arguments come after these.
REFERENCE = (
    "--task twohop_K8_d15 --hidden 128 128 --no-residual --eta 0.3 --lam 0.99 "
    "--lr-schedule constant --mp-input-routing dense --mp-weight-init-scale active_fanin "
    "--local-bias-mode exact --cross-layer-steps 0 "
    "--rules local_direct local_diag_rflo --steps 4000 --runs 1 --seed 0"
).split()

FACTORS = ("pre", "post")

# Categorical slots of the dataviz reference palette, in their fixed order: one per
# condition. Text and axes stay in ink.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2"


def parse_paths(name, n_layers):
    """The (layer index, factor) pairs the condition `name` keeps in the graph."""
    if name == "none":
        return frozenset()
    if name == "all":
        return frozenset((layer, factor) for layer in range(n_layers) for factor in FACTORS)
    kept = set()
    for term in name.split("+"):
        match = re.fullmatch(r"m([1-9]\d*)(?:_(pre|post))?", term)
        if match is None or int(match.group(1)) > n_layers:
            raise ValueError(
                f"unknown write {term!r} in condition {name!r}: use none, all, or '+'-joined "
                f"m<layer> / m<layer>_pre / m<layer>_post with layer 1..{n_layers}")
        factors = FACTORS if match.group(2) is None else (match.group(2),)
        kept.update((int(match.group(1)) - 1, factor) for factor in factors)
    return frozenset(kept)


class EmbeddingPathNet(mpn.DeepMultiPlasticNet):
    """A deep MPN whose local rules take the embedding gradient from autograd, with the
    write factors in `kept` left in the graph and the others detached."""
    label = "none"
    kept = frozenset()

    def keep(self, name):
        self.label, self.kept = name, parse_paths(name, len(self.mp_layers))
        return self

    @property
    def resolved_input_mode(self):
        if self.learning_rule == "bptt":
            return super().resolved_input_mode
        return f"autograd with writes kept: {self.label}"

    def embedding_gradients(self, inputs, labels, masks,
                            loss_and_grad=mpn.masked_mse_loss_and_output_grad):
        """{'W_in': .., 'b_in': ..} by autograd through the unrolled forward. The loop is
        network_step's, except for the detached write factors."""
        params = {key: value for key, value in self._trainable_params().items()
                  if key in ("W_in", "b_in")}
        inputs = self._standardize_input(inputs)
        self.reset_state(B=inputs.shape[0])
        outputs = []
        with torch.enable_grad():
            for t in range(inputs.shape[1]):
                output, _, _, posts, pres = self._forward_stack(inputs[:, t, :], seq_idx=t)
                outputs.append(output)
                for index, layer in enumerate(self.mp_layers):
                    pre, post = pres[index], posts[index]
                    layer.update_M_matrix(
                        pre if (index, "pre") in self.kept else pre.detach(),
                        post if (index, "post") in self.kept else post.detach())
            loss, _ = loss_and_grad(torch.stack(outputs, dim=1), labels, masks)
            grads = torch.autograd.grad(loss, list(params.values()))
        return {key: grad.detach() for key, grad in zip(params, grads)}

    def _apply_input_mode(self, grads, inputs, labels, masks, **kwargs):
        if self.learning_rule != "bptt" and self._has_trainable_embed():
            loss_kw = {key: kwargs[key] for key in ("loss_and_grad",) if key in kwargs}
            grads.update(self.embedding_gradients(inputs, labels, masks, **loss_kw))
        return grads


def training_config(arguments):
    """The RunConfig train_mpn.py builds for `arguments`, without training."""
    captured = []
    run_experiment, argv = tc.run_experiment, sys.argv
    tc.run_experiment, sys.argv = captured.append, ["train_mpn.py", *arguments]
    try:
        train_mpn.main()
    finally:
        tc.run_experiment, sys.argv = run_experiment, argv
    return dataclasses.replace(captured[0], save_nets=False)


def initial_network(cfg):
    """(net, batch, loss_kw): the network at the first seed's initial weights, one training
    batch and the task's loss, as train_common.run_seed sets them up."""
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    task_params, train_params, net_params = cfg.task.init_params(*cfg.build_params())
    net = EmbeddingPathNet(net_params, verbose=False).to(cfg.device).to(cfg.dtype)
    net.learning_rule = "local_direct"
    batch = cfg.task.train_batch(task_params, train_params, cfg.batch, cfg.device, cfg.dtype)
    loss = getattr(cfg.task, "loss_and_grad", None)
    return net, batch, ({} if loss is None else {"loss_and_grad": loss})


def check_gradients(net, batch, loss_kw):
    """Compare the two ends with the gradients they must reproduce."""
    references = {"all": ("BPTT", net.bptt_gradients(*batch, **loss_kw)),
                  "none": ("the local pass", net.local_direct_gradients(*batch, **loss_kw))}
    for name, (source, reference) in references.items():
        for key, grad in net.keep(name).embedding_gradients(*batch, **loss_kw).items():
            gap = float((grad - reference[key]).norm() / reference[key].norm())
            print(f"  check  {name:<4} vs {source:<14} {key:<4} relative difference {gap:.1e}")
            if not gap < 1e-4:
                raise SystemExit(f"condition {name!r} does not reproduce {source} for {key}")


def train(cfg, names, record_steps):
    """results[condition][rule][split] -> one curve per seed, from train_common.run_seed."""
    results = {}
    for name in names:
        condition = dataclasses.replace(
            cfg, net_factory=lambda net_params, verbose, name=name:
            EmbeddingPathNet(net_params, verbose=False).keep(name))
        results[name] = {rule: {} for rule in cfg.rules_to_run}
        for seed in range(cfg.seed, cfg.seed + cfg.n_runs):
            print(f"\n══ writes kept: {name}   (seed {seed}) ══", flush=True)
            curves, _ = tc.run_seed(condition, seed, record_steps)
            for rule, splits in curves.items():
                for split, series in splits.items():
                    results[name][rule].setdefault(split, []).append(series)
    return results


def shown_splits(results):
    """The validation curves to report: one per query kind when the task has kinds."""
    splits = next(iter(next(iter(results.values())).values()))
    kinds = [split for split in splits if split.startswith("valid_")]
    return kinds or ["valid"]


def summarize(cfg, record_steps, results, window=10, level=0.99):
    """Mean of the last `window` records and, for accuracies, the first record at `level`."""
    steps = np.asarray(record_steps)
    print(f"\nValidation, mean over the last {window} records (seeds averaged); "
          f"in brackets the first step at or above {level:g} for each seed")
    for split in shown_splits(results):
        accuracy = split != "valid" or cfg.metric == "accuracy"
        print(f"  {split}")
        for name, by_rule in results.items():
            cells = []
            for rule in cfg.rules_to_run:
                curves = np.asarray(by_rule[rule][split], dtype=float)
                cell = f"{cfg.rule_label.get(rule, rule)} {np.nanmean(curves[:, -window:]):.3f}"
                if accuracy:
                    reached = [str(steps[row >= level][0]) if (row >= level).any() else "never"
                               for row in curves]
                    cell += f" [{', '.join(reached)}]"
                cells.append(cell)
            print(f"    {name:<16} " + "   ".join(cells))


def save(path, cfg, arguments, record_steps, results):
    arrays = {f"{name}/{rule}/{split}": np.asarray(series, dtype=float)
              for name, by_rule in results.items()
              for rule, splits in by_rule.items() for split, series in splits.items()}
    np.savez(path, record_steps=np.asarray(record_steps), conditions=np.array(list(results)),
             rules=np.array(cfg.rules_to_run), train_arguments=np.array(arguments), **arrays)
    print(f"Saved curves: {path}")


def plot(path, cfg, record_steps, results):
    """One panel per validation curve (rows) and rule (columns); one line per condition,
    the mean over seeds."""
    splits, rules = shown_splits(results), cfg.rules_to_run
    fig, axes = plt.subplots(len(splits), len(rules), squeeze=False, sharex=True, sharey="row",
                             figsize=(1.2 + 4.6 * len(rules), 1.4 + 2.9 * len(splits)),
                             facecolor=SURFACE)
    chance = getattr(cfg.task, "n_symbols", None)
    for row, split in enumerate(splits):
        accuracy = split != "valid" or cfg.metric == "accuracy"
        for column, rule in enumerate(rules):
            ax = axes[row, column]
            ax.set_facecolor(SURFACE)
            for color, (name, by_rule) in zip(COLORS, results.items()):
                ax.plot(record_steps, np.nanmean(np.asarray(by_rule[rule][split], dtype=float), axis=0),
                        color=color, lw=1.6, label=name)
            if accuracy and chance:
                ax.axhline(1.0 / chance, color=MUTED, lw=0.8, ls=(0, (4, 3)))
                if column == 0:
                    ax.annotate("chance", (record_steps[-1], 1.0 / chance), xytext=(0, -3),
                                textcoords="offset points", ha="right", va="top", fontsize=8,
                                color=MUTED)
            if accuracy:
                ax.set_ylim(0.0, 1.04)
            else:
                ax.set_yscale("log")
            ax.grid(color=GRID, lw=0.6)
            ax.tick_params(colors=MUTED, labelsize=8.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            if row == 0:
                ax.set_title(f"MP layers: {cfg.rule_label.get(rule, rule)}", fontsize=10.5,
                             color=TEXT, loc="left")
            if column == 0:
                ax.set_ylabel(split.replace("valid_", "validation, ").replace("_", "-")
                              + ("" if accuracy else " loss"), fontsize=9.5, color=TEXT)
            if row == len(splits) - 1:
                ax.set_xlabel("training step", fontsize=9.5, color=TEXT)
    fig.suptitle(f"{cfg.ruleset}: embedding trained by autograd, by the Hebbian writes kept in "
                 "its graph", fontsize=11.5, color=TEXT, x=0.02, ha="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title="writes kept", loc="lower center", ncol=len(labels),
               frameon=False, fontsize=9.5, title_fontsize=9.5, labelcolor=TEXT)
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 0.96))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved figure: {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False)
    parser.add_argument("--paths", nargs="+", default=["none", "m1", "m2", "all"],
                        metavar="CONDITION", help="conditions to train, in plotting order")
    parser.add_argument("--output-dir", type=Path, default=HERE / NAME)
    parser.add_argument("--no-check", action="store_true",
                        help="skip the gradient check of the two ends")
    args, extra = parser.parse_known_args()
    if len(args.paths) > len(COLORS):
        parser.error(f"at most {len(COLORS)} conditions per run")
    arguments = [*REFERENCE, *extra, "--input-mode", "match"]
    cfg = training_config(arguments)

    with tee_output(NAME, log_dir=args.output_dir) as log_path:
        print("train_mpn.py arguments: " + " ".join(arguments))
        print(f"Task: {cfg.ruleset}  |  rules: {cfg.rules_to_run}  |  runs: {cfg.n_runs}  |  "
              f"{tc.arch_suffix(cfg)} batch={cfg.batch} steps={cfg.n_datasets} lr={cfg.lr}  |  "
              f"device: {cfg.device}")
        net, batch, loss_kw = initial_network(cfg)
        for name in args.paths:
            parse_paths(name, len(net.mp_layers))   # reject a bad name before any training
        if not args.no_check:
            check_gradients(net, batch, loss_kw)
        del net, batch
        record_steps = list(range(0, cfg.n_datasets, cfg.log_every))
        if record_steps[-1] != cfg.n_datasets - 1:
            record_steps.append(cfg.n_datasets - 1)
        results = train(cfg, args.paths, record_steps)
        summarize(cfg, record_steps, results)
        save(log_path.with_suffix(".npz"), cfg, arguments, record_steps, results)
        plot(log_path.with_suffix(".png"), cfg, record_steps, results)


if __name__ == "__main__":
    main()
