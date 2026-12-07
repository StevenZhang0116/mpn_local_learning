#!/usr/bin/env python
# coding: utf-8
"""
Where the diagonal RFLO gradient of the MP weights differs from the exact row-local one
in networks trained with --mp-input-routing learned_row_gain.

Under that routing MP row i reads u[i, j] = g[i, j] * x[j], with gains g = p / max(p) from
a learned preference row p on the simplex. A row whose preference has become one-hot has a
single input, and for it the diagonal eligibility is the exact one; a row that still mixes
inputs is approximated. This script reads the networks one run saved and, for each of them
and each MP layer, reports where the rows stand and how far the gradients of the layer's
weights are from each other on the run's validation set:

    rows                 sum_j p_ij^2 averaged over the rows (1 / n_in for uniform rows, 1
                         when every row is one-hot), the rows that are one-hot, and the
                         input channels that are some row's largest preference
    RFLO vs row-local    the relative difference |G_rflo - G_rowlocal| / |G_rowlocal| of
                         the weight gradient, over
                           all synapses
                           the kept synapses: each row's largest preference
                           the other synapses
                           the one-hot rows, and the other rows
                         with the share of the row-local gradient's squared norm that the
                         kept synapses hold
    row-local vs BPTT    the same relative difference, which is rounding error in the top
    RFLO vs BPTT         MP layer whatever the rows are

The difference over all synapses is weighted by the gradient's energy, so one input
channel that carries most of it decides the figure; the split shows whether the kept
synapses and the others agree. A dash stands for a set of synapses whose reference
gradient is zero (the synapses a one-hot row dropped have no gradient under any rule).
A network of another routing has no preference rows and gets the three overall figures.

    python scripts/analysis/row_gain_check.py dmpn_twohop_K4_d15_20261205_101500_0123456789ab
    python scripts/analysis/row_gain_check.py <run> --seed 1 --rules local_diag_rflo --trials 128

<run> is a folder under checkpoints/ or a path to one. The gradients are those of the task
loss at the saved weights, by the three rules on the same trials: the run's validation set,
or --trials of it taken at even spacing (the exact row-local trace holds
trials x n_out x n_out x n_in numbers per layer). They are computed in float64 whatever
the run used, so that a difference of zero shows as rounding error of that precision.
Nothing is trained and the run is not modified. Writes <run>_seed<N>.log and .npz to
scripts/analysis/row_gain_check/ (or --output-dir), replacing the files of an earlier call
for the same run and seed.

During training the same comparison is available for the top MP layer without this
script: there row-local is BPTT, so the `cos W<top>` column that --grad-align prints for
diagonal RFLO is its agreement with the exact gradient at every record.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))  # the training scripts and their _bootstrap
import _bootstrap  # noqa: E402  (puts core/ and scripts/tasks/ on sys.path)
import tasks  # noqa: E402
import train_mpn  # noqa: E402
from run_logging import rename_active_log, tee_output  # noqa: E402

NAME = Path(__file__).stem
RULES = ("bptt", "local_diag_rflo", "local_direct", "local_exact_rowlocal")
PARTS = ("all", "kept", "other", "one_hot_rows", "other_rows")


def relative(a, b, where=None):
    """|a - b| / |b| over the entries `where` (all of them by default); nan when b is zero there."""
    if where is not None:
        a, b = a[where], b[where]
    reference = float(b.norm())
    return float((a - b).norm()) / reference if reference > 0 else float("nan")


def compare(net, data, loss_kw=None):
    """One dict per MP layer of `net`, from the gradients of the three rules on `data`:
    'rflo_rowlocal' {part: relative difference} for PARTS (only 'all' without preference
    rows), 'kept_share', 'rowlocal_bptt', 'rflo_bptt', and the rows' 'concentration',
    'one_hot' (count), 'channels' (count), 'rows' (count) or None for each without rows."""
    loss_kw = loss_kw or {}
    bptt = net.bptt_gradients(*data, **loss_kw)
    rowlocal = net.local_gradients(*data, **loss_kw)
    rflo = net.local_diag_rflo_gradients(*data, **loss_kw)
    prefs = list(net._row_pref_params().values())
    report = []
    for n, layer in enumerate(net.mp_layers):
        key = "W" if n == 0 else f"W{n}"
        exact, diagonal = rowlocal[key].detach(), rflo[key].detach()
        entry = {"rflo_rowlocal": {"all": relative(diagonal, exact)},
                 "rowlocal_bptt": relative(exact, bptt[key].detach()),
                 "rflo_bptt": relative(diagonal, bptt[key].detach()),
                 "kept_share": None, "concentration": None, "one_hot": None, "channels": None,
                 "rows": layer.n_output}
        if prefs:
            pref = prefs[n].detach()
            kept = torch.zeros_like(pref, dtype=torch.bool)
            kept[torch.arange(pref.size(0), device=pref.device), pref.argmax(dim=-1)] = True
            one_hot = (pref > 0).sum(dim=-1) == 1
            entry["rflo_rowlocal"].update(
                kept=relative(diagonal, exact, kept), other=relative(diagonal, exact, ~kept),
                one_hot_rows=relative(diagonal, exact, one_hot),
                other_rows=relative(diagonal, exact, ~one_hot))
            total = float(exact.square().sum())
            entry.update(kept_share=float(exact[kept].square().sum()) / total if total > 0 else float("nan"),
                         concentration=float(pref.square().sum(dim=-1).mean()),
                         one_hot=int(one_hot.sum()),
                         channels=int(pref.argmax(dim=-1).unique().numel()))
        report.append(entry)
    return report


def figure(value):
    return "—" if value is None or value != value else f"{value:.1e}"


def print_report(report, n_inputs):
    pad = " " * 15
    for n, (entry, n_in) in enumerate(zip(report, n_inputs)):
        gap = entry["rflo_rowlocal"]
        head = f"  MP layer {n + 1:<3} "
        if entry["concentration"] is None:
            print(f"{head}RFLO vs row-local  all synapses {figure(gap['all'])}")
        else:
            print(f"{head}rows: sum p^2 {entry['concentration']:.4f}, one-hot {entry['one_hot']} of "
                  f"{entry['rows']}, channels {entry['channels']} of {n_in}")
            print(f"{pad}RFLO vs row-local  all synapses {figure(gap['all'])}   kept {figure(gap['kept'])} "
                  f"({entry['kept_share']:.3f} of the squared gradient)   other {figure(gap['other'])}")
            print(f"{pad}                   one-hot rows {figure(gap['one_hot_rows'])}   "
                  f"other rows {figure(gap['other_rows'])}")
        print(f"{pad}row-local vs BPTT  {figure(entry['rowlocal_bptt'])}   "
              f"RFLO vs BPTT  {figure(entry['rflo_bptt'])}")


def find_run(run):
    """The run folder: a path, or a folder name under checkpoints/."""
    for candidate in (Path(run).expanduser(), _bootstrap.ROOT / "checkpoints" / run):
        if candidate.is_dir():
            return candidate.resolve()
    raise SystemExit(f"no run folder {run!r} (looked for the path and under checkpoints/)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run folder: a name under checkpoints/ or a path")
    parser.add_argument("--seed", type=int, default=0, help="training seed of the networks (default 0)")
    parser.add_argument("--rules", nargs="+", choices=RULES, default=list(RULES),
                        help="networks to read, by the rule that trained them; default: those the run saved")
    parser.add_argument("--trials", type=int, default=None,
                        help="use this many trials of the validation set, at even spacing (default: all)")
    parser.add_argument("--device", default=None, help="default: cuda when available, else cpu")
    parser.add_argument("--output-dir", type=Path, default=HERE / NAME)
    args = parser.parse_args(argv)

    run_dir = find_run(args.run)
    folder = run_dir / f"seed{args.seed}"
    paths = {rule: folder / f"{rule}.pt" for rule in dict.fromkeys(args.rules)
             if (folder / f"{rule}.pt").is_file()}
    if not paths:
        raise SystemExit(f"no checkpoint of {', '.join(args.rules)} in {folder}")
    checkpoint = torch.load(next(iter(paths.values())), map_location="cpu", weights_only=False)
    net_params = checkpoint["net_params"]
    if net_params.get("net_type") != "dmpn":
        raise SystemExit("this analysis reads deep MPN (dmpn) networks")
    if net_params.get("mp_chains"):
        raise SystemExit("this analysis needs the standard network class, and this run used --mp-chains")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float64
    task = tasks.make_task(checkpoint["ruleset"])
    data = task.valid_batch(checkpoint["task_params"], checkpoint["train_params"], device, dtype)
    n_valid = data[0].size(0)
    if args.trials is not None:
        if not 0 < args.trials <= n_valid:
            raise SystemExit(f"--trials must be between 1 and the {n_valid} trials of the validation set")
        chosen = torch.linspace(0, n_valid - 1, args.trials, device=device).round().long()
        data = tuple(tensor[chosen] for tensor in data)
    loss = getattr(task, "loss_and_grad", None)
    loss_kw = {} if loss is None else {"loss_and_grad": loss}
    routing = net_params.get("mp_input_routing", "dense")
    options = ", ".join(f"{name}={net_params[name]}" for name in (
        "row_gain_reg", "row_gain_balance", "row_gain_lr", "row_gain_signal") if name in net_params)
    stem = f"{run_dir.name}_seed{args.seed}"

    with tee_output(NAME, log_dir=args.output_dir):
        (args.output_dir / f"{stem}.log").unlink(missing_ok=True)
        log_path = rename_active_log(stem)
        print(f"Run: {run_dir.name}  |  seed {args.seed}  |  task {checkpoint['ruleset']}  |  "
              f"routing {routing}{f' ({options})' if options else ''}  |  device: {device}")
        print(f"Trials: {data[0].size(0)} of the {n_valid} of the run's validation set, "
              f"{data[0].size(1)} steps; gradients of the task loss at the saved weights")
        for rule in dict.fromkeys(args.rules):
            if rule not in paths and args.rules != list(RULES):
                print(f"No checkpoint of {rule} in {folder}: left out")
        saved = {}
        for rule, path in paths.items():
            net = train_mpn.load_net(path, device=device, dtype=dtype)
            report = compare(net, data, loss_kw)
            print(f"\nnetwork trained by {train_mpn.RULE_LABEL.get(rule, rule)}")
            print_report(report, [layer.n_input for layer in net.mp_layers])
            for name in ("rowlocal_bptt", "rflo_bptt", "kept_share", "concentration", "one_hot",
                         "channels", "rows"):
                saved[f"{rule}/{name}"] = np.array([np.nan if entry[name] is None else entry[name]
                                                    for entry in report], dtype=float)
            for part in PARTS:
                saved[f"{rule}/rflo_rowlocal_{part}"] = np.array(
                    [entry["rflo_rowlocal"].get(part, np.nan) for entry in report], dtype=float)
            del net
        np.savez(log_path.with_suffix(".npz"), run=run_dir.name, seed=args.seed,
                 ruleset=checkpoint["ruleset"], routing=routing, rules=np.array(list(paths)),
                 n_trials=data[0].size(0), **saved)
        print(f"\nSaved the figures above, one entry per MP layer: {log_path.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
