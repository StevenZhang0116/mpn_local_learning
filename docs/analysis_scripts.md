# Analysis scripts

## Trained-network figures

The former notebooks are standalone Python scripts. They use Matplotlib's Agg
backend, save every figure as a 150-dpi PNG with tight bounding boxes, and close
figures after saving. No Jupyter kernel or graphical display is required.

From the project root, run both parameter and performance analyses together:

```bash
python notebooks/visualize_trained_networks.py
```

This searches `checkpoints/` recursively, supporting both the new run/seed folders
and existing flat checkpoint filenames. It selects a complete group containing
BPTT, diagonal RFLO, and direct for the same run and seed. Groups are ranked by
the newest requested checkpoint's modification time, then stem, numeric seed,
and directory (largest wins).
Incomplete groups are skipped; training status is not checked. The selected stem
and seed are printed. Networks are loaded once and task settings come from the
first requested rule's checkpoint, so no task setup or manually chosen seed is
needed. These plots support deep MPN (`dmpn`) checkpoints.

Optional overrides and separate analyses:

```bash
python notebooks/visualize_trained_networks.py --run-dir checkpoints/dmpn_contextdelaydm1_20261005_135103_a1b2c3d4e5f6 --trials 2000
python notebooks/visualize_trained_networks.py --analysis weights --seed 37
python notebooks/visualize_trained_networks.py --analysis performance --ckpt-stem "$CKPT_STEM"
python notebooks/compare_mpn_rnn_performance.py --mpn-file "$MPN_NPZ" --rnn-file "$RNN_NPZ"
```

`--run-dir` (an alias for `--ckpt-dir`) accepts a checkpoint root, one run folder,
or one seed folder. `CKPT_STEM` is either a new run-folder name or the legacy
filename prefix before `<rule>_seed<seed>.pt`, including its trailing underscore.
`--seed` pins a saved seed; otherwise the
newest complete seed matching the requested stem/rules is selected automatically.
`MPN_NPZ` and `RNN_NPZ` select existing plot-data files (bare names also resolve in
`figure/`). Checkpoint scripts also accept `--ckpt-dir` and `--rules`.
All scripts expose `--help` and `--output-dir`. Performance figures require
ring-task settings stored in `task_params`; older checkpoints without them can
still use `--analysis weights`. `--trials` defaults to 2,000 per task rule per
timing mode; forward passes use minibatches of at most 32 trials.
The two example-trial figures use `mode_input="random_batch"`, with independently
randomized task-period timing across trials. The accuracy/MSE figure compares this
batch against an additional `random` batch, whose trials share period timing within
each task.
Both modes use the same saved seed and trial count; each learning rule is
evaluated on the same batch within a mode.

Default output folders depend on the script, even when `--analysis` changes.
They are project-root-relative, independent of the working directory:

- `notebooks/visualize_trained_networks/`: weight heatmaps, weight/bias
  alignment to BPTT, weight distributions, accuracy, example trials, and the
  modulation in those trials.
  Use `--analysis weights` or `--analysis performance` for only that subset;
  the default `--analysis all` produces both. The alignment plots need BPTT and
  at least one other rule and are skipped otherwise. New-layout checkpoints produce short PNG
  filenames under `<output-dir>/<run-id>/seed<N>/` (e.g. `weight_heatmaps.png`).
  Legacy checkpoints keep their existing figure naming.
  Under `fixed_random_top1` each unit of an MP layer reads one input, so the
  weight figures and their console tables use that one weight per unit in place of
  the whole `W`, whose other entries never enter the forward pass. In
  `weight_heatmaps` such a layer is a single column with one row per unit. The
  console line `MP weights compared` gives the number of entries used per layer.
  `--analysis performance` saves three figures: `accuracy_angle_stimulus`,
  `example_trials` and `example_trials_modulation`.
  `example_trials` shows the first ten trials, one per column: the input channels
  on top, then one row per rule with the target (faded) and the network output.
  `example_trials_modulation` has the same trials, columns and time axis, and
  repeats the input row. Below it, one row per rule and MP layer shows the
  modulation `M` after each step's update as an image: time across, one synapse
  per image row, red positive and blue negative on the scale of the `M` bounds, so
  a synapse held at a bound shows at full colour (a network without bounds is drawn
  on the scale of the largest `abs(M)` shown). Within a rule and layer the
  synapses are sorted by their mean `M` over the ten trials, largest on top, and
  keep that order in every column. Under `fixed_random_top1` the synapses drawn
  are the one input each unit reads, the only entries of `M` that can leave zero;
  under other routings they are every synapse of the layer, or a random sample of
  256 when the layer has more. For a network with bounds the console reports, per
  rule and layer, the share of the drawn synapse-steps with `abs(M)` within 1% of the
  bound.
  The `accuracy_angle_stimulus` figure has two rows: `random` on top and
  `random_batch` below. Each row includes angle accuracy, stimulus accuracy,
  and masked MSE loss on that mode's trials. Matching metrics share y-axis
  limits across rows. MSE uses the training cost mask and averages over all
  batch/time/output elements, excluding any regularization term.
- `notebooks/compare_mpn_rnn_performance/`: combined learning curves;
  filenames include a source-pair identifier to distinguish different runs.
  Supply both `--mpn-file` and `--rnn-file`. The script reads task, hidden widths,
  and feedback mode from `.npz` metadata, with a legacy filename fallback when
  metadata is missing. It checks the full hidden-layer stack, feedback mode, and
  plotted metric for agreement; task differences produce a warning.

These analysis output directories are Git-ignored. Training-script figures
continue to use `figure/`.

## Validation

Validate all figure-saving workflows with small temporary fixtures:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p test_analysis_scripts.py -v
```

## Which Hebbian writes credit the embedding

```bash
python scripts/analysis/embedding_credit_paths.py                        # none, m1, m2, all
python scripts/analysis/embedding_credit_paths.py --paths m1_pre m1_post --steps 6000
```

This one trains. The MP layers and the readout learn by the local rules exactly as in
`train_mpn.py`; only the embedding's gradient is replaced. It is taken by autograd
through the unrolled network, with each factor of each MP layer's Hebbian write
`M <- lam*M + eta*post*pre^T` either kept in the graph or detached. `--paths` lists
the conditions to train:

| Condition | Writes kept in the embedding's graph |
|---|---|
| `none` | none: the same-time three-factor rule, as under `--input-mode match` |
| `all` | all: the BPTT embedding gradient, as under `--input-mode exact` |
| `m1`, `m2` | both factors of that MP layer's write (layers are counted from 1) |
| `m1_pre`, `m2_post` | one factor of one layer's write |
| `m1+m2_pre` | `+` joins any of the above |

Every other argument goes to `train_mpn.py` and overrides the reference setting at
the top of the script (`twohop_K8_d15`, two MP layers of 128, no residual,
`--eta 0.3 --lam 0.99`, rules `local_direct local_diag_rflo`, 4000 steps, seed 0);
`--input-mode` is ignored. A `bptt` entry in `--rules` is left untouched. Each
condition starts from the same weights and sees the same batches as a `train_mpn.py`
run with that seed, so `none` and `all` repeat the rows a `match` and an `exact` run
log, and the conditions in between can be compared with saved runs. Before training,
one batch checks both ends: `all` against BPTT's embedding gradient and `none`
against the local pass's own. The second identity needs the `exact_spatial` global
signal; `--no-check` skips the check.

Outputs go to `scripts/analysis/embedding_credit_paths/` (`--output-dir` overrides
it): the console log, an `.npz` with every curve per condition, rule and seed, and a
figure with one panel per query kind and rule. The reference setting needs a GPU; on
a V100 one step for the two local rules takes about 0.35 s.

## `fixed_random_top1` as independent chains

```bash
python scripts/analysis/top1_chains.py check       # the chains against the network train_mpn.py builds
python scripts/analysis/top1_chains.py train --symbols 5 --widths 64 256 256 1024c256 \
    --steps 100000 --snap-every 10000 --tag demo
python scripts/analysis/top1_chains.py summary demo
python scripts/analysis/top1_chains.py tuning demo --blocks 1 3
python scripts/analysis/top1_chains.py readout demo --block 3 --step 100000
```

This one trains too, but not through `train_mpn.py`. With `fixed_random_top1` and equal
widths, a deep MPN with `L` MP layers is `N` independent scalar chains of `L` synapses
between the embedding and the readout (equations and a drawing for two layers in
[fixed_random_top1_twohop.md](fixed_random_top1_twohop.md)). The script trains those
chains directly on two-hop recall. A trial then costs `L N` numbers per step instead of
`L` modulation matrices of `N x N`: with two layers under BPTT, 20 to 50 ms per training
step on an A100 for 2600 to 10000 chains in total.

The recursion is `core/mpn_chains.py`'s, which `train_mpn.py --mp-chains` runs too
([training_and_outputs.md](training_and_outputs.md#one-memory-entry-per-unit-under-fixed_random_top1---mp-chains)).
That flag trains one network with everything the training script offers: any task, rule
and input mode, its logs, figures and checkpoints. This script is for what the training
script does not do: many widths and initial scales side by side in one run, all rules on
one unroll, and the analyses of the chains.

| Command | What it does |
|---|---|
| `check` | Builds the network `train_mpn.py` builds for the reference command, or loads `--checkpoint`, and compares final-step logits, loss and every gradient of `bptt`, `local_direct` and `local_diag_rflo` with the chain model on one batch, in float64 on the CPU. A network whose local rules are not the reference ones is compared under BPTT alone. Exits non-zero above 1e-9. |
| `train` | Trains one block per `--rules` entry and `--widths` entry on one stream of batches. Every block has its own readout, loss, gradient clip and Adam state, and the blocks of one width start from the same parameters under every rule. `1024c256` gives 1024 chains the initial scales of a width-256 network. |
| `summary TAG ...` | Per block: the step from which one-hop holds 0.99 and two-hop holds clear of chance, 0.5 and 0.9, each for three logged steps in a row, and the means of the last five logged steps. `--curve N` adds two-hop accuracy at N logged steps. |
| `tuning TAG` | Over a run's snapshots: two-hop accuracy and how much of the chains' activity follows the answer. |
| `readout TAG --block I --step S` | One snapshot: the parts of the chains' tuning, accuracy with chains taken out of the readout, and the relation to the initial parameters. |

`train` re-implements the setting of the saved `fixed_random_top1` two-hop runs
(`REFERENCE` at the top of the script): the initial distributions, Adam at 1e-3, batch
128, clip 10, `--eta 0.3 --lam 0.99`, float32. `--symbols`, `--delay`, `--seed`,
`--batch-size`, `--lr` and `--p-two-hop` change the task and the optimizer. `--layers`
sets the number of MP layers, the synapses in series on every chain (default 2, as in the
saved runs; `check --layers` builds the matching network). The routing, the equal widths
and the plasticity settings are fixed: no residual, no MP-input norm, one eta and one lam
for all layers. `--resume` continues the run of a `--tag` from its saved state up to a
larger `--steps`.

`--rules` takes `bptt` (the default), `local_direct` and `local_diag_rflo`, as the
reference command defines them: `--input-mode exact`, `--local-bias-mode exact`,
`--cross-layer-steps 0` and the global `exact_spatial` signal. With the loss at the last
step only, the three give the readout and the embedding the same gradient and differ in
the MP parameters. Diagonal RFLO treats the top MP layer as BPTT does. It credits every
layer below through the present weights `w (1 + m)` of the layers above alone, so what a
layer wrote into the memories above it earns nothing. `local_direct` holds every memory
fixed and uses the last step alone. Blocks are numbered rule by rule, each rule in the
order of `--widths`.

Outputs go to `scripts/analysis/top1_chains/` (`--output-dir` overrides it), named after
`--tag`: `<tag>.json`, `<tag>.log`, `<tag>_metrics.tsv`, `<tag>_step<step>.pt` and
`<tag>_resume.pt`. A tag that already has files there is not overwritten: `train` then
needs `--resume` or another `--tag`. A resumed run logs to `<tag>_<pid>.log`. `tuning`
and `readout` log what they print, to `<tag>_tuning_<time>_<pid>.log` and
`<tag>_readout_<time>_<pid>.log`. `clean.py` does not touch this folder. The runs stored
there, and what they show, are in
[fixed_random_top1_twohop.md](fixed_random_top1_twohop.md).

## RFLO against row-local under `learned_row_gain`

```bash
python scripts/analysis/row_gain_check.py <run>                       # seed 0, every saved rule
python scripts/analysis/row_gain_check.py <run> --seed 1 --rules local_diag_rflo --trials 128
```

For a run made with `--mp-input-routing learned_row_gain`
([plasticity_settings.md](plasticity_settings.md#learned-per-row-input-gains---mp-input-routing-learned_row_gain)),
this reads the saved networks and compares the gradients of the MP weights under three
rules at the saved weights: BPTT, `local_exact_rowlocal` and `local_diag_rflo`. Nothing is
trained and the run is not modified. `<run>` is a folder under `checkpoints/` or a path.
For each network (one per rule that trained one) and each MP layer the log gives:

| Line | Content |
|---|---|
| `rows` | `sum_j p_ij^2` averaged over the rows, the number of one-hot rows, and the number of input channels that are some row's largest preference |
| `RFLO vs row-local` | `\|G_rflo - G_rowlocal\| / \|G_rowlocal\|` of the layer's weight gradient over all synapses, over the kept synapses (each row's largest preference) with their share of the row-local gradient's squared norm, over the other synapses, over the one-hot rows and over the other rows |
| `row-local vs BPTT`, `RFLO vs BPTT` | the same relative difference against BPTT; the first is rounding error in the top MP layer |

The difference over all synapses is weighted by the gradient's squared norm, so one
channel that holds most of it decides the figure (as it did under `--coactivation-reg`);
the split shows the rest. On one-hot rows the difference is rounding error, which is the
property the routing is after. A dash stands for a set of synapses whose reference
gradient is zero: the synapses a one-hot row dropped have no gradient under any rule. A
network of another routing has no preference rows and gets the overall figures alone.

The trials are the run's validation set, or `--trials` of it at even spacing: the exact
row-local trace holds `trials x n_out x n_out x n_in` numbers per layer, 6.4 GB for 384
trials at width 128 in float64. The gradients are computed in float64 whatever the run
used. Outputs go to `scripts/analysis/row_gain_check/` (`--output-dir` overrides it) as
`<run>_seed<N>.log` and `.npz`, replacing those of an earlier call for the same run and
seed.

## Where the angle accuracy of `contextdelaydm` is lost

```bash
python scripts/analysis/contextdelaydm_errors.py dmpn_contextdelaydm1_20261201_224454_ebc133b7fe23
python scripts/analysis/contextdelaydm_errors.py <run> --seed 1 --rules bptt --trials 5000
python scripts/analysis/contextdelaydm_errors.py <run> --validation-set
```

This one trains nothing. It reads the networks a `contextdelaydm1` or `contextdelaydm2`
run saved for one seed (`checkpoints/<run>/seed<N>/<rule>.pt`; `<run>` is a folder name
under `checkpoints/` or a path) and runs them on new trials. The angle accuracy of the
training log scores a response step as correct when the output direction rounds to the
target's, so it does not tell an output on the wrong stimulus from one that favours the
right stimulus without reaching its direction. The script separates the two.

The trials are drawn from the task settings in the checkpoint, with every period's
length drawn per trial as in the training and validation batches. `--trial-seed`
(default 0) seeds them, whatever `--seed` is, so every run and seed is scored on the
same trials.

`--validation-set` uses the run's own validation set in place of new trials: the trials
behind the validation accuracy of its training log. A training seed draws that set
first, from a trial generator whose seed the checkpoint stores, so the script draws the
same trials again. Its angle accuracy is then the last validation record of the
training log. `--trials` and `--trial-seed` are not used. A run trained with
`--input-normalize` is refused, because its generator drew the sample for the input
statistics first.

Each trial is reduced to the mean of its two direction outputs over the steps
`compute_acc` scores (the response without its first 100 ms and without the first
quarter of the rest). That mean output is described three ways:

| Measure | Meaning |
|---|---|
| angle from the target | Degrees between the output and the target's direction. The output rounds to the target below half the spacing of the directions (22.5° for 8). |
| lean toward a stimulus | Where the output falls on the line from the other stimulus's direction (0) to this stimulus's (1). Above 0.5 the output is nearer this stimulus than the other. |
| weights | The output written as `weight1 * direction1 + weight2 * direction2`, for the trials whose two stimuli are not opposite. The lean toward stimulus 1 is `0.5 + (weight1 - weight2) / 2`. |

Per rule the log gives three scores: the angle accuracy per scored step, the share of
trials whose mean output rounds to the target, and the share whose mean output is nearer
the target than the other stimulus. The angle accuracy is taken from `compute_acc` and
recomputed by the script, and both numbers are printed with their difference. On new
trials the log adds how far the angle accuracy varies over random sets of these trials
as large as the run's validation set (standard deviation, and the 5th and 95th
percentile of 2000 sets). The trials then fall in three groups: the output rounds to
the target, it is nearer the target without rounding to it, or it is nearer the other
stimulus. Only the last is a wrong comparison.

The scores are given over all trials and for the groups of each split below, with each
group's share of all the wrong scored steps:

- the strength difference in the attended modality, with d-prime of the lean and the
  median and 95th percentile of the angle from the target;
- the mean attended strength (fifths of the trials) at each difference, with the two
  weights;
- the angle between the two stimuli;
- the strength difference in the unattended modality, counted toward the target;
- which stimulus is the target;
- the steps since fixation went off, over every response step.

A least-squares fit of the lean toward the target, with one intercept per strength
difference, gives how far the lean moves with each other variable of a trial: the order
of the stimuli, their durations, the delay, the unattended difference and the mean
strengths.

`--seed` is the training seed of the networks (default 0). `--rules` defaults to those
of `bptt`, `local_diag_rflo` and `local_direct` the run saved. `--trials` defaults to
20000, which takes half a minute to a minute on a CPU node for three networks with two
MP layers of 256. `--chunk` sets the trials per forward pass and `--device` the device.

Outputs go to `scripts/analysis/contextdelaydm_errors/` (`--output-dir` overrides it):
`<run>_seed<N>.log`, `.npz` (the trial table and each rule's per-trial results) and
`.png`. A second call for the same run and seed replaces them. `--validation-set`
writes `<run>_seed<N>_validation.log` and `.npz` beside them and no figure: that set is
read for its angle accuracy, and it has too few trials for the panels.

The figure has seven panels: the angle accuracy and the share of trials nearer the
target by strength difference, the angle of the output from the target, the angle
accuracy and the two weights by mean strength at the smallest difference, the fit, and
the angle accuracy through the response (a bin of fewer than 100 steps is in the log
and not in the figure). `clean.py` does not touch this folder. What the script found
on the finished `contextdelaydm1` runs is in
[contextdelaydm1_errors.md](contextdelaydm1_errors.md).
