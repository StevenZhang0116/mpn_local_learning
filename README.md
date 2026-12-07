# mpn_local_learning

A minimal offshoot of `MultiTaskMPN` for developing **local (eligibility-trace)
learning rules** for Multi-Plastic Networks (MPNs), as an alternative to BPTT,
and comparing them against a leaky RNN trained with RFLO.

## Learning rules

The `learning_rule` governs the **whole** network (input embedding included):

- `bptt` — exact autograd through the unrolled forward.
- `local_exact_rowlocal` — exact row-local eligibility traces (matches the MPN
  paper's expressions).
- `local_diag_rflo` — diagonal / same-synapse RFLO approximation (drops off-synapse
  terms); for the RNN this is RFLO (Murray & Escola 2019).
- `local_direct` — direct/instantaneous 3-factor rule, no trace.

A local update is **learning signal × eligibility**, and `train_mpn.py` keeps the
two choices (plus the input embedding's update) on separate flags, so changing one
flag changes one thing:

| Axis | Flag | Choices |
|---|---|---|
| Learning signal (where each MP layer's error comes from) | `--learning-signal` | `exact_spatial` (default), `layerwise_fa`, `dfa`, `local_readout`, `mixed` |
| Eligibility (how MP parameters consume it) | `--rules` | `local_direct`, `local_diag_rflo`, `local_exact_rowlocal`, `bptt` |
| Input embedding update | `--input-mode` | `match` (default), `exact`, `three_factor`, `diag_mtrace`, `paired` |

Readout gradients are always exact. `--mp-type mult` (default) uses
`W_eff = W*(1+M)`; `--mp-type add` uses `W_eff = W+M`.

## Layout

- `core/` — shared library: `mpn.py` (MultiPlasticNet, DeepMultiPlasticNet),
  `mpn_chains.py` (the deep MPN under `fixed_random_top1` with one memory entry per
  unit, `train_mpn.py --mp-chains`),
  `rnn.py` (LeakyRNN), `gru.py` (GRU with BPTT and a GRU-specific RFLO),
  `mpn_tasks.py`, `net_helpers.py`, `helper.py`, `run_logging.py`.
- `scripts/training/` — `train_mpn.py`, `train_rnn.py`, `train_gru.py` (lockstep
  BPTT-vs-local over N seeds) and `train_common.py` (shared train/plot machinery).
- `scripts/tasks/` — the task adapters: `tasks.py` (registry, ring tasks, sequential
  MNIST), `adding_tasks.py`, `associative_recall_tasks.py`,
  `nonlinear_system_tasks.py`, `repeat_alternate_tasks.py` and `successor_tasks.py`;
  `illustrations/` holds the scripts that draw a task and the figures they write.
- `scripts/analysis/` — analyses that train: `embedding_credit_paths.py` (which
  Hebbian writes must carry credit to the input embedding) and `top1_chains.py` (a
  `fixed_random_top1` network trained as the independent chains it is); and
  two that read saved networks: `contextdelaydm_errors.py` (where the angle accuracy of
  a `contextdelaydm` run is lost) and `row_gain_check.py` (diagonal RFLO against the
  exact row-local gradient in a `learned_row_gain` run). `illustrations/` holds the
  script that draws a `fixed_random_top1` network as its chains, and the figure it
  writes.
- `notebooks/` — standalone analysis scripts (trained-network figures, MPN-vs-RNN curves).
- `tests/` — rule-correctness and integration tests; see [tests/README.md](tests/README.md).
- `docs/` — the detailed documentation indexed below.
- `clean.py` — deletes stale outputs (dry run by default).
- `requirements.txt` — the packages the code imports.
- `utils/` — `move_figures.py` (moves the contents of `figure/` to `temp_figure/`) and a
  wrapper for `clean.py`.
- Outputs (git-ignored): `figure/` (figures and the `.npz` plot data behind them),
  `checkpoints/`, `log/`, and `temp_figure/` (earlier contents of `figure/`).

## Usage

```bash
cd scripts/training
python train_mpn.py --net dmpn --task delaygo --runs 3   # deep MPN: BPTT vs local
python train_rnn.py --task delaygo --runs 3              # leaky RNN: BPTT vs RFLO
python train_mpn.py --net dmpn --task seqmnist --runs 3  # deep MPN on sequential MNIST
python train_rnn.py --task seqmnist --runs 3             # leaky RNN on sequential MNIST
python train_mpn.py --net dmpn --task adding --runs 3    # deep MPN on the adding problem
python train_rnn.py --task adding --runs 3               # leaky RNN on the adding problem
python train_gru.py --task seqmnist --runs 3             # GRU: BPTT vs GRU-RFLO, same tasks/protocol

cd ../..
python tests/run_all.py                                  # the whole test suite
```

Install the dependencies with `pip install -r requirements.txt`.

`--task` takes a ring-task name (`delaygo`, `contextdelaydm1`, …), `seqmnist` /
`seqmnist_pixel`, `adding` / `adding_L<len>_m<marks>`, `twohop` /
`twohop_K<symbols>_d<delay>`, `wh_mid` / `wh_out` (nonlinear system
identification), `repalt_sym` / `repalt_trans` (a hidden state inferred from
repeats and alternations), or `succ_sym` / `succ_pair` (the next symbol under a
table of followers that is hidden and new in every trial). `--hidden` sets the MP
stack (one width per MP layer). `--activation` sets the activation of the input
embedding and the MP layers (`tanh` by default; `relu`, `softplus`, `sigmoid`,
`linear`). Every rule in a command starts from the same
initialization and sees the same data. One invocation writes one run ID,
`<model>_<task>_<YYYYMMDD_HHMMSS>_<hash>`, shared by `figure/`, `checkpoints/` and
`log/`; `python scripts/training/train_mpn.py --help` lists every flag. The weights
and the curve arrays are written when a run ends; `--save-every N` also writes them
every `N` steps, so that a run stopped early keeps them (see
[docs/training_and_outputs.md](docs/training_and_outputs.md)).

### Sparse MP-layer inputs

With `--mp-input-routing top<k>_abs` (`top1_abs`, `top4_abs`, …), each MP layer
keeps the `k` largest absolute components of its input per sample and time step,
after any MP-input RMS normalization, and zeroes the rest. It keeps the signed
values, prefers the lower index on ties, and uses the same vector for the forward
read, Hebbian write and eligibility. Residual skips carry the full stream. A layer
whose input has `k` or fewer components is left dense. The default is
`--mp-input-routing dense`.

With `--mp-input-routing cyclic_top1`, MP layer `l` keeps input channel
`(t + l) % input_width` at trial step `t` (both zero-based), with its signed
value after any RMS normalization. Every trial starts at step zero in training
and evaluation. For width 4, the first layer visits 0, 1, 2, 3, 0 and the
second visits 1, 2, 3, 0, 1. When driving a net one step at a time, pass the
trial-relative `seq_idx=t` to `forward` or `network_step`. A layer first
revisits a written column after `input_width` steps. Use the known revisit time
to test whether a lower layer receives credit for a write into an upper layer.

If every MP layer has at least as many input channels as there are trial steps,
the entire stack serves as a zero-memory control. For example, `--task twohop_K8_d15 --hidden 128 128`
has 32 steps and two MP input widths of 128. With `cyclic_top1`, the final
query cannot depend on either table written earlier in the trial. Expected
one-hop and two-hop accuracies on fresh trials are both 1/8 (12.5%).
Training prints the trial length and actual MP input widths once when a
fixed-length task satisfies this condition. Even when columns are revisited,
the final query may still miss the pairings it needs. For two-hop performance
comparisons, use another routing and train a BPTT baseline for each routing. The
baseline itself depends on the routing: on `twohop_K8_d15` at width 128, BPTT learns
both query kinds within 15000 steps under `dense` and stays at chance on two-hop under
every other top-1 routing
([docs/fixed_random_top1_twohop.md](docs/fixed_random_top1_twohop.md#other-routings-in-the-saved-runs)).

With `--mp-input-routing row_top1_abs`, each postsynaptic neuron picks its own
input channel. Row `i` selects the largest `gain[i,j] * abs(x[j])` after any RMS
normalization (lowest index on ties). Gains are sampled once from a uniform
distribution on [0.5, 1.5), stored in checkpoints, and used only for selection.
The MP read, Hebbian write and eligibility use the **signed input value** itself.
All rows can access every channel. With all gains set to one this gives
`top1_abs`. Larger-magnitude inputs can still dominate across rows.

To see whether rows diversify, collect the routed MP inputs with `track_states`
(single layer: `input`; deep: `mp_input<layer name>`). Each step has shape
`[batch, post, pre]`. On nonblank sample-steps count how many different channels
the rows read. Across those steps tally each row's winning channels and report
the fraction going to its most frequent winner. For a short evaluation batch:

```python
used = torch.stack(routed_steps, dim=1).ne(0)  # [batch, time, post, pre]
coverage = used.any(dim=2).sum(-1)
mean_channels = coverage[coverage > 0].float().mean()
counts = used.sum(dim=(0, 1))                  # [post, pre]
favorite_share = counts.amax(-1) / counts.sum(-1)  # NaN for an inactive row
```

With `--mp-input-routing fixed_random_top1`, each MP layer samples one
presynaptic channel per postsynaptic neuron at initialization. Equal input and
output widths give a random permutation. A narrower layer samples distinct
inputs; in a wider layer the number of rows assigned to each input differs by
at most one. Each layer saves its own assignment in the checkpoint and reuses
it at every time step, across batches, and during evaluation. Each row reads
the signed value of its assigned channel after optional RMS normalization and
writes to the same plastic synapse. For example, in a 128-by-128 layer every
channel has one reader, even if its current activity is zero. Stacking these
permutations gives the MP branches one fixed input per neuron at every depth.
With equal widths the stack is then a set of independent chains, one per unit.
[docs/fixed_random_top1_twohop.md](docs/fixed_random_top1_twohop.md) measures what
two-hop recall needs under this routing: training steps, number of chains and
initial scale.

Under this routing a layer's memory matrix has one used entry per unit. `--mp-chains`
keeps those entries alone: the same parameters, initial values, checkpoints and
gradients (to rounding) for every rule and input mode. With three rules on
`twohop_K8_d15`, a training step on an A100 takes 88 ms instead of 681 ms at width
256, and 155 ms at width 4096. It needs `--no-residual`, no MP-input norm and the
default `exact_spatial` signal. See
[docs/training_and_outputs.md](docs/training_and_outputs.md#one-memory-entry-per-unit-under-fixed_random_top1---mp-chains).

All top-1 modes retain at most one input **per row** and step. Starting
from zero sensitivity, a Hebbian write can update only the winning diagonal
entry of each row's weight trace. With the RFLO gain cap disabled (default),
`local_diag_rflo` therefore gives the same **within-layer MP weight eligibility**
as `local_exact_rowlocal`, using one trace value per synapse. Their bias updates
match too under the default `--local-bias-mode exact` (not under `match` or
`direct`). Lower-layer gradients can still differ from BPTT through the plastic
states of higher layers, and the input embedding is updated by its own rule
(`--input-mode`, three-factor by default).

With `k > 1` the components active at the same step couple, the weight trace gains
off-diagonal entries, and `local_diag_rflo` is an approximation again. `k` is then
a dial between the regime where the diagonal trace is exact (`k = 1`) and the dense
network (`k` at least the layer width).

`--coactivation-reg BETA` takes the other route to sparse inputs. It keeps dense routing
and adds, to the objective of every rule, `BETA` times a measure of how much of each MP
layer's input is shared between components (0 when one component is active), on the steps
before each trial's last scored step. The training log reports the measure per layer, and
`--coactivation-reg 0` reports it without penalizing. See
[docs/plasticity_settings.md](docs/plasticity_settings.md#co-activation-penalty-on-mp-layer-inputs---coactivation-reg).

With `--mp-input-routing learned_row_gain`, each postsynaptic neuron learns which input it
keeps. Row `i` of an MP layer reads `g_ij * x_j` with gains `g = p / max(p)` from a
preference row `p` on the simplex, in the read, the Hebbian write and the eligibility. The
rows start uniform, where the layer is the dense one, and a penalty
(`--row-gain-reg BETA`) moves them toward one-hot rows spread evenly over the inputs,
where it is a `fixed_random_top1` layer whose assignment training chose. A one-hot row has
the exact diagonal eligibility of the top-1 routings; a row still mixing inputs is
approximated. The rows are updated by a projected gradient step of their own
(`--row-gain-lr`), with the task gradient taken by BPTT (`--row-gain-signal task`, a
hybrid in a local run) or with the penalty alone (`none`). The training log reports, per
layer, how concentrated the rows are. See
[docs/plasticity_settings.md](docs/plasticity_settings.md#learned-per-row-input-gains---mp-input-routing-learned_row_gain).

The default `--mp-weight-init-scale legacy` uses the original MP weight
initialization. With `--mp-weight-init-scale active_fanin`, each MP layer
multiplies its initial weights by `sqrt(input_width / active_inputs_per_row)`.
Dense routing has gain 1. `top<k>_abs` uses `min(k, input_width)` active inputs
per row. All top-1 modes have a gain of about 11.31 at width 128. The option applies
once, independently of RMS normalization. The run's JSON config records the gains
in MP layer order as `mp_weight_init_gains`.

For `twohop` tasks the training log reports one-hop and two-hop validation
accuracy at each recorded step. The plot-data file includes
`runs__<rule>__valid_one_hop` and `runs__<rule>__valid_two_hop`, indexed
by seed and recorded step, plus the corresponding `mean__` and `std__` curves.

For the `repalt_sym` / `repalt_trans` tasks the log and the figure carry two
reference levels, scored on the run's held-out set: the latest transition alone and
the optimal filter. See
[docs/training_and_outputs.md](docs/training_and_outputs.md#repeat-or-alternate-inferring-a-hidden-state).

The `succ_sym` / `succ_pair` tasks carry two reference levels in the same way: the
last follower of the current symbol alone, and the optimal filter. Their log also
reports the validation accuracy on `new` steps (the symbol appears for the first time
in its trial) and on `seen` steps, saved as `runs__<rule>__valid_new` and
`runs__<rule>__valid_seen`. See
[docs/training_and_outputs.md](docs/training_and_outputs.md#which-symbol-comes-next-a-table-learned-within-the-trial).

```bash
python scripts/training/train_mpn.py --net dmpn --task wh_mid --hidden 16 16 \
  --mp-input-routing top1_abs --local-bias-mode exact --learning-signal exact_spatial \
  --rules local_diag_rflo local_exact_rowlocal bptt --cross-layer-steps 0 --seed 27
```

## Documentation

| Topic | File |
|---|---|
| Tasks, models, batch size, `--mp-chains`, output layout, console log, cleaning, adding a task | [docs/training_and_outputs.md](docs/training_and_outputs.md) |
| `--learning-signal`, defaults, `--local-bias-mode`, supported combinations | [docs/learning_signals.md](docs/learning_signals.md) |
| Local readout heads, `--head-lr-mult`, `--lr-schedule` | [docs/local_readout_heads.md](docs/local_readout_heads.md) |
| `--input-mode` (`diag_mtrace`, `paired`) | [docs/input_modes.md](docs/input_modes.md) |
| Input-trace derivation and limitations | [docs/input_modulation_trace.md](docs/input_modulation_trace.md) |
| `--mp-type`, modulation bounds, `--optimizer`, `--weight-decay`, `--coactivation-reg`, `--mp-input-routing learned_row_gain`, `--lam`, `--eta`, `--rflo-trace-rho`, `--residual-scale` | [docs/plasticity_settings.md](docs/plasticity_settings.md) |
| Additive MPN equations and tests | [docs/additive_mpn.md](docs/additive_mpn.md) |
| `--mp-input-norm rms`: equations, trace-gain measurements | [docs/mp_input_norm.md](docs/mp_input_norm.md) |
| Analysis scripts in `notebooks/` and `scripts/analysis/` | [docs/analysis_scripts.md](docs/analysis_scripts.md) |
| Two-hop recall under `fixed_random_top1`: steps, chains and initial scale, from chain-model runs | [docs/fixed_random_top1_twohop.md](docs/fixed_random_top1_twohop.md) |
| `contextdelaydm1`: where the angle accuracy is lost, from the networks five runs saved | [docs/contextdelaydm1_errors.md](docs/contextdelaydm1_errors.md) |
