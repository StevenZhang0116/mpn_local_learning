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
  `rnn.py` (LeakyRNN), `gru.py` (GRU with BPTT and a GRU-specific RFLO),
  `mpn_tasks.py`, `net_helpers.py`, `helper.py`, `run_logging.py`.
- `scripts/training/` — `train_mpn.py`, `train_rnn.py`, `train_gru.py` (lockstep
  BPTT-vs-local over N seeds) and `train_common.py` (shared train/plot machinery).
- `scripts/tasks/` — the task adapters: `tasks.py` (registry, ring tasks, sequential
  MNIST), `adding_tasks.py`, `associative_recall_tasks.py` and
  `nonlinear_system_tasks.py`; `illustrations/` holds the scripts that draw a task
  and the figures they write.
- `notebooks/` — standalone analysis scripts (trained-network figures, gradient and
  trace diagnostics, MPN-vs-RNN curves).
- `tests/` — rule-correctness and integration tests; see [tests/README.md](tests/README.md).
- `docs/` — the detailed documentation indexed below.
- `clean.py` — deletes stale outputs (dry run by default).
- `requirements.txt` — the packages the code imports.
- Outputs (git-ignored): `figure/` (figures and the `.npz` plot data behind them),
  `checkpoints/`, `log/`.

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
`twohop_K<symbols>_d<delay>`, or `wh_mid` / `wh_out` (nonlinear system
identification). `--hidden` sets the MP
stack (one width per MP layer). `--activation` sets the activation of the input
embedding and the MP layers (`tanh` by default; `relu`, `softplus`, `sigmoid`,
`linear`). Every rule in a command starts from the same
initialization and sees the same data. One invocation writes one run ID,
`<model>_<task>_<YYYYMMDD_HHMMSS>_<hash>`, shared by `figure/`, `checkpoints/` and
`log/`; `python scripts/training/train_mpn.py --help` lists every flag.

### Sparse MP-layer inputs (top-k and grouped top-1 routing)

With `--mp-input-routing top<k>_abs` (`top1_abs`, `top4_abs`, …), each MP layer
keeps the `k` largest absolute components of its input per sample and time step,
after any MP-input RMS normalization, and zeroes the rest. It keeps the signed
values, prefers the lower index on ties, and uses the same vector for the forward
read, Hebbian write and eligibility. Residual skips carry the full stream. A layer
whose input has `k` or fewer components is left dense. The default is
`--mp-input-routing dense`.

`top1_abs` provides a control for temporal credit assignment in deep MPNs. Starting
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

Use `--mp-input-routing group8_top1_abs` to give each MP layer eight parallel
groups. Each input group chooses one signed largest-magnitude component per
sample and time step. An output row connects only to the corresponding input
group, so up to eight features can reach the layer while each row still has
one active input. This preserves the uncapped diagonal MP weight eligibility
within each layer. Cross-layer temporal credit follows `--cross-layer-steps`.

What decides whether the diagonal trace is exact is the number of active inputs
one row receives at a step, not the number the layer keeps. On a 128-wide input:

| Routing | Kept per step | Active inputs per row | Diagonal weight trace |
|---|---|---|---|
| `group8_top1_abs` | 8, one per group | 1 | equals row-local |
| `top8_abs` | 8, anywhere in the layer | 8 | approximation |

A group's winner may be a different unit at every step. The row then reads and
writes a different single entry of `M` each time. An entry is shaped by its own
weight and by no other weight of the row, so the entries still never couple.

Every MP layer uses the same grouping, so with equal layer widths group `g` of one
layer feeds only group `g` of the next: the MP stack is `G` independent columns,
each a narrow `top1_abs` network, and features from different groups meet only in
the input embedding and in the readout.

`group1_top1_abs` reproduces `top1_abs`. For a square layer of width 128,
`group128_top1_abs` gives 128 independent scalar MP branches. Groups are
contiguous and fixed across time, with any extra input or output units assigned
one each to the first groups. Every MP layer needs at least G inputs and G
outputs, so the command line rejects a `G` above the narrowest `--hidden` width.
Optional RMS normalization acts within groups. Residual skips carry the
original stream, and the input embedding and output readout keep their original
connectivity. Weight and trace tensors retain their dense shapes for checkpoint
and diagnostic compatibility. Cross-group entries do not contribute to MP
reads, writes, or weight gradients.

For continuous inputs within each block use `--mp-input-routing group8_dense`.
It has the same connectivity as `group8_top1_abs` and passes all signed
activities in each group to the MP read and Hebbian write. To encourage soft
competition during training, add `--mp-coactivation-beta BETA` (default 0).
For each trial, time step, and group, let $a_j$ denote a presynaptic activity
after the optional input normalization and routing. The penalty is

```math
C_g = \frac{\sum_{j\ne k} a_j^2 a_k^2}{\max(\sum_j a_j^2, 10^{-8})^2}.
```

A silent or one-active-input group contributes zero. Two equally active inputs
above the energy floor contribute 0.5. The objective adds `BETA * mean(C_g)`
over groups, trials, **all** time steps (including unscored memory writes),
and MP inputs with a producer in the network. The first MP input is included
when the embedding is trainable. An external input has no producer to train.
In local modes the derivative goes to the module that produced the group's
activity through its own eligibility. BPTT differentiates the full objective.
The training log and `runs__<rule>__train_coactivation` report the unweighted
training penalty when enabled. Task-loss curves and the validation scheduler
continue to use prediction loss.

```bash
python scripts/training/train_mpn.py --net dmpn --task twohop_K8_d4 --hidden 128 128 \
  --mp-input-routing group8_dense --mp-coactivation-beta 0.01 --lr-schedule constant \
  --rules bptt local_diag_rflo --seed 0
python notebooks/compare_mp_eligibility.py checkpoints/<run-id>/seed0/local_diag_rflo.pt
```

Compare against the same configuration at beta 0 and a grouped top-1 control.
The checkpoint diagnostic compares uncapped diagonal and exact row-local weight
eligibility on identical inputs and weights. It reports each layer's relative
Frobenius error pooled over trials and time (null for zero reference norm),
input coactivation and RMS across-trial output standard deviation.
`--chunk-size` defaults to one trial to limit exact-trace memory.

The default `--mp-weight-init-scale legacy` uses the original MP weight
initialization. With `--mp-weight-init-scale active_fanin`, each MP layer
multiplies its initial weights by `sqrt(input_width / active_inputs_per_row)`.
Dense routing has gain 1. Global top-k uses `min(k, input_width)` active inputs
per row. Grouped top-1 uses one for every group count, giving a gain of about
11.31 at width 128. The option applies once, independently of RMS normalization.
With `group<G>_dense`, active fan-in is the actual input width of each group.
The run's JSON config records gains in MP layer order as `mp_weight_init_gains`.
An uneven group-dense layer with active fan-in scaling has one gain per group.

For `twohop` tasks the training log reports one-hop and two-hop validation
accuracy at each recorded step. The plot-data file includes
`runs__<rule>__valid_one_hop` and `runs__<rule>__valid_two_hop`, indexed
by seed and recorded step, plus the corresponding `mean__` and `std__` curves.

```bash
python scripts/training/train_mpn.py --net dmpn --task wh_mid --hidden 16 16 \
  --mp-input-routing top1_abs --local-bias-mode exact --learning-signal exact_spatial \
  --rules local_diag_rflo local_exact_rowlocal bptt --cross-layer-steps 0 --seed 27
```

## Documentation

| Topic | File |
|---|---|
| Tasks, models, batch size, output layout, console log, cleaning, adding a task | [docs/training_and_outputs.md](docs/training_and_outputs.md) |
| `--learning-signal`, defaults, `--local-bias-mode`, supported combinations | [docs/learning_signals.md](docs/learning_signals.md) |
| Local readout heads, `--head-lr-mult`, `--lr-schedule` | [docs/local_readout_heads.md](docs/local_readout_heads.md) |
| `--input-mode` (`diag_mtrace`, `paired`) | [docs/input_modes.md](docs/input_modes.md) |
| Input-trace derivation and limitations | [docs/input_modulation_trace.md](docs/input_modulation_trace.md) |
| `--mp-type`, modulation bounds, `--lam`, `--eta`, `--rflo-trace-rho`, `--residual-scale` | [docs/plasticity_settings.md](docs/plasticity_settings.md) |
| Additive MPN equations and tests | [docs/additive_mpn.md](docs/additive_mpn.md) |
| `--mp-input-norm rms`: equations, trace-gain measurements | [docs/mp_input_norm.md](docs/mp_input_norm.md) |
| Analysis and diagnostic scripts in `notebooks/` | [docs/analysis_scripts.md](docs/analysis_scripts.md) |
