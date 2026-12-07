# Training scripts, tasks and outputs

Details of the training entry points (`scripts/training/train_mpn.py`, `train_rnn.py`,
`train_gru.py`). The quick-start commands are in the [README](../README.md).

## Environment

`pip install -r requirements.txt` installs what the code imports: PyTorch, NumPy,
SciPy and Matplotlib (plus Pillow for two test files). The suite was
last verified with Python 3.9 and PyTorch 2.5.1.

The PyTorch build has to support the GPU. A Tesla V100 has compute capability 7.0,
which recent CUDA 13 builds no longer include: with such a build
`torch.cuda.is_available()` still returns `True`, but the first tensor moved to the
GPU fails with `CUDA error: no kernel image is available for execution on the
device`. `torch.cuda.get_arch_list()` shows what a build supports; it must contain
`sm_70` for a V100.

## Tasks, models and objectives

`--task` (the `RULESET`) selects the task:
- a ring-task name (`delaygo`, `contextdelaydm1`, …) → the multitask pipeline;
- `seqmnist` (28 rows × 28 px) or `seqmnist_pixel` (784 × 1 px) → sequential MNIST
  (reads the raw idx files directly, no torchvision);
- `adding` → the adding problem (seq_len=200, 2 marks); `adding_L<len>_m<marks>`
  sweeps the sequence length / mark count, e.g. `adding_L500_m3`;
- `twohop` → two-hop associative recall (4 symbols per set, 4 blank steps before
  the query); `twohop_K<symbols>_d<delay>` changes either, e.g. `twohop_K8_d6`.
  See [Two-hop associative recall](#two-hop-associative-recall) below.
- `wh_mid` / `wh_out` → nonlinear system identification, the two halves of a paired
  control; `_a<percent>`, `_b<percent>`, `_g<gain>` and `_T<steps>` change the
  system, e.g. `wh_mid_b95_g2p5_T32`.
  See [Nonlinear system identification](#nonlinear-system-identification) below.
- `repalt_sym` / `repalt_trans` → a hidden state inferred from repeats and
  alternations of two symbols, the two halves of a paired control; `_p<percent>`,
  `_h<percent>` and `_T<steps>` change the process, e.g. `repalt_sym_p60_h0p5_T128`.
  See [Repeat or alternate](#repeat-or-alternate-inferring-a-hidden-state) below.
- `succ_sym` / `succ_pair` → the next symbol under a table of followers that is hidden
  and new in every trial, the two halves of a paired control; `_K<symbols>`,
  `_p<percent>` and `_T<steps>` change the process, e.g. `succ_sym_K6_T48`.
  See [Which symbol comes next](#which-symbol-comes-next-a-table-learned-within-the-trial) below.

All tasks run for all three models and both BPTT and local learning. `train_gru.py`
trains a GRU (`core/gru.py`, PyTorch gate layout r/z/n) with the same lockstep
protocol: `bptt` is autograd through the unrolled recurrence; `local_diag_rflo` is a
GRU-specific RFLO in which every parameter keeps a per-unit eligibility trace gated by
that unit's own update gate `z` (the GRU analog of the leaky RNN's `alpha`) while the
recurrent sensitivity entering the gates through `W_rec` is dropped. It is exact when
`W_rec = 0` or `T = 1` and otherwise an approximation; readout gradients stay exact.
The default hidden width is 100 (three gate blocks, so about the leaky RNN's recurrent
parameter count at 180). `--learning-signal exact_spatial|layerwise_fa|dfa` and the
legacy `--feedback` work as in `train_rnn.py`. In both recurrent models the RFLO pass
takes its per-step output error from the task's loss: masked MSE inline, any other
loss (seq-MNIST's cross-entropy) through a forward-only pre-pass, so RFLO and BPTT
optimize the same objective. Before October 2026 the RNN's RFLO always used the MSE
error while reporting the task loss, so earlier `train_rnn.py` seq-MNIST RFLO curves
optimized MSE and are not comparable with new ones. Sequential MNIST
and two-hop recall use cross-entropy at the final step; ring tasks use masked MSE
at their scored times, the adding problem uses final-step MSE, the
nonlinear-system tasks use MSE at every step, the repeat/alternate tasks use
cross-entropy at every step but the first, and the successor tasks use cross-entropy
at every step. The task supplies the same
objective to all learning rules. The adding problem is a long-range
credit-assignment benchmark: its BPTT-vs-local gap should widen with sequence
length — the central question this project studies.

## Two-hop associative recall

`--task twohop` (`scripts/tasks/associative_recall_tasks.py`) separates one memory lookup
from two under an identical memory load. Each trial draws two fresh random
permutations, `f: A -> B` and `g: B -> C`, over `K` symbols per set:

| Steps | Input |
|---|---|
| `0 .. K-1` | the `K` pairs `(A_a, B_f(a))`, in random order |
| `K .. 2K-1` | the `K` pairs `(B_b, C_g(b))`, in random order |
| next `delay` steps | blank |
| final step | the query: one symbol |

| Query | Final input | Answer |
|---|---|---|
| one-hop | `B_b` | `C_g(b)` |
| two-hop | `A_a`, with `b = f(a)` | the same `C_g(f(a))` |

![One stored history asked as a one-hop and as a two-hop query: the two tables with
the route to the answer, and the input the network sees](../scripts/tasks/illustrations/twohop_task.png)

The figure shows one history (`K = 4`, delay 4) asked both ways. It is drawn from
the task's own generator by `scripts/tasks/illustrations/plot_twohop_task.py`;
`--symbols 8 --delay 15` draws the `twohop_K8_d15` layout instead.

The input has one channel per symbol (`3K` in all): a pair step lights two, the
query one. The output is a `K`-way classification scored with cross-entropy on the
final step only, so chance is `1/K`. The `A -> B` table always comes first: with
the opposite order a network could look `C` up while the `(A, B)` pair is shown and
store it under the key `A`, which would turn the two-hop query into a single lookup.

Training trials are two-hop with probability 0.5. The held-out set is fixed
(`task_params.valid_seed`, default 1234) and paired: each stored history is asked
once per query kind, with the same queried symbol and the same answer. The first
half of the batch holds the one-hop trials and the second half the two-hop trials
of the same histories, so a difference between the two halves is a difference in
the number of lookups and nothing else. `K`, the delay and the two-hop probability
are saved in `task_params` (`n_symbols`, `delay`, `p_two_hop`).

The training loop logs and plots the accuracy over the whole held-out set, in
which the two kinds weigh equally: solving one-hop while guessing two-hop gives
`0.5 + 0.5/K`, 62.5 % at `K = 4`. `TwoHopRecallTask.query_accuracy(output, labels,
inputs)` returns the two accuracies separately. The training loop prints them at
every recorded step and saves them in the `.npz` as `runs__<rule>__valid_one_hop`
and `runs__<rule>__valid_two_hop`.

## Nonlinear system identification

`--task wh_mid` and `--task wh_out` (`scripts/tasks/nonlinear_system_tasks.py`) ask the
network to imitate a hidden system online. Each trial is a fresh white-noise
waveform `x_t ~ N(0, 1)`, one scalar per step; the network sees only `x_t` and
predicts `y_t` at every step. The system has a fast memory, a slow memory and one
saturating nonlinearity, and starts each trial at zero:

```
fast memory   s_t = alpha * s_{t-1} + (1 - alpha) * x_t

wh_mid        y_t = beta * y_{t-1} + (1 - beta) * tanh(gain * s_t)
wh_out        r_t = beta * r_{t-1} + (1 - beta) * s_t,    y_t = tanh(gain * r_t)
```

The two tasks are a paired control: the same waveforms (for the same seed and
architecture), the same two memories and the same supervision; only the place of
the nonlinearity moves. In `wh_out` the two memories merge into one linear filter
and the nonlinearity is applied once, at the output. In `wh_mid` the slow memory
accumulates a signal that has already been transformed, so a large input counts
no more than a moderate one.

![One white-noise input through the wh_mid and the wh_out system: the blocks of each
system, the signals between them, and the target with the best linear filter's
prediction](../scripts/tasks/illustrations/nonlinear_system_task.png)

The figure runs one input through both systems at the default parameters. It is
drawn from the task's own code by
`scripts/tasks/illustrations/plot_nonlinear_system_task.py`; `--params` takes the
name fragments below (e.g. `--params b95_g2p5`).

| Name fragment | Sets | Default |
|---|---|---|
| `_a<percent>` | `alpha`, the fast memory | 0.6 (`_a60`) |
| `_b<percent>` | `beta`, the slow memory | 0.9 (`_b90`) |
| `_g<gain>` | `gain`, the input scale of the `tanh` | 6 |
| `_T<steps>` | sequence length | 64 |

`p` is the decimal point (`_g2p5`, `_b97p5`); the fragments go in any order after
`wh_mid` or `wh_out`.

The loss is the MSE over all steps, and the training loop plots it. The console's
accuracy columns show the skill relative to the best causal linear filter,
`1 - MSE_model / MSE_FIR`, on the same batch: 0 is as good as a linear filter, 1
is exact, and a network worse than the linear filter scores below 0 (an untrained
one far below). At the defaults a linear filter already explains about 90 % of the
target variance in both tasks, so the skill, not the raw MSE or R², says how much
of the nonlinear part was learned. The filter (`fir_order` lags plus an intercept)
is fitted by least squares on `fir_n` sequences from `fir_seed`, independent of the
training and held-out data. Its held-out MSE is saved as
`task_params.fir_valid_mse`, next to `variant`, `alpha`, `beta`, `gain`, `seq_len`
and `valid_seed`, so `1 - valid_MSE / fir_valid_mse` turns a saved validation
curve into the skill.

At `gain = 6` the two tasks have the same linear baseline but not the same
saturation: the `tanh` argument has a standard deviation of about 3.0 in `wh_mid`
and 1.25 in `wh_out`. `wh_mid_g2p5` matches the argument scale of the default
`wh_out` instead. `NonlinearSystemTask.targets(x)` also returns the fast state
`s_t`, which the training loop does not use.

## Repeat or alternate: inferring a hidden state

`--task repalt_sym` and `--task repalt_trans`
(`scripts/tasks/repeat_alternate_tasks.py`) ask the network to report, at every step,
a hidden state it is never shown. There are two symbols, A and B, and two states.
The state decides how the next symbol relates to the last one:

| | In the `repeat` state | In the `alternate` state |
|---|---|---|
| the next symbol repeats the last one | `p_repeat` (0.75) | `1 - p_repeat` (0.25) |
| the next symbol differs from it | `1 - p_repeat` (0.25) | `p_repeat` (0.75) |

The first state and the first symbol are each a fair coin flip. Before every later
step the state switches with probability `hazard` (0.025, about once in 40 steps).
A trial has 64 steps.

One repeat or alternation says little about the state, because both states produce
both. A good answer weighs the recent ones together and gives way when several in a
row point the other way.

The two tasks are a paired control: the same trials (for the same seed and
architecture), the same targets and the same best achievable score. Only the input
coding differs:

| Task | Input channels | Left to the network |
|---|---|---|
| `repalt_sym` | the symbol: `A`, `B` | compare each symbol with the one before it, then accumulate the evidence |
| `repalt_trans` | whether the symbol `repeats` the one before it or `differs`; step 0 is blank | accumulate the evidence |

![One trial as repalt_sym and repalt_trans code it: the two hidden states, the
target, the two inputs, and the probability of the repeat state from the latest
transition alone and from every transition so far](../scripts/tasks/illustrations/repeat_alternate_task.png)

The figure shows one trial as both tasks code it. It is drawn from the task's own
code by `scripts/tasks/illustrations/plot_repeat_alternate_task.py`; `--params` takes
the name fragments below (e.g. `--params p65_h1`).

| Name fragment | Sets | Default |
|---|---|---|
| `_p<percent>` | `p_repeat` | 0.75 (`_p75`) |
| `_h<percent>` | `hazard`, the switch probability per step | 0.025 (`_h2p5`) |
| `_T<steps>` | sequence length | 64 |

`p` is the decimal point (`_h0p5`, `_p62p5`); the fragments go in any order after
`repalt_sym` or `repalt_trans`.

The network has two outputs, one per state. The loss is the cross-entropy at every
step but the first, which has no transition to go by. The training loop plots the
cross-entropy; the console's accuracy columns show the fraction of scored steps
whose larger output names the state.

Scores on these tasks are read against two reference predictors. Both use only the
repeats and alternations, so they apply to both tasks:

| Predictor | What it uses | Accuracy | Cross-entropy |
|---|---|---|---|
| latest transition | the latest repeat or alternation alone | 0.750 | 0.562 nats |
| optimal filter | every transition so far, with the true `p_repeat` and `hazard` | 0.879 | 0.297 nats |

The values are for the defaults, over 200,000 trials. Guessing scores 0.5 and
0.693 nats, and no predictor that sees the same history has a lower expected
cross-entropy than the optimal filter. Between the two rows lies what accumulating
evidence is worth: 13 points of accuracy, but almost half of the cross-entropy,
which is why the training figure plots the cross-entropy.

`train_mpn.py` scores both predictors on the run's own held-out set. It prints them
under the header, draws them as dashed lines in both panels of the figure, and
saves them as `task_params.reference` in `config.json` and as `reference_names`,
`reference_accuracy` and `reference_loss` in the `.npz`. On the default held-out
set (384 trials, `valid_seed` 1234) they are 0.754 / 0.558 nats and 0.886 /
0.283 nats.

`p_repeat` and `hazard` set how much history the optimum uses. The last column is
the number of latest transitions with which the optimal filter still gets about
90 % of its accuracy gain over the latest transition alone (100,000 trials each;
tested at 1, 2, 3, 4, 6, 8, 12, 16, 24 and 32 transitions):

| Task name | `p_repeat` | `hazard` | Steps | Latest transition | Optimal filter | Transitions for 90 % of the gain |
|---|---|---|---|---|---|---|
| `repalt_sym` | 0.75 | 0.025 | 64 | 0.750 | 0.879 | 8 |
| `repalt_sym_p65_h1` | 0.65 | 0.01 | 64 | 0.650 | 0.841 | 16 |
| `repalt_sym_p60_h0p5_T128` | 0.60 | 0.005 | 128 | 0.600 | 0.825 | 32 |

A `p_repeat` nearer 1/2 makes each transition weaker and a lower `hazard` makes the
state last longer, so more transitions have to be combined.

The setup is saved in `task_params` (`variant`, `p_repeat`, `hazard`, `seq_len`,
`valid_seed`). `optimal_log_odds`, `latest_transition_log_odds` and `score` in the
task module compute the reference predictors for any trials.

## Which symbol comes next: a table learned within the trial

`--task succ_sym` and `--task succ_pair` (`scripts/tasks/successor_tasks.py`) ask the
network to name, at every step, the symbol that comes next. There are 4 symbols. In
every trial a hidden table gives each symbol one follower. The table is a random
permutation of the symbols, so a symbol can be its own follower. It is drawn afresh
for every trial and never shown.

| The next symbol is | Probability |
|---|---|
| the follower of the current symbol | `p_follow` (0.8) |
| any of the 4 symbols, each as likely | `1 - p_follow` (0.2) |

The first symbol is any of the 4. A trial has 32 steps.

Across trials every symbol is followed by each of the 4 equally often, so the weights
can learn nothing about the next symbol itself. The network has to pick up this
trial's table from this trial's symbols: store each pair "this symbol, then that one"
as it goes by, and find it again from its first symbol. The first time a symbol
appears its follower has not been shown yet. About 88 % of the steps show a symbol
that appeared before.

The two tasks are a paired control: the same trials (for the same seed), the same
network (both have 8 input channels, so the same seed gives the same initial
weights), the same targets and the same best achievable score. Only the second group
of input channels differs:

| Task | Channels 1 to 4 | Channels 5 to 8 | Left to the network |
|---|---|---|---|
| `succ_sym` | the current symbol | blank | keep the symbol of the step before, store the pair, find it again |
| `succ_pair` | the current symbol | the symbol of the step before; blank at step 0 | store the pair, find it again |

![One trial as succ_sym and succ_pair code it: the hidden table, the target, the
current symbol that both tasks show, the previous symbol that only succ_pair shows,
and the probability given to the current symbol's follower from the last follower
alone and from every symbol so far](../scripts/tasks/illustrations/successor_task.png)

The figure shows one trial as both tasks code it. It is drawn from the task's own
code by `scripts/tasks/illustrations/plot_successor_task.py`; `--params` takes the
name fragments below (e.g. `--params K5_p90`).

| Name fragment | Sets | Default |
|---|---|---|
| `_K<symbols>` | number of symbols, 2 to 8 | 4 |
| `_p<percent>` | `p_follow` | 0.8 (`_p80`) |
| `_T<steps>` | sequence length | 32 |

`p` is the decimal point (`_p87p5`); the fragments go in any order after `succ_sym`
or `succ_pair`. With `K` symbols the network has `2K` input channels and `K` outputs.

The network has one output per symbol. The loss is the cross-entropy at every step.
The training loop plots the cross-entropy; the console's accuracy columns show the
fraction of steps whose largest output names the next symbol. Every validation
record also prints that fraction for two kinds of step: `new`, where the symbol
appears for the first time in its trial, and `seen`, where it appeared before. The
plot-data file holds them as `runs__<rule>__valid_new` and `runs__<rule>__valid_seen`.

Scores on these tasks are read against two reference predictors. Both use only the
symbols, so they apply to both tasks:

| Predictor | What it uses | Accuracy | Cross-entropy | Accuracy on `new` / `seen` steps |
|---|---|---|---|---|
| last follower | what followed the current symbol the last time it appeared; a guess before that | 0.688 | 0.909 nats | 0.250 / 0.747 |
| optimal filter | every symbol so far, with the true `p_follow`: the posterior over all 24 tables | 0.782 | 0.686 nats | 0.403 / 0.834 |

The values are for the defaults, over 200,000 trials. Guessing scores 0.25 and
1.386 nats. An observer who knew the table from the start would score 0.85 and
0.588 nats, and no predictor that sees the same history has a lower expected
cross-entropy than the optimal filter. Between the two rows lies what there is to
gain from combining repeated sightings of a pair and from the table being a
permutation: a follower that one symbol has taken is unlikely to be another
symbol's. That is how the optimal filter is right on 40 % of the `new` steps. Its
accuracy is 0.25 at the first step, 0.73 at step 4, 0.80 at step 8 and 0.85 at the
last step.

`train_mpn.py` scores both predictors on the run's own held-out set. It prints them
under the header, draws them as dashed lines in both panels of the figure, and
saves them as `task_params.reference` in `config.json` and as `reference_names`,
`reference_accuracy` and `reference_loss` in the `.npz`. On the default held-out
set (384 trials, `valid_seed` 1234) they are 0.687 / 0.911 nats and 0.782 /
0.692 nats.

More symbols, a longer trial or another `p_follow` move the levels. Each cell is
accuracy / cross-entropy in nats:

| Task name | Symbols | `p_follow` | Steps | Last follower | Optimal filter | Table known from the start | Trials |
|---|---|---|---|---|---|---|---|
| `succ_sym` | 4 | 0.8 | 32 | 0.688 / 0.909 | 0.782 / 0.686 | 0.850 / 0.588 | 200,000 |
| `succ_sym_T64` | 4 | 0.8 | 64 | 0.709 / 0.893 | 0.816 / 0.638 | 0.850 / 0.588 | 100,000 |
| `succ_sym_p90` | 4 | 0.9 | 32 | 0.806 / 0.612 | 0.864 / 0.444 | 0.925 / 0.349 | 100,000 |
| `succ_sym_p70` | 4 | 0.7 | 32 | 0.584 / 1.104 | 0.701 / 0.879 | 0.775 / 0.780 | 100,000 |
| `succ_sym_K6_T48` | 6 | 0.8 | 48 | 0.649 / 1.144 | 0.753 / 0.852 | 0.833 / 0.719 | 20,000 |
| `succ_sym_K8_T64` | 8 | 0.8 | 64 | 0.63 / 1.32 | 0.74 / 0.97 | 0.825 / 0.804 | 1,000 |

The optimal filter weighs every table, and `K` symbols have `K!` of them, which is
why `K` stops at 8. With 8 symbols, scoring the default held-out set of 384 trials
of 32 steps took about 16 s, once at the start of a run; with 4 symbols it takes
well under a second.

The setup is saved in `task_params` (`variant`, `n_symbols`, `p_follow`, `seq_len`,
`valid_seed`). `optimal_probabilities`, `last_follower_probabilities` and `score` in
the task module compute the reference predictors for any trials.

## Activation function

`train_mpn.py --activation {tanh,relu,softplus,sigmoid,linear}` sets the activation
of the input embedding and of every MP layer; the readout stays linear. The default
`tanh` is the previous computation. All rules in a command use the same activation:
BPTT differentiates it by autograd, and the local rules use its derivative, so every
exactness statement (the top MP layer under `exact_spatial`, `--cross-layer-steps 1`
at `T=2`, `local_diag_rflo` = `local_exact_rowlocal` under any top-1 routing with the
RFLO trace-gain cap off) holds for each choice. At a pre-activation of exactly 0,
`relu` has derivative 0 in both.

The choice is saved as `activation` in `config.json`, in every checkpoint and in the
`.npz` metadata, and `load_net` restores it. When it is not `tanh` it also appears in
the console header and the figure title.

With `relu` the activities are non-negative and unbounded, so the Hebbian write
`eta * h * x^T` is non-negative and can be much larger than with `tanh`; `--eta` and
`--lam` values tuned for `tanh` may need to change. `train_rnn.py` and `train_gru.py`
do not take this flag and keep `tanh`.

## Batch size and long sequences

For long sequences, `train_mpn.py --batch-size 16` reduces the number of trials
per training update (default 128). Validation uses three times the training batch
size and evaluates in chunks of the training batch size. Both sizes are saved in
the experiment metadata. `--no-grad-align` disables the extra full-BPTT reference
passes used to log local/BPTT gradient cosine similarities; it does not disable
the `bptt` training rule or an exact-BPTT input update.

For example, a smaller-batch pixel-MNIST comparison with three MP layers:

```bash
python scripts/training/train_mpn.py --task seqmnist_pixel --hidden 128 128 128 \
  --residual --rflo-trace-rho 0.99 --lam 0.99 \
  --learning-signal exact_spatial --input-mode match --local-bias-mode direct \
  --cross-layer-steps 0 --modulation-mode hard --modulation-bound 1 \
  --rules local_direct local_diag_rflo bptt \
  --batch-size 16 --no-grad-align --steps 5000 --runs 3
```

Full BPTT retains the 784-step computation graph, including the per-sample
modulation matrices; use a smaller batch if it exceeds available GPU memory.
Reducing batch size changes samples per optimizer step, not sequence length or
the BPTT gradient definition. At batch 16, 5000 steps sample 80,000 images per
rule/seed, versus 640,000 at batch 128 (sampling is with replacement).

## One memory entry per unit under `fixed_random_top1` (`--mp-chains`)

With `--mp-input-routing fixed_random_top1` every MP unit reads one fixed unit of the
layer below. Of a layer's memory, a matrix of post by pre units per trial, only one
entry per post unit is then ever read or written. `--mp-chains` builds the same network
with those entries alone (`core/mpn_chains.py`):

```bash
python scripts/training/train_mpn.py --task twohop_K8_d15 --hidden 256 256 --no-residual \
  --eta 0.3 --lam 0.99 \
  --mp-input-routing fixed_random_top1 --mp-weight-init-scale active_fanin \
  --local-bias-mode exact --cross-layer-steps 0 --input-mode exact \
  --rules bptt local_direct local_diag_rflo \
  --optimizer adam --lr 0.001 --lr-schedule constant \
  --steps 30000 --runs 1 --seed 0 --mp-chains
```

It is the same model. The parameters, their initial values for a seed and the
checkpoints are those of a run without the flag. Outputs and gradients agree to rounding
for every rule, every `--input-mode` and `--local-bias-mode`, and with the loss at the
last step or at every step (`tests/test_mpn_chains.py` compares the two classes in
float64). A 200-step run of the command above at K=4 and width 128, in float32 on the
GPU, logged the same accuracies, losses and gradient cosines with and without the flag,
to every printed digit. Two things differ.

**Cost.** Milliseconds per training step with the three rules above (each rule's
gradient and update), on one A100, float32, batch 128, two MP layers unless stated:

| Task and width | Without the flag | `--mp-chains` |
|---|---|---|
| `twohop_K8_d15`, 256 | 681 | 88 |
| `twohop_K8_d15`, 256, `--input-mode match` | 455 | 66 |
| `twohop_K5_d15`, 256 | 551 | 73 |
| `twohop_K4_d15`, 256 | 509 | 68 |
| `twohop_K4_d15`, 128 | 207 | 68 |
| `twohop_K8_d15`, 1024 | not measured | 88 |
| `twohop_K8_d15`, 4096 | not measured | 155 |
| `twohop_K8_d15`, 256, four MP layers | not measured | 163 |
| `contextdelaydm1`, 256, `--input-mode diag_mtrace` | not measured | 307 |
| `contextdelaydm1`, 256, `--input-mode diag_mtrace`, four MP layers | not measured | 516 |

With the flag the time is set by the number of small operations per trial step, so it
grows with the trial length and the depth and hardly with the width: a
`contextdelaydm1` trial has about 145 steps.

The table leaves out the validation forward. The loop scores the held-out set at the
validation records only, every 100 training steps, for every rule and in three chunks
of the batch size. One such forward for the three rules takes about as long as one
training step (70 ms for `twohop_K8_d15` at width 256, 320 ms for `contextdelaydm1`).
Until 2 December 2026 the loop ran it after every update, which about doubled the time
of a run.

**How the local rules are computed.** By automatic differentiation instead of forward
traces. With one synapse per unit, each local rule is the gradient of the outputs
recomputed from one layer's activity with the memories above that layer held fixed:

| Parameters | Recomputed from |
|---|---|
| readout | the top layer's activity (the outputs themselves) |
| MP layer, `local_exact_rowlocal` and `local_diag_rflo` | that layer's activity, with its history through its own memory |
| MP layer, `local_direct`, and a bias with the direct factor | the embedding's activity: no memory is differentiated |
| embedding, `three_factor` | the embedding's activity |
| embedding, `diag_mtrace` | the first MP layer's activity, with what the embedding wrote into its memory |
| embedding, `exact`, and everything under `bptt` | nothing is held fixed |

A local run with the flag therefore gives the updates of the online rules without being
an online computation. In the console log its backward passes are counted under
`fwd ms`; `bwd ms` stays zero for the local rules.

The flag takes `--net dmpn`, `--no-residual` (the residual is on by default),
`--mp-input-norm none`, the `exact_spatial` signal, `--cross-layer-steps 0` and no
`--rflo-trace-rho`. Any other combination stops with one line that names what is
missing, before a network is built. The widths may differ between layers. The
activation, `--eta` per layer, `--lam`, `--mp-type`, the modulation mode and bound,
`--input-normalize` and the initial scale are free.

With the flag the run's `config.json` and each checkpoint's `net_params` hold
`"mp_chains": true`, and the header of the console log says `(chain computation)`;
without it none of these appear. `train_mpn.load_net(path)` returns the class the run
used. Both classes share one `state_dict`, so `load_net(path, chains=False)` gives a
`DeepMultiPlasticNet` with the same weights, which is what `forward`, `track_states` and
a layer's `M` need, and `chains=True` gives the chain class for any deep
`fixed_random_top1` checkpoint. `--no-mp-chains` switches the flag off again for a
caller that runs several commands in one process.

## Outputs and run IDs

Each run writes a two-panel (train / test) figure of the task's plotted metric,
accuracy or loss, to `figure/` with the
arrays behind it beside it (`.npz`), (MPN) trained nets to `checkpoints/`, and the
console output to `log/`. All four share one run ID, `<model>_<task>_<YYYYMMDD_HHMMSS>_<hash>`
(the timestamp is when the ID was created, so listings sort chronologically; the
12-hex-digit hash keeps invocations distinct even within the same second), for example:

```text
checkpoints/dmpn_contextdelaydm1_20261005_135103_a1b2c3d4e5f6/
  config.json
  seed288/
    bptt.pt
    local_diag_rflo.pt
    local_direct.pt
  seed289/
    ...
figure/dmpn_contextdelaydm1_20261005_135103_a1b2c3d4e5f6.png
figure/dmpn_contextdelaydm1_20261005_135103_a1b2c3d4e5f6.npz
log/dmpn_contextdelaydm1_20261005_135103_a1b2c3d4e5f6.log
```

One CLI invocation gets one folder, with a subfolder for each seed. Separate
invocations get different IDs even with identical settings. Batch size, learning
rate, steps, full architecture, input mode, modulation settings, and task setup
are saved in metadata rather than filenames. `config.json` is written before
training; each checkpoint also contains its own model, task, and training setup.
New checkpoints include two explicit DFA flags: `dfa_preset` records whether
`--dfa` was passed, and `uses_dfa` records whether that model's parameter updates
use DFA. With the preset, local-rule checkpoints have `uses_dfa=true` and the
full-BPTT baseline has `uses_dfa=false`; all have `dfa_preset=true`. Manually
configuring `direct_fa` can enable DFA without selecting the preset. The config
JSON includes both flags and `uses_dfa_by_rule`; its `uses_dfa` means any selected
model uses DFA. Hybrid BPTT with a trainable `three_factor` input embedding also
counts as using DFA when its feedback is `direct_fa`. Older files lack these flags;
absence does not mean false and cannot establish whether the CLI preset was used.
When checkpoint saving is disabled, the config JSON goes beside the figure.
RNN output naming is unchanged. Reload a saved figure without retraining via
`replot_from_npz("figure/<run-id>.npz")`; path helpers such as `data_path()`
refer to the current process's experiment. Explore results with the analysis
scripts in `notebooks/` (see [analysis_scripts.md](analysis_scripts.md)).

### A run that is stopped early (`--save-every`)

The checkpoints, the `.npz` and the figure are written when the run ends. A run stopped
before that leaves `config.json` and the log, and no weights or curve arrays.
`train_mpn.py --save-every N` also writes the checkpoints and the `.npz` after steps
`N`, `2N`, ... (default 0: only at the end):

```bash
python scripts/training/train_mpn.py --task contextdelaydm1 --hidden 128 128 \
  --steps 100000 --runs 1 --seed 0 --save-every 5000
```

- The files are the ones the end of the run writes, overwritten at each save, so
  `load_net`, `replot_from_npz` and the analysis scripts read a stopped run as they
  read a finished one. There is one file per rule and seed, not one per save.
- Every checkpoint has `steps_done`, the number of training steps its weights have
  taken: `--steps` after a finished run, fewer after a stopped one. A save at step `s`
  (counted from 0, as in the log) holds `s + 1` steps. With `N` a multiple of 100, the
  record interval, these are the weights the record of step `s` scored.
- The `.npz` has `steps_done` (one entry per seed) and `complete`. In a file from an
  unfinished run `complete` is False, the arrays have the shape of the finished run and
  the curves are nan at the records not made yet. Finished seeds are whole, a seed not
  started is all nan, and the mean and std use the seeds that have a value.
  `replot_from_npz` draws such a file up to its last record and adds
  `unfinished: <steps> of <total> steps` to the title.
- Each file is written under a temporary name (`.tmp`) and then renamed, so a run
  stopped while saving keeps the file of the save before.
- Training is unchanged: curves and final weights are bitwise those of the run without
  the flag. The log names the two destinations under its header and gets one line per
  save, `saved at step <s>: networks and curves`. One save of a two-layer, width-128
  run with two rules took about 0.05 s (two 0.7 MB checkpoints and the `.npz`; measured
  once, on an A100 node writing to the home filesystem).
- The saved files are for analysis. A run cannot be resumed from them: the optimizer
  state is not saved.
- The figure is still drawn only at the end. `train_rnn.py` and `train_gru.py` do not
  have the flag.

## Console log

Every `train_mpn.py` CLI invocation also mirrors stdout and stderr to
`log/<run-id>.log`, the same `<model>_<task>_<YYYYMMDD_HHMMSS>_<hash>` name as the
run's figure, `.npz` and checkpoint folder. The file opens under a temporary timestamped name
(`train_mpn_YYYYMMDD_HHMMSS_PID.log`, so even argument errors are captured) and is
renamed as soon as the run ID exists; both paths are printed at startup. The log
directory is anchored to the project root regardless of the working directory, and
output remains visible in the terminal. No extra flag is needed; importing
`train_mpn` and running `train_rnn.py` do not enable this logging, and
`train_mpn.py --help` prints the usage without creating a log file.

## Cleaning outputs

`clean.py` (project root) deletes STALE OUTPUTS only: the contents of
`checkpoints/`, `figure/`, `log/` and the
`notebooks/compare_mpn_rnn_performance/` and `notebooks/visualize_trained_networks/`
output folders.
Dry run by default; `python clean.py --run` deletes, `--keep '<glob>'` spares matching
entries, positional names limit it to some folders. `utils/clean.py` forwards to it.

`python utils/move_figures.py` sets the current contents of `figure/` aside instead of
deleting them: it moves every entry into `temp_figure/` (git-ignored) and leaves
`figure/` empty. Nothing is overwritten; when a name already exists in `temp_figure/`
nothing is moved. `clean.py` does not touch `temp_figure/`.

## Adding a task

To add a new task, implement a `Task` under `scripts/tasks/` (`init_params` / `valid_batch` /
`train_batch` / `accuracy`) and register it in `make_task`; the models and the
training loop don't change. A task may also define `reference(task_params,
train_params)`, the scores of fixed predictors on its held-out set as
`{name: {"accuracy": .., "loss": ..}}`; the training loop then prints them under the
header, draws them as dashed lines on the figure and saves them in the `.npz` (the
repeat/alternate and successor tasks do this). A task may also define
`query_accuracy(output, labels, inputs)`, the validation accuracy split by kind of
step as `{kind: accuracy}`; the training loop prints it with every validation record
and saves one `valid_<kind>` curve per kind (two-hop recall and the successor tasks
do this).
