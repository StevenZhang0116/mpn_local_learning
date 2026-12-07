# Plasticity and architecture settings

Forward-dynamics and objective options of `scripts/training/train_mpn.py`. Each one changes
the network that every rule trains, or what it is trained on, so paired comparisons must
share it. The per-step RMS
normalization of MP-layer inputs has its own page: [mp_input_norm.md](mp_input_norm.md).

## Additive and multiplicative MPNs (`--mp-type`)

`--mp-type mult` (default) uses `W_eff = W*(1+M)`; `--mp-type add` uses
`W_eff = W+M`. Both support `bptt`, `local_direct`, `local_diag_rflo`, and
`local_exact_rowlocal`, with `--net mpn1` or any depth of `--net dmpn`.
The choice is independent of the learning signal, residual connections,
input/bias policy, and `--cross-layer-steps` (their existing compatibility rules
still apply). BPTT remains full main-loss BPTT under `--input-mode match`.

For example, from the repository root:

```bash
python scripts/training/train_mpn.py --mp-type add --task contextdelaydm1 \
  --hidden 128 128 128 --no-residual --learning-signal local_readout \
  --rules local_direct local_diag_rflo local_exact_rowlocal bptt \
  --input-mode match --local-bias-mode match --cross-layer-steps 0 \
  --lam 0.99 --rflo-trace-rho 0.99 \
  --modulation-mode hard --modulation-bound 0.1 \
  --batch-size 128 --steps 5000 --runs 3 --lr 0.001
```

For one MP layer with an embedding, use `--hidden 128`; without an embedding,
also use `--net mpn1 --learning-signal exact_spatial`. For temporal cross-layer
correction, use `--learning-signal exact_spatial --cross-layer-steps 1`.

Additive `--modulation-bound B` bounds **absolute weight increments** in
`[-B,B]`, independently of W. It does not preserve weight signs. Multiplicative
bounds remain dimensionless gains. The example's `B=0.1` is a starting value,
not an established optimum: equal bounds/eta do not match the strength of the
two architectures. Tune the bound or smooth scale when comparing them.
The additive option changes neither the activation nor the Hebbian write rule;
eta remains at its existing setting. See [the equations and tests](additive_mpn.md).
Configuration JSON and checkpoints save the choice as `net_params.ml_params.mp_type`.

## Modulation bounds and regularization

`train_mpn.py` defaults to hard modulation bounds `[-1, 1]` and no regularization:
`MODULATION_MODE="hard"`, `MODULATION_BOUND=1.0`, `REG_LAMBDA=0.0` and
`COACTIVATION_REG=None`.
Use `--modulation-mode none` for unbounded writes,
`--modulation-mode hard --modulation-bound 1` for hard clipping, or
`--modulation-mode scaled_tanh --modulation-bound 1` for smooth `B*tanh(S/B)`
writes. The bound/scale must be finite and positive. Smooth writes apply the
update mask after the nonlinearity; hard clipping retains the existing order.
Local traces and cross-layer corrections include the selected write derivative
and frozen-state mask.

`--weight-decay 1e-4` (the module constant `REG_LAMBDA`) regularizes the trainable
weight matrices; biases are never regularized, and activities only by
`--coactivation-reg` (below). `--optimizer` chooses
how the coefficient is applied:

| `--optimizer` | Weight decay | Default coefficient |
|---|---|---|
| `adam` (default) | coupled L2: the penalty `(REG_LAMBDA / 2) * sum(W**2)` is added to the gradient, which Adam then rescales like any gradient | 0 |
| `adamw` | decoupled: `W <- W - lr * REG_LAMBDA * W` at every step, outside Adam's rescaling | 0.01, PyTorch's AdamW default |

With a coefficient of 0 the two make the same update, so `--optimizer adamw
--weight-decay 0` repeats an `adam` run. The choice applies to every learning rule.
Under AdamW the decay uses each parameter group's current learning rate: auxiliary
heads decay at `--head-lr-mult` times the base rate, and the plateau schedule lowers
the decay together with the rate. Decay is applied after gradient clipping and
does not enter the logged losses, the schedule or the alignment columns. The config
JSON and checkpoints store modulation bounds/activation/scale in
`net_params.ml_params`, the weight-decay coefficient in `train_params.reg_lambda` and
the optimizer in `optimizer`.

## Co-activation penalty on MP-layer inputs (`--coactivation-reg`)

Diagonal RFLO keeps, for each synapse, the sensitivity of its own memory to its own
weight. It drops the sensitivity of one synapse's memory to another synapse's weight.
Starting from none, a step creates such a cross term in proportion to `x_j * x_k`, the
product of two components of the layer's input at that step. With one nonzero component
per step none is created, and the diagonal trace equals the row-local one; the top-1
routings enforce that (see the README). `--coactivation-reg BETA` keeps
`--mp-input-routing dense` and penalizes the product instead:

```text
R(x) = sum_{j != k} x_j^2 x_k^2 / (sum_j x_j^2 + eps)^2        eps = 1e-6
```

- `R = 0` exactly when at most one component is nonzero, and `1 - 1/d` when `d`
  components are equal. `1 - R` is at most the largest component's share of
  `sum_j x_j^2` (up to `eps`): `R <= 0.05` means at least 95 % of it sits in one
  component.
- `R` does not change when `x` is scaled, as long as `sum_j x_j^2` is far above `eps`,
  so shrinking all activity does not lower it. `eps` bounds the gradient and makes `R`
  vanish smoothly at `x = 0`, a blank step.

The objective of every rule becomes `task loss + BETA * mean R`. `x` is the stream an MP
layer reads: the embedding's output for the first MP layer, the previous layer's output
stream for the others. The readout's input is not included. The mean runs over the MP
layers, the trials and the steps **before each trial's last scored step**. A write made
at that step or later cannot reach the trial's loss, so those steps are left free: on
`twohop` the query step is not penalized. A trial that is never scored contributes no
step.

| Rule | How it receives the penalty |
|---|---|
| `bptt` | autograd of the sum |
| local rules, MP layers | `BETA * dR/dh[n]` is added to the same-time learning signal at the boundary `h[n]`, after the signal from above has arrived there, and descends to the lower boundaries with it. Each layer's eligibility (row-local, diagonal or direct) multiplies the total |
| local rules, embedding | `match` / `three_factor`: through the signal at `h[0]`. `diag_mtrace`: the penalty on the layers above arrives through the first MP layer's trace, and the penalty on the embedding's own output is added at its own step. `exact`: the BPTT gradient of the penalized objective |

The local rules therefore treat the penalty as they treat the readout error: exactly along
same-time paths, and without the delayed credit through the memories of the layers above.
`tests/test_coactivation_reg.py` checks that the local gradient of the penalized objective
equals BPTT's where it does for the task loss alone: with `eta = 0` (all three rules, every
parameter), for the row-local rule below layers without plasticity, for the top layer, and
at two steps under `--cross-layer-steps 1`.

- `--coactivation-reg 0` measures `R` and logs it without penalizing. It is the control
  for a penalized run: its gradients are those of a run without the option.
- Each record prints `coactivation  L0=...  L1=...` under the rule's row: the mean `R` of
  each MP layer's input on that training batch, at the weights the update started from.
  The `.npz` holds the curves as `runs__<rule>__coactivation_L<n>`, with `mean__` and
  `std__`.
- Logged losses and the plateau schedule stay on the task loss. Gradient clipping and the
  BPTT-alignment columns use the gradient of the penalized objective, for the local rule
  and for its BPTT reference alike.
- It requires `--net dmpn`, `--mp-input-routing dense` and the `exact_spatial` signal, so
  it is not available with `--mp-chains`. `--mp-input-norm rms` is allowed: the penalty is
  taken on the stream before the normalization, which only rescales it.
- The value is saved as `coactivation_reg` in `net_params` (config JSON and checkpoints),
  at the top level of the config JSON and in the `.npz`. Without the option none of them
  has the key and nothing is computed.

```bash
python scripts/training/train_mpn.py --task twohop_K4_d15 --hidden 128 128 --no-residual \
  --eta 0.3 --lam 0.99 --mp-input-routing dense --input-mode match \
  --rules bptt local_direct local_diag_rflo \
  --lr-schedule constant --steps 15000 --runs 1 --seed 0 --coactivation-reg 1
```

Repeat the command with `--coactivation-reg 0` for the control. The penalty lowers what
it measures: in a 400-step check of this command at `--hidden 32 32`, `R` of the second MP
layer's input went from 0.94 to between 0.005 and 0.014 under the three rules, and of the
first from 0.92 to between 0.25 and 0.34.

What that does to the gap between `local_diag_rflo` and `local_exact_rowlocal` was
measured in the same setting with `local_diag_rflo` alone, seeds 0 to 2, 400 steps,
`BETA` 0 against 1, on the task-loss gradients of the 384 validation trials (means over
the seeds):

| | `R`, layer 1 | `R`, layer 2 | RFLO vs row-local, `W` of layer 1 | of layer 2 |
|---|---|---|---|---|
| `BETA = 0` | 0.92 | 0.91 | 0.21 | 0.35 |
| `BETA = 1` | 0.48 | 0.0065 | 0.24 | 0.0099 |

The last two columns are `|G_rflo - G_rowlocal| / |G_rowlocal|`. The second layer's
difference falls with its `R`, as the derivation says. The way the network gets there is
narrower than one input per unit: under dense routing all units of a layer read the same
vector, so a small `R` means one shared component. In all three seeds a single input
channel of the second layer is the largest in every trial at every step before the query,
holds 99.2 % of the input's squared norm on the steps that show a pair (99.9 % on blank
steps) and is nearly constant (-0.88 with a standard deviation of 0.05). The overall
difference is weighted by the gradient's squared norm and that channel's column holds
99.9 % of it: there the difference is 0.0003, and over the other 31 columns it is 0.30,
against 0.36 without the penalty. Accuracy is at chance in both arms at 400 steps (0.22
and 0.20, chance 0.25), so the check says nothing about learning. A per-unit version of
the same idea is the next section.

## Learned per-row input gains (`--mp-input-routing learned_row_gain`)

`fixed_random_top1` gives every unit one input, chosen at random before training. This
routing starts from the dense layer and lets each unit narrow its own input during
training. Every MP layer gets a matrix of preferences `P` (`n_out` by `n_in`, saved as
`mp_layers.<n>.row_pref`) whose rows lie on the simplex (`p_ij >= 0`, `sum_j p_ij = 1`),
and unit `i` reads the input through gains of its own:

```text
g_ij = p_ij / max_k p_ik          u_ij(t) = g_ij * x_j(t)
```

The read, the Hebbian write and every eligibility trace use `u` where they used `x`; the
residual skip carries `x` itself. The two ends are networks the repository already has:

- Uniform rows give `g = 1`, the dense layer. The network starts next to it: the rows are
  uniform up to a 1 % perturbation that breaks ties, drawn from a generator of their own,
  so every other parameter starts bitwise as in the dense network of the same seed.
- A one-hot row is a row of `fixed_random_top1`. For such a row `local_diag_rflo` has the
  exact row-local eligibility (with the RFLO gain cap off), whichever inputs the other
  rows read and whether or not two rows share a channel. A row that still mixes inputs is
  approximated as in the dense layer.

### The penalty

```text
R(P) = mean_i (1 - sum_j p_ij^2)  +  GAMMA * mean_j (sum_i p_ij - n_out / n_in)^2
```

The first term is zero when every row is one-hot. The second is zero when the rows share
the input channels evenly; without it nothing keeps two rows off the same channel. With
equal widths both vanish at a permutation matrix. The objective is the task loss plus
`BETA` times the sum of `R` over the MP layers: `--row-gain-reg BETA` (default 0) and
`--row-gain-balance GAMMA` (default 1).

### How the rows are updated

The rows are not in the Adam optimizer. After every optimizer step they take one
projected gradient step,

```text
P <- project(P - LR * (task gradient + BETA * dR/dP))
```

where the projection is the Euclidean one onto each row's simplex, which produces exact
zeros, and `--row-gain-lr LR` defaults to 0.01. Adam divides a step by the running size
of the gradient: any `BETA > 0` would then concentrate the rows at a speed set by the
learning rate alone, and gradient noise would move them as far as a consistent gradient.
With the plain step, `BETA` weighs the penalty against the task and `LR` sets the speed
of both. The task gradient of the rows of all layers is clipped as a group of its own at
the run's threshold, and weight decay does not act on the rows.

Under the penalty's first term alone, and while every entry of a row is positive, the
row's distance from uniform grows by the factor `1 + 2 * LR * BETA / n_out` per step: by
`e` every `n_out / (2 * LR * BETA)` steps. At the default `GAMMA` the second term shrinks
the part of the deviation that all rows share, and it leaves that rate to the rest.

`--row-gain-signal` chooses whether the rows see the task:

| Value | The rows descend | A local run stays local |
|---|---|---|
| `task` (default) | the task loss and the penalty | no: the rows' task gradient is BPTT's |
| `none` | the penalty alone | yes |

No local rule produces a gradient for the rows. Under `task`, `bptt` takes it by autograd
and a local rule takes it from one BPTT pass per step, the way `--input-mode exact` takes
the embedding's; with both, one pass serves both. The per-rule summary line of the log
then ends in `row_pref=BPTT pass (hybrid)`. Under `none` the rows follow the same path
under every rule and whatever the task. It is the control that separates a mask reached
gradually from a mask the task chose.

### What a run records

- Each record prints, under the rule's row,
  `row gains  L0: sum p^2=... one-hot=... channels=... grad task/penalty=.../...` with one
  group per MP layer: `sum_j p_ij^2` averaged over the rows (`1 / n_in` for uniform rows,
  1 when all are one-hot), the share of rows with a single nonzero entry, the number of
  input channels that are some row's largest, and the norms of the two terms of the step
  just taken (the task gradient after clipping, and `BETA * dR/dP`), each without its mean
  over a row. The first three describe the rows after that step.
- The `.npz` holds the curves as `runs__<rule>__row_<name>_L<n>`, with `mean__` and
  `std__`, for `<name>` in `concentration`, `one_hot`, `channels`, `penalty_rows`,
  `penalty_columns`, `task_grad` and `penalty_grad`.
- The four options are saved as `row_gain_reg`, `row_gain_balance`, `row_gain_lr` and
  `row_gain_signal` in `net_params` (config JSON and checkpoints), at the top level of the
  config JSON and in the `.npz`. The legacy tag gains `_rows-b<BETA>-g<GAMMA>-lr<LR>`,
  with `-notask` under `none`. Under any other routing none of these exists, and passing
  one of the flags is an error.
- For `local_diag_rflo`, the `cos W<top>` column of `--grad-align` is its agreement with
  the exact gradient in the top MP layer, where row-local is BPTT, at every record.
  `scripts/analysis/row_gain_check.py` compares the rules layer by layer in a saved run
  ([analysis_scripts.md](analysis_scripts.md#rflo-against-row-local-under-learned_row_gain)).

### What is exact, and what it needs

`tests/test_learned_row_gain.py` compares, in float64:

- uniform rows with the dense network and one-hot rows with `fixed_random_top1` of the
  same assignment: outputs and every gradient of the four rules, with and without the
  residual, with `--cross-layer-steps 1`, `--mp-input-norm rms`, `--mp-type add`, each
  `--input-mode`, unequal widths and `--rflo-trace-rho`;
- rows in between with the dense network that has weights `g * W` and per-synapse write
  rates `g * eta` (`g^2 * eta` for the additive type), which is the same network: outputs
  and every gradient of the four rules, under each of those options;
- BPTT's gradient of the rows with finite differences, each row's largest entry included;
- row-local with BPTT in the top MP layer for any rows, and in every layer at two steps
  under `--cross-layer-steps 1`;
- `local_diag_rflo` with row-local on the one-hot rows of a layer whose other rows are
  not.

The routing requires `--net dmpn` and the `exact_spatial` signal. It is refused with
`--mp-chains`, with `--coactivation-reg`, with random feedback (`layerwise_fa`, `dfa`,
`--dfa`) and with the local readout heads (`local_readout`, `mixed`): none of those
combinations has a comparison test. `--mp-weight-init-scale active_fanin` leaves the
initial weights at their dense values, since every row starts with all its inputs.

Not included: a local rule for the rows themselves, and the chain computation for a
network whose rows have all become one-hot.

### A 400-step check

`twohop_K4_d15`, `--hidden 32 32 --no-residual --eta 0.3 --lam 0.99 --input-mode match`,
three rules, seed 0, on a CPU node, nothing saved. `--row-gain-reg 40 --row-gain-lr 0.01`
is far stronger than a training run would use: it was chosen so that the rows concentrate
within the 400 steps (`n_out / (2 * LR * BETA)` = 40 steps).

| `--row-gain-signal` | Rule | `sum p^2` at step 399, layer 1 / layer 2 | One-hot rows | Channels in use, of 32 |
|---|---|---|---|---|
| `task` | BPTT | 0.98 / 0.90 | 94 % / 72 % | 32 / 30 |
| `task` | direct | 0.93 / 0.99 | 81 % / 94 % | 31 / 32 |
| `task` | diagonal RFLO | 0.93 / 0.99 | 81 % / 94 % | 31 / 32 |
| `none` | all three | 0.57 / 0.48 | 9 % / 3 % | 28 / 27 |

- Under `none` the three rules record the same values at every step, and `sum p^2 - 1/n`
  grows at 0.0494 to 0.0496 per step between steps 25 and 175, against `4 * LR * BETA /
  n_out` = 0.05: the distance from uniform grows by `e` every 40 steps, as predicted.
- Under `task` the rows are ahead: in the first MP layer `sum p^2` passes 0.1 near step
  145 under BPTT, against step 255 under `none`. The task gradient moves the rows further
  from uniform in the first steps than the initial perturbation does, and the penalty
  amplifies what it finds.
- The two terms of the step change places. The rows' task gradient has norm 2.0 per layer
  at the first step, 0.2 to 0.7 over the next 75 and 0.005 to 0.02 once the rows are
  concentrated: the gain's derivative holds `1 / max_k p_ik`, which falls from `n_in` to
  1. The penalty's term grows from 0.08 to 14. At this `BETA` the rows are driven by the
  penalty from about step 50 on.
- Without the penalty (`--row-gain-reg 0`, `task`, BPTT), 400 steps at `--row-gain-lr
  0.01` move a row's distance from uniform to about 12 % of the row's norm, and at 0.001
  to about 2.5 %. A random walk with the logged step sizes would give a distance of
  0.016 where 0.02 was found, which suggests that at this stage the rows' task gradient
  is mostly uncorrelated from batch to batch; that was not measured directly. With the
  rows almost still (`--row-gain-lr` 0.0001 or 0.001) the norm stays at 0.5 to 2.3 after
  the first step, against 0.3 to 1.1 at 0.01, so part of the gradient seems to be
  removed by a small move of the rows. At `--hidden 128 128` and 0.01 the norm is the
  same size (0.3 to 1.2 per layer after the first steps), which is what the default of
  0.01 rests on: a gain changes by about half a percent per step.
- Validation accuracy stays near chance (0.19 to 0.33, chance 0.25) through the 400
  steps of the penalized runs, while the three runs without the penalty are at 0.36 to
  0.50 at steps 350 and 399. Rows that concentrate this early leave a network that is
  close to top-1 for most of the 400 steps. The check exercises the code path and says
  nothing about what a slower schedule learns.

Milliseconds per training step, by rule (BPTT / direct / diagonal RFLO):

| Routing | CPU node, width 32, `match` | `exact` | One A100, width 128, `exact` | width 256, `exact` |
|---|---|---|---|---|
| `dense` | 70 / 77 / 116 | 70 / 148 / 187 | 33 / 71 / 87 | 68 / 146 / 197 |
| `fixed_random_top1` | 85 / 97 / 136 | 87 / 183 / 224 | 35 / 78 / 94 | 85 / 187 / 242 |
| `learned_row_gain`, `none` | 76 / 86 / 125 | 78 / 163 / 204 | 33 / 73 / 88 | 88 / 192 / 247 |
| `learned_row_gain`, `task` | 83 / 168 / 208 | 83 / 167 / 207 | 39 / 78 / 94 | 95 / 199 / 254 |

Under `--input-mode match` the `task` signal adds one BPTT pass to each local rule. Under
`--input-mode exact` that pass is already there and the signal costs a few percent. The
three rules together take 0.21 s per step at width 128 and 0.55 s at width 256 on the
A100, against 0.19 s and 0.41 s for the dense network. The figures are means over
windows of 20 steps in `float32`; the alignment diagnostic is outside these timers.

### Comparison with the fixed routing

The question the routing was built for is whether rows that narrow during training reach
a two-hop solution in fewer steps than a random assignment fixed at step 0. At
`twohop_K4_d15` and width 128 that assignment held two-hop above 0.9 from step 22600
under BPTT, diagonal RFLO followed it and `local_direct` stalled at 0.66
([fixed_random_top1_twohop.md](fixed_random_top1_twohop.md)). Four arms with the same
seed answer it: `dense`, `fixed_random_top1`, and `learned_row_gain` with `task` and with
`none`. The `fixed_random_top1` arm at width 128 is that saved run,
`dmpn_twohop_K4_d15_20261129_211727_8e51f9ad4bc5` (30000 steps, the three rules,
`--mp-weight-init-scale active_fanin`); the other three are

```bash
python scripts/training/train_mpn.py --task twohop_K4_d15 --hidden 128 128 --no-residual \
  --eta 0.3 --lam 0.99 --mp-input-routing dense \
  --local-bias-mode exact --cross-layer-steps 0 --input-mode exact \
  --rules bptt local_direct local_diag_rflo \
  --optimizer adam --lr 0.001 --lr-schedule constant --steps 30000 --runs 1 --seed 0
```

and the same command with `--mp-input-routing dense` replaced by

```bash
  --mp-input-routing learned_row_gain --row-gain-reg 6.4 --row-gain-signal task
  --mp-input-routing learned_row_gain --row-gain-reg 6.4 --row-gain-signal none
```

With the default `--row-gain-lr 0.01`, `--row-gain-reg 6.4` makes a row's distance from
uniform grow by `e` every 1000 steps at width 128. Under `none` nothing but the penalty
moves the rows, so their path is known before the run. Iterating the row update alone
(the rows of seed 0, `float32`, no forward pass) gives, as ranges over the two MP layers:

| Width, `BETA` | Steps per e-fold | `sum p^2` passes 0.1 | 0.5 | 0.9 | Every row one-hot from | Channels at the end |
|---|---|---|---|---|---|---|
| 128, 6.4 | 1000 | 9100 | 12500 to 12900 | 15500 to 16000 | 21600 to 21900 | 128 / 128 |
| 128, 12.8 | 500 | 4600 | 6200 to 6500 | 7800 to 8000 | 10800 to 11200 | 128 / 128 |
| 32, 40 | 40 | 257 | 387 to 404 | 487 to 508 | 586 to 620 | 32 / 32 |

- The rows end at a permutation in every case: each input channel is read by exactly one
  unit, as under `fixed_random_top1` with equal widths.
- The last line is the `none` arm of the 400-step check, whose logged rows it reproduces
  to the five printed digits at every common record step.
- At a fixed width the step numbers scale with `1 / BETA`: doubling it halved them to
  within 2 %. They do not carry from one width to another in e-folds (all rows are
  one-hot after 22 at width 128, after 15 at width 32).
- Under `task` the rows were 2.75 e-folds ahead in the 400-step check. The lead at
  width 128 has not been measured.

So at `--row-gain-reg 6.4` the rows of the `none` arm stay within 10 % of uniform in
`sum p^2` for the first 4000 steps, narrow between steps 4000 and 16000, and are all
one-hot for the last 8000 of the 30000 steps. Whether that schedule is a good one is part
of what the runs measure.

To read: the step at which two-hop validation accuracy passes 0.9 in each arm, where
`one-hot` reaches 1 in the two learned arms, whether accuracy holds through the
concentration, and `task` against `none`. `--input-mode exact` gives the local rules the
BPTT gradient of the embedding, as in the saved runs, so the `task` arm shares that pass.

## Modulation decay (`--lam`)

Use `--lam 0.9` to set the fixed modulation decay in every MP layer to 0.9 for
all training rules. The value must be finite and in `[0, 1)`. Without this flag,
the existing `m_time_scale=4000` setup gives lambda=0.99 at dt=40. An explicit
value is saved as `net_params.ml_params.lam_clamp`, replacing `m_time_scale`;
the core initializes lambda from it and derives the corresponding time constant.
Eta is set separately by `--eta` (next section). This parameter is separate from
the RFLO trace-gain cap below.

## Hebbian write rate (`--eta`)

Use `--eta 0.3` to set the fixed Hebbian write rate eta of every MP layer. It is
saved as `net_params.ml_params.eta_clamp`, which also initializes the (untrained)
eta parameter because `eta_init='eta_clamp'`; without the flag the core's 1.0
applies. One value per MP layer, e.g. `--eta 0.3 0.1 0.1` with
`--hidden 128 128 128` (bottom to top), instead writes per-layer
`net_params.ml_params<idx>` dictionaries: copies of the shared `ml_params` with
their own `eta_clamp`, indexed in the full architecture, so under `--net dmpn` MP
layer i is `ml_params<i+1>` (the input embedding occupies index 0).
`DeepMultiPlasticNet` reads a layer's own dictionary in preference to the shared
one, so checkpoints and `config.json` restore the per-layer rates unchanged; an
all-equal list collapses to the shared form. Values must be finite; `0` freezes M
at zero and a negative value is anti-Hebbian. Because the diagonal-RFLO trace gain
is `lambda + eta*phi'*x**2*W`, a smaller eta is the most direct way to keep that
gain below 1 without the `--rflo-trace-rho` cap; like `--lam`, it changes the
forward dynamics for every rule, so paired comparisons must share it. The first
seed's architecture printout shows each layer's `Eta_init`.

## RFLO trace-gain cap (`--rflo-trace-rho`)

For diagonal RFLO, `--rflo-trace-rho 0.99` optionally caps the MP-weight trace
recurrence gain. With `k = assoc * eta * phi_prime * x**2`, the candidate update is
`A_new = clip(lambda + k*W, -rho, rho)*A_old + k*(1+M)`; existing update masks,
write derivatives, and frozen-state gates are then applied in their usual order.
For additive MPNs the candidate is `A_new = clip(lambda + k, -rho, rho)*A_old + k`.
`rho` must be finite and strictly between 0 and 1. Omit the flag to retain the
original recurrence. This is an additional eligibility approximation: it limits
repeated amplification of old traces, but does not guarantee better gradient
alignment or training performance. It does not cap the drive term, forward
modulation, exact bias traces, or input-layer sensitivity traces. Direct,
row-local, and BPTT gradients do not use this cap. For an isolated comparison,
use `--input-mode match --local-bias-mode direct --cross-layer-steps 0`.

The cap is saved as `net_params.ml_params.rflo_trace_rho` in checkpoints and
`config.json`. Legacy checkpoints with no such field use the original recurrence.

## Residual branch scaling (`--residual-scale`)

To scale residual MP branches, add `--residual --residual-scale 0.5`.
Each equal-width block then computes `h_out = h_in + 0.5 * a`, where `a` is the block's
activation (`tanh(z)` by default, see `--activation`).
The fixed, nonnegative scale defaults to `1.0`; the identity path has unit gain.
Unequal-width blocks keep `h_out = a` and the existing disabled-skip warning.
Non-default scales require residuals to be enabled. Scale `0` is supported as an
identity-limit diagnostic, not a suggested training setting.

The Hebbian write uses raw `a`, not the scaled residual increment. Local MP weight
and bias gradients receive the branch-scaled learning signal, while the raw
eligibility-trace recurrences stay unchanged. Spatial Jacobians, input traces,
and the optional one-hop cross-layer correction include the corresponding branch
gain. BPTT differentiates the same forward dynamics exactly. Heads still read
`h_out`; their gradients are not separately scaled. This forward hyperparameter
applies to every learning rule and is distinct from `--local-signal-alpha`
(mixed learning signals). Checkpoints, JSON/NPZ metadata and plot labels
record it; old checkpoints without the field use `1.0`.
