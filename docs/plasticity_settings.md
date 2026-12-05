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
first from 0.92 to between 0.25 and 0.34. Its effect on accuracy, and on the gap between
`local_diag_rflo` and `local_exact_rowlocal`, has not been measured.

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
