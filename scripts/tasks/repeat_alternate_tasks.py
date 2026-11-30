#!/usr/bin/env python
# coding: utf-8
"""
Inferring a hidden state from repeats and alternations, as a Task adapter for the
mpn_local_learning training loop (see scripts/tasks/tasks.py).

Why this task here: the answer at every step needs two things in a row, and the two
variants below take them apart under the same supervision. First each symbol has to
be compared with the one before it; then that noisy evidence has to be accumulated
over several steps. Every step is scored, so no learning rule is left without an
error signal, and the best achievable score is known.

One trial (defaults: p_repeat = 0.75, hazard = 0.025, 64 steps):

  hidden state   'repeat' or 'alternate'. Either one with probability 1/2 at the
                 first step; before every later step it switches with probability
                 `hazard`.
  symbol         A or B. The first is either one with probability 1/2. Every later
                 symbol equals the one before it with probability p_repeat in the
                 'repeat' state and 1 - p_repeat in the 'alternate' state.

The net sees one symbol per step and reports the hidden state at every step from
the second on. A single repeat or alternation says little (it comes from the other
state with probability 1 - p_repeat), so a good answer weighs the recent ones
together and gives way when several in a row point the other way.

Two variants, a paired control: the same trials (for the same seed and
architecture), the same targets and the same best achievable score. Only the input
coding differs.

  'sym'    the symbols: channel 0 = A, channel 1 = B.
  'trans'  how each symbol relates to the one before it: channel 0 = it repeats it,
           channel 1 = it differs. The first step, which has no previous symbol, is
           blank.

'trans' hands the net the comparison of neighbouring symbols, so what is left is
the accumulation. The first symbol carries no information about the state, which
is why both variants have the same optimum.

Framing (the same seam as two-hop recall: classification on logits):
  input  (B, T, 2): one of the two codings above.
  target (B, T, 2): the state, one-hot (output 0 = 'repeat', output 1 =
      'alternate'). The cost mask is 0 at the first step and 1 at every later one.
      Loss: masked softmax cross-entropy, averaged over the scored steps.
  metric: the training loop plots the cross-entropy. accuracy() is the fraction of
      scored steps whose larger logit names the state.

Reference predictors, the scale the scores are read on. Both use only the repeats
and alternations, so they apply to both variants:
  latest transition   the state suggested by the latest repeat or alternation
      alone: accuracy p_repeat, cross-entropy that of a p_repeat coin (0.75 and
      0.562 nats at the defaults).
  optimal filter      the probability of the state given every transition so far,
      for the true p_repeat and hazard. Nothing can do better; about 0.879 and
      0.297 nats at the defaults.
Between the two lies what accumulating evidence is worth. At the defaults the last
8 transitions carry 90 % of it; a smaller hazard or a p_repeat closer to 1/2
stretches that (see docs/training_and_outputs.md).

Run standalone for a quick look:  python repeat_alternate_tasks.py
"""
import numpy as np
import torch

import _bootstrap  # noqa: F401  (puts ../core on sys.path when run standalone)
from mpn import masked_cross_entropy_loss_and_grad


VARIANTS = ("sym", "trans")
# The index of a state, of the transition that state favors, and of the output unit.
REPEAT, ALTERNATE = 0, 1


def repeat_alternate_generator(n_trials, seq_len=64, p_repeat=0.75, hazard=0.025, rng=None):
    """Draw trials. Returns integer arrays of shape (n_trials, seq_len):
      'state'       the hidden state, REPEAT (0) or ALTERNATE (1)
      'symbol'      0 = A, 1 = B
      'transition'  REPEAT where the symbol equals the previous one, ALTERNATE where
                    it differs, and -1 at step 0 (no previous symbol)

    rng: an object exposing .random_sample / .randint (the np.random module for
    training, or a np.random.RandomState for a reproducible held-out set). Defaults
    to np.random.
    """
    n, T = int(n_trials), int(seq_len)
    rng = rng if rng is not None else np.random
    first_state = rng.randint(0, 2, size=n)
    first_symbol = rng.randint(0, 2, size=n)
    switches = rng.random_sample((n, T)) < hazard
    switches[:, 0] = False
    state = (first_state[:, None] + np.cumsum(switches, axis=1)) % 2
    differs = rng.random_sample((n, T)) >= np.where(state == REPEAT, p_repeat, 1.0 - p_repeat)
    differs[:, 0] = False
    symbol = (first_symbol[:, None] + np.cumsum(differs, axis=1)) % 2
    transition = differs.astype(np.int64)
    transition[:, 0] = -1
    return {"state": state.astype(np.int64), "symbol": symbol.astype(np.int64),
            "transition": transition}


# ─── Reference predictors (log-odds that the state is 'repeat') ───────────────
def _evidence(transition, p_repeat):
    """What one transition adds to the log-odds of 'repeat': + log(p / (1 - p)) for a
    repeat, the negative for an alternation, 0 where there is no transition."""
    weight = np.log(p_repeat / (1.0 - p_repeat))
    return weight * ((transition == REPEAT).astype(np.float64)
                     - (transition == ALTERNATE).astype(np.float64))


def _after_hazard(log_odds, hazard):
    """The log-odds of 'repeat' one step later, before that step's transition is seen:
    the state may have switched with probability `hazard`."""
    stay = np.log1p(-hazard)
    leave = np.log(hazard) if hazard > 0.0 else -np.inf
    return np.logaddexp(stay + log_odds, leave) - np.logaddexp(leave + log_odds, stay)


def latest_transition_log_odds(transition, p_repeat):
    """Log-odds of 'repeat' from the latest transition alone, (n, T); 0 at step 0."""
    return _evidence(np.asarray(transition), p_repeat)


def optimal_log_odds(transition, p_repeat, hazard):
    """Log-odds of 'repeat' given every transition up to and including each step,
    (n, T); 0 at step 0. This is the forward filter of the generating process, so no
    predictor that sees the same history scores a lower cross-entropy on average."""
    evidence = _evidence(np.asarray(transition), p_repeat)
    out = np.zeros_like(evidence)
    current = np.zeros(evidence.shape[0])
    for t in range(1, evidence.shape[1]):
        current = _after_hazard(current, hazard) + evidence[:, t]
        out[:, t] = current
    return out


def score(log_odds, state):
    """{'accuracy', 'loss'} of a predictor over the scored steps (every step but the
    first). `loss` is the cross-entropy in nats of the probabilities the log-odds
    stand for; a step with log-odds exactly 0 counts as half right."""
    sign = np.where(np.asarray(state) == REPEAT, 1.0, -1.0)[:, 1:]
    margin = sign * np.asarray(log_odds, dtype=np.float64)[:, 1:]
    right = np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, 0.5))
    return {"accuracy": float(right.mean()), "loss": float(np.logaddexp(0.0, -margin).mean())}


class RepeatAlternateTask:
    """Task adapter for inferring the hidden state from repeats and alternations
    (see the module docstring). Two-way classification at every step from the
    second on, scored with masked cross-entropy."""
    feat_dim = 2       # the two symbols ('sym') or the two kinds of transition ('trans')
    n_output = 2       # one logit per state
    # Accuracy can only move between p_repeat and the optimal filter's value, a few
    # points apart, so the training loop plots the cross-entropy. accuracy() is still
    # computed and logged to the console.
    metric = "loss"
    y_label = "cross-entropy (nats)"
    loss_and_grad = staticmethod(masked_cross_entropy_loss_and_grad)

    def __init__(self, variant="sym", p_repeat=0.75, hazard=0.025, seq_len=64):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.p_repeat = float(p_repeat)
        self.hazard = float(hazard)
        self.seq_len = int(seq_len)
        if not 0.5 < self.p_repeat < 1.0:
            raise ValueError("p_repeat must be above 0.5 and below 1")
        if not 0.0 <= self.hazard <= 0.5:
            raise ValueError("hazard must be in [0, 0.5]")
        if self.seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        self._valid = {}    # (n, valid_seed) -> cached fixed held-out trials

    # -- data ---------------------------------------------------------------
    def _sample(self, n, rng):
        """n fresh trials (see repeat_alternate_generator). rng is the np.random
        module (training) or a RandomState (held-out set)."""
        return repeat_alternate_generator(n, self.seq_len, self.p_repeat, self.hazard, rng)

    def _valid_set(self, task_params, train_params):
        n = int(train_params.get("valid_n_batch", 384))
        seed = int(task_params.get("valid_seed", 1234))
        if (n, seed) not in self._valid:
            self._valid[(n, seed)] = self._sample(n, np.random.RandomState(seed))
        return self._valid[(n, seed)]

    def _make_batch(self, trials, device, dtype):
        """inputs / labels / mask, each (B, T, 2). A code of -1 (the first step of
        'trans') matches neither channel and leaves the step blank."""
        code = trials["symbol"] if self.variant == "sym" else trials["transition"]
        channels = np.arange(2)
        inputs = torch.as_tensor(code[..., None] == channels, dtype=dtype, device=device)
        labels = torch.as_tensor(trials["state"][..., None] == channels, dtype=dtype, device=device)
        mask = torch.ones_like(labels)
        mask[:, 0, :] = 0.0
        return inputs, labels, mask

    # -- reference predictors -------------------------------------------------
    def reference(self, task_params, train_params):
        """The two reference predictors scored on the held-out set:
        {'latest transition': {'accuracy': .., 'loss': ..}, 'optimal filter': {...}}.
        The training loop prints them once and draws them on its figure."""
        trials = self._valid_set(task_params, train_params)
        transition, state = trials["transition"], trials["state"]
        return {
            "latest transition": score(latest_transition_log_odds(transition, self.p_repeat), state),
            "optimal filter": score(optimal_log_odds(transition, self.p_repeat, self.hazard), state),
        }

    # -- Task hooks -----------------------------------------------------------
    def init_params(self, task_params, train_params, net_params):
        """Set the net's input/output widths (2 -> 2) and record the task setup, the
        held-out seed and the reference predictors' held-out scores in task_params;
        no ring-task prefs."""
        if "n_neurons" in net_params:
            net_params["n_neurons"][0] = self.feat_dim
            net_params["n_neurons"][-1] = self.n_output
        else:
            net_params["n_input"] = self.feat_dim
            net_params["n_output"] = self.n_output
        net_params["prefs"] = None
        net_params.setdefault("loss_type", "MSE")
        task_params["n_input"] = self.feat_dim
        task_params["n_output"] = self.n_output
        task_params["variant"] = self.variant
        task_params["p_repeat"] = self.p_repeat
        task_params["hazard"] = self.hazard
        task_params["seq_len"] = self.seq_len
        task_params.setdefault("valid_seed", 1234)
        task_params["reference"] = self.reference(task_params, train_params)
        return task_params, train_params, net_params

    def valid_batch(self, task_params, train_params, device, dtype):
        """A FIXED held-out batch (seeded RandomState), identical across every rule
        and seed, and across the two variants (the same trials, coded differently)."""
        return self._make_batch(self._valid_set(task_params, train_params), device, dtype)

    def train_batch(self, task_params, train_params, batch, device, dtype):
        """A fresh random batch drawn from np.random (seeded per-seed in run_seed,
        so all rules in a seed see identical data)."""
        return self._make_batch(self._sample(batch, np.random), device, dtype)

    def accuracy(self, net, output, labels, mask, inputs, isvalid=False):
        """Fraction of scored steps whose larger logit names the state."""
        scored = mask.amax(dim=-1) > 0
        right = output.argmax(dim=-1) == labels.argmax(dim=-1)
        return float(right[scored].float().mean().item())


if __name__ == "__main__":
    task = RepeatAlternateTask()
    trials = task._sample(3, np.random.RandomState(0))
    print(f"defaults: p_repeat {task.p_repeat}, hazard {task.hazard}, {task.seq_len} steps")
    print("state: R = repeat, X = alternate;  vs previous: '=' the symbol repeats, '/' it differs")
    for i in range(3):
        print(f"  trial {i}")
        print("    state        " + "".join("RX"[s] for s in trials["state"][i]))
        print("    symbol       " + "".join("AB"[s] for s in trials["symbol"][i]))
        print("    vs previous  " + "".join(" =/"[c + 1] for c in trials["transition"][i]))
    pool = task._sample(20000, np.random.RandomState(1))
    for name, log_odds in (
            ("latest transition", latest_transition_log_odds(pool["transition"], task.p_repeat)),
            ("optimal filter", optimal_log_odds(pool["transition"], task.p_repeat, task.hazard))):
        s = score(log_odds, pool["state"])
        print(f"{name:>18}: accuracy {s['accuracy']:.3f}   cross-entropy {s['loss']:.3f} nats")
