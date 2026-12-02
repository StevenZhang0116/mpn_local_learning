#!/usr/bin/env python
# coding: utf-8
"""
Learning within a trial which symbol follows which, as a Task adapter for the
mpn_local_learning training loop (see scripts/tasks/tasks.py).

Why this task here: to name the next symbol, a network has to store each pair "this
symbol, then that one" as it goes by and find it again later from its first symbol.
Storing the pair takes the symbol of the step before, which is itself a memory. The
two variants below are the same trials with and without that first memory handed
over, so they separate one use of memory from two in a row under the same
supervision. Every step is scored, so no learning rule is left without an error
signal, and the best achievable score is known.

One trial (defaults: 4 symbols, p_follow = 0.8, 32 steps):

  hidden table   every symbol has one follower: a random permutation of the K
                 symbols, drawn afresh for every trial and never shown. A symbol may
                 be its own follower.
  symbols        the first is any of the K with equal probability. Every later one
                 is the follower of the symbol before it with probability p_follow;
                 otherwise it is drawn from all K with equal probability.

The net sees one symbol per step and names, at every step, the symbol that comes
next. The first time a symbol appears its follower has not been shown, and the only
clue is which followers the other symbols have already taken; from its second
appearance on, its follower has been shown at least once.

Two variants, a paired control: the same trials (for the same seed), the same
network (both have 2K input channels, so the same seed gives the same initial
weights), the same targets and the same best achievable score. Only the second group
of input channels differs.

  'sym'    channels 0 .. K-1: the current symbol. Channels K .. 2K-1 stay blank.
  'pair'   channels 0 .. K-1: the current symbol. Channels K .. 2K-1: the symbol of
           the step before (blank at the first step).

'pair' hands the net the previous symbol, so the pair to store is on the input of a
single step, and what is left is to store it and to find it again. In 'sym' the net
has to hold the previous symbol itself and store the pair from that.

Framing (the same seam as the repeat/alternate tasks: classification on logits):
  input  (B, T, 2K): one of the two codings above.
  target (B, T, K): the next symbol, one-hot. The cost mask is 1 at every step.
      Loss: masked softmax cross-entropy, averaged over the steps. Guessing scores
      1/K and ln K nats.
  metric: the training loop plots the cross-entropy. accuracy() is the fraction of
      steps whose largest logit names the next symbol. query_accuracy() splits it by
      what can be known: 'new' for the steps whose symbol appears for the first time
      in the trial, 'seen' for the others.

Reference predictors, the scale the scores are read on. Both use only the symbols,
so they apply to both variants:
  last follower    every symbol will be followed by what followed it the last time
      it appeared: one stored pair per symbol, with the probability that a single
      sighting of a pair warrants, and a guess before a symbol's second appearance.
      About 0.69 and 0.91 nats at the defaults.
  optimal filter   the probability of each next symbol given every symbol so far,
      for the true p_follow: the posterior over all K! tables. Nothing can do
      better; about 0.78 and 0.69 nats at the defaults.
Between the two lies what there is to gain from combining repeated sightings of a
pair and from the table being a permutation (a follower already taken by one symbol
is not the follower of another). An observer who knew the table from the start would
be right on p_follow + (1 - p_follow) / K of the steps (0.85 at the defaults).

Run standalone for a quick look:  python successor_tasks.py
"""
import itertools
import math

import numpy as np
import torch

import _bootstrap  # noqa: F401  (puts ../core on sys.path when run standalone)
from mpn import masked_cross_entropy_loss_and_grad


VARIANTS = ("sym", "pair")
# The optimal filter weighs every table, and there are K! of them (40320 for K = 8).
MAX_SYMBOLS = 8


def successor_generator(n_trials, seq_len=32, n_symbols=4, p_follow=0.8, rng=None):
    """Draw trials. Returns arrays:
      'table'     (n, K) int       the follower of each symbol, one permutation per trial
      'symbol'    (n, T + 1) int   the symbols. symbol[:, t] is shown at step t (t < T),
                                   and symbol[:, t + 1] is what has to be named there.
      'followed'  (n, T + 1) bool  True where the symbol was produced as the follower of
                                   the one before it, False where it was drawn from all
                                   K (always at position 0). A free draw can land on the
                                   follower too.

    rng: an object exposing .random_sample / .randint (the np.random module for
    training, or a np.random.RandomState for a reproducible held-out set). Defaults
    to np.random.
    """
    n, T, K = int(n_trials), int(seq_len), int(n_symbols)
    rng = rng if rng is not None else np.random
    table = np.argsort(rng.random_sample((n, K)), axis=1).astype(np.int64)
    followed = rng.random_sample((n, T + 1)) < p_follow
    followed[:, 0] = False
    free = rng.randint(0, K, size=(n, T + 1))
    symbol = np.empty((n, T + 1), dtype=np.int64)
    symbol[:, 0] = free[:, 0]
    rows = np.arange(n)
    for t in range(1, T + 1):
        symbol[:, t] = np.where(followed[:, t], table[rows, symbol[:, t - 1]], free[:, t])
    return {"table": table, "symbol": symbol, "followed": followed}


def seen_before(symbol, n_symbols):
    """(n, T) bool: whether the symbol shown at each step appeared at an earlier step
    of its trial, so that its follower has been shown at least once."""
    shown = np.asarray(symbol)[:, :-1, None] == np.arange(int(n_symbols))
    earlier = np.cumsum(shown, axis=1) - shown
    return (earlier * shown).sum(axis=-1) > 0


# ─── Reference predictors (probability of each next symbol, (n, T, K)) ────────
def last_follower_probabilities(symbol, n_symbols, p_follow):
    """The next symbol from one remembered pair per symbol: what followed the current
    symbol the last time it appeared. A single sighting of a pair shows the true
    follower with probability p_follow + (1 - p_follow) / K, which puts the
    remembered follower next with probability p_follow * (p_follow +
    (1 - p_follow) / K) + (1 - p_follow) / K (0.73 at the defaults); the other
    symbols share the rest. Before a symbol's second appearance every next symbol
    has probability 1 / K."""
    symbol = np.asarray(symbol)
    n, K = symbol.shape[0], int(n_symbols)
    rows = np.arange(n)
    free = (1.0 - p_follow) / K
    again = p_follow * (p_follow + free) + free
    remembered = np.full((n, K), -1)
    out = np.full((n, symbol.shape[1] - 1, K), 1.0 / K)
    for t in range(out.shape[1]):
        current = symbol[:, t]
        guess = remembered[rows, current]
        known = guess >= 0
        out[known, t] = (1.0 - again) / (K - 1)
        out[rows[known], t, guess[known]] = again
        remembered[rows, current] = symbol[:, t + 1]
    return out


def optimal_probabilities(symbol, n_symbols, p_follow):
    """The probability of each next symbol given every symbol up to and including each
    step. All K! tables start equally likely; every pair of neighbouring symbols
    reweighs them (by p_follow + (1 - p_follow) / K if the table has that pair, by
    (1 - p_follow) / K if not). This is the forward filter of the generating process,
    so no predictor that sees the same history scores a lower cross-entropy on
    average."""
    symbol = np.asarray(symbol)
    n, K = symbol.shape[0], int(n_symbols)
    tables = np.array(list(itertools.permutations(range(K))))          # (K!, K)
    free = (1.0 - p_follow) / K
    log_hit, log_miss = math.log(p_follow + free), math.log(free)
    out = np.empty((n, symbol.shape[1] - 1, K))
    chunk = max(1, 2_000_000 // len(tables))
    for start in range(0, n, chunk):
        part = symbol[start:start + chunk]
        log_weight = np.zeros((part.shape[0], len(tables)))
        for t in range(out.shape[1]):
            followers = tables[:, part[:, t]].T                         # (trials, K!)
            weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
            weight /= weight.sum(axis=1, keepdims=True)
            for v in range(K):
                out[start:start + chunk, t, v] = free + p_follow * (weight * (followers == v)).sum(axis=1)
            log_weight += np.where(followers == part[:, t + 1, None], log_hit, log_miss)
    return out


def score(probabilities, symbol):
    """{'accuracy', 'loss'} of a predictor over every step. `loss` is the cross-entropy
    in nats: minus the log of the probability given to the symbol that came next. A
    step is right when that symbol has the largest probability; when several symbols
    share the largest, the step counts as one part in as many."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    target = np.asarray(symbol)[:, 1:]
    given = np.take_along_axis(probabilities, target[..., None], axis=-1)[..., 0]
    top = probabilities.max(axis=-1)
    tied = np.isclose(probabilities, top[..., None], rtol=0.0, atol=1e-9).sum(axis=-1)
    right = np.where(np.isclose(given, top, rtol=0.0, atol=1e-9), 1.0 / tied, 0.0)
    return {"accuracy": float(right.mean()), "loss": float(-np.log(given).mean())}


class SuccessorTask:
    """Task adapter for naming the next symbol under a hidden table of followers (see
    the module docstring). K-way classification at every step, scored with masked
    cross-entropy."""
    # The training loop plots the cross-entropy: it separates the two reference
    # predictors better than the accuracy does (at the defaults they lie a third of the
    # way from guessing to the optimum apart, against a fifth). accuracy() and
    # query_accuracy() are still computed and logged to the console.
    metric = "loss"
    y_label = "cross-entropy (nats)"
    loss_and_grad = staticmethod(masked_cross_entropy_loss_and_grad)

    def __init__(self, variant="sym", n_symbols=4, p_follow=0.8, seq_len=32):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.n_symbols = int(n_symbols)
        self.p_follow = float(p_follow)
        self.seq_len = int(seq_len)
        if not 2 <= self.n_symbols <= MAX_SYMBOLS:
            raise ValueError(f"n_symbols must be between 2 and {MAX_SYMBOLS}")
        if not 0.0 < self.p_follow < 1.0:
            raise ValueError("p_follow must be above 0 and below 1")
        if self.seq_len < 2:
            raise ValueError("seq_len must be >= 2")
        self.feat_dim = 2 * self.n_symbols     # the current symbol, then the previous one
        self.n_output = self.n_symbols         # one logit per symbol
        self._valid = {}        # (n, valid_seed) -> cached fixed held-out trials
        self._reference = {}    # (n, valid_seed) -> the reference predictors' scores on them

    # -- data ---------------------------------------------------------------
    def _sample(self, n, rng):
        """n fresh trials (see successor_generator). rng is the np.random module
        (training) or a RandomState (held-out set)."""
        return successor_generator(n, self.seq_len, self.n_symbols, self.p_follow, rng)

    def _valid_key(self, task_params, train_params):
        return int(train_params.get("valid_n_batch", 384)), int(task_params.get("valid_seed", 1234))

    def _valid_set(self, task_params, train_params):
        key = self._valid_key(task_params, train_params)
        if key not in self._valid:
            self._valid[key] = self._sample(key[0], np.random.RandomState(key[1]))
        return self._valid[key]

    def _make_batch(self, trials, device, dtype):
        """inputs (B, T, 2K), labels and mask (B, T, K). The second group of input
        channels shows the previous symbol for 'pair' and nothing for 'sym'; a code of
        -1 (no previous symbol) matches no channel and leaves the group blank."""
        symbol = trials["symbol"]
        channels = np.arange(self.n_symbols)
        current, following = symbol[:, :-1], symbol[:, 1:]
        previous = np.full_like(current, -1)
        if self.variant == "pair":
            previous[:, 1:] = current[:, :-1]
        shown = np.concatenate([current[..., None] == channels, previous[..., None] == channels], axis=-1)
        inputs = torch.as_tensor(shown, dtype=dtype, device=device)
        labels = torch.as_tensor(following[..., None] == channels, dtype=dtype, device=device)
        return inputs, labels, torch.ones_like(labels)

    # -- reference predictors -------------------------------------------------
    def reference(self, task_params, train_params):
        """The two reference predictors scored on the held-out set:
        {'last follower': {'accuracy': .., 'loss': ..}, 'optimal filter': {...}}.
        The training loop prints them once and draws them on its figure."""
        key = self._valid_key(task_params, train_params)
        if key not in self._reference:
            symbol = self._valid_set(task_params, train_params)["symbol"]
            K, p = self.n_symbols, self.p_follow
            self._reference[key] = {
                "last follower": score(last_follower_probabilities(symbol, K, p), symbol),
                "optimal filter": score(optimal_probabilities(symbol, K, p), symbol),
            }
        return {name: dict(scores) for name, scores in self._reference[key].items()}

    # -- Task hooks -----------------------------------------------------------
    def init_params(self, task_params, train_params, net_params):
        """Set the net's input/output widths (2K -> K) and record the task setup, the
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
        task_params["n_symbols"] = self.n_symbols
        task_params["p_follow"] = self.p_follow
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
        """Fraction of scored steps whose largest logit names the next symbol."""
        scored = mask.amax(dim=-1) > 0
        right = output.argmax(dim=-1) == labels.argmax(dim=-1)
        return float(right[scored].float().mean().item())

    def query_accuracy(self, output, labels, inputs):
        """Accuracy split by what can be known: {'new': .., 'seen': ..}. A step is
        'seen' when its symbol appeared at an earlier step of the trial, so that its
        follower has been shown; it is 'new' otherwise, where the optimal filter is
        right on about 0.4 of the steps at the defaults (0.83 on 'seen' ones). Read
        off the first K input channels; a kind with no step in the batch gives nan."""
        current = inputs[..., :self.n_symbols]
        seen = ((current.cumsum(dim=1) - current) * current).sum(dim=-1) > 0
        right = output.argmax(dim=-1) == labels.argmax(dim=-1)

        def fraction(select):
            return float(right[select].float().mean().item()) if bool(select.any()) else float("nan")

        return {"new": fraction(~seen), "seen": fraction(seen)}


if __name__ == "__main__":
    task = SuccessorTask()
    K, p = task.n_symbols, task.p_follow
    names = "ABCDEFGH"[:K]
    trials = task._sample(3, np.random.RandomState(0))
    print(f"defaults: {K} symbols, p_follow {p}, {task.seq_len} steps")
    print("drawn: '>' the symbol was produced as the follower of the one before, '*' it was drawn from all")
    for i in range(3):
        print(f"  trial {i}   table: " + "  ".join(f"{names[u]}>{names[v]}" for u, v in enumerate(trials["table"][i])))
        print("    symbol  " + "".join(names[s] for s in trials["symbol"][i]))
        print("    drawn   " + "".join(">" if f else "*" for f in trials["followed"][i]))
    pool = task._sample(20000, np.random.RandomState(1))["symbol"]
    for name, probabilities in (("last follower", last_follower_probabilities(pool, K, p)),
                                ("optimal filter", optimal_probabilities(pool, K, p))):
        s = score(probabilities, pool)
        print(f"{name:>15}: accuracy {s['accuracy']:.3f}   cross-entropy {s['loss']:.3f} nats")
    print(f"{'guessing':>15}: accuracy {1 / K:.3f}   cross-entropy {math.log(K):.3f} nats")
