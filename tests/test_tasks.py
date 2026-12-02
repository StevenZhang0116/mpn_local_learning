#!/usr/bin/env python
# coding: utf-8
"""
Tests for the task adapters (scripts/tasks/tasks.py) — the data/metric seam that lets
train_common train either the ring tasks or sequential MNIST.

Checks, for seq-MNIST (both 'row' and 'pixel' modes):
  1. raw idx files load with the right shapes / value ranges (no torchvision).
  2. init_params sets the net's in/out widths correctly.
  3. batches have shape (B, T, feat), one-hot labels + cost mask on the FINAL
     step only, and the valid set is a FIXED slice (identical across calls).
  4. train_batch is deterministic under a fixed np.random seed (so all rules in a
     seed see identical data — the lockstep invariant).
  5. the accuracy metric is argmax-correct (perfect=1, wrong=0).
  6. registry: make_task / acc_label_for map ruleset strings correctly.
And an integration check:
  7. a few real training steps on seq-MNIST reduce the loss for BOTH the RNN and
     the deep MPN, under BPTT and a local rule (pipeline works end to end).
The adding problem and two-hop associative recall get the same kind of checks
(for two-hop: the tables decoded from the inputs reproduce every target, the
held-out set is paired and reproducible, and one real update runs for BPTT and a
local rule on a two-MP-layer net, the RNN and the GRU). The nonlinear-system
tasks (wh_mid / wh_out) are checked against the two recurrences by hand and
against an independent convolution, for causality, for the pairing of the two
variants, and for the linear (FIR) baseline that accuracy() is measured against.
The repeat/alternate tasks (repalt_sym / repalt_trans) are checked for the process
that generates the trials, for the optimal filter (by hand and against the posterior
summed over every state path), for the pairing of the two variants, for the scoring
of every step but the first, and for the reference scores recorded with a run.
The successor tasks (succ_sym / succ_pair) are checked for the process that generates
the trials, for the two reference predictors (by hand, and the optimal filter against
the definition summed over every table), for the pairing of the two variants, for the
split of the accuracy into new and seen symbols, and for the recorded reference scores.
The two-hop, nonlinear-system, repeat/alternate and successor illustration scripts
(scripts/tasks/illustrations) are checked for the examples they draw and for writing
their figures.

Run from this directory (mpn_local_learning/tests):  python test_tasks.py
"""
import itertools
import os
import tempfile

import math

import numpy as np
import torch
import torch.nn.functional as F

import _bootstrap  # puts core/ and scripts/{training,tasks}/ on sys.path
import tasks
import mpn
import rnn
import gru


PASS, FAIL = 0, 0


def check(name, cond, extra=""):
    global PASS, FAIL
    ok = bool(cond)
    PASS += ok
    FAIL += (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('   ' + extra) if extra else ''}")


def _mnist_available(t):
    root = t._root({})
    return os.path.isfile(os.path.join(root, "train-images-idx3-ubyte"))


# ─── 1-6: SeqMNISTTask unit checks ───────────────────────────────────────────
def check_seqmnist_task(mode, T_expected, feat_expected):
    print(f"── SeqMNISTTask(mode='{mode}') ──")
    t = tasks.SeqMNISTTask(mode=mode)
    if not _mnist_available(t):
        print(f"  [SKIP] MNIST idx files not found at {t._root({})}")
        return

    check("seq_len / feat_dim", t.seq_len == T_expected and t.feat_dim == feat_expected,
          f"T={t.seq_len} feat={t.feat_dim}")

    # raw load
    pairs = t._load(t._root({}))
    Xtr, ytr = pairs["train"]
    check("train set shape", Xtr.shape == (60000, 28, 28) and ytr.shape == (60000,),
          f"X={Xtr.shape} y={ytr.shape}")
    check("labels in 0..9", ytr.min() == 0 and ytr.max() == 9)

    # init_params sets net widths
    tp, trp, npar = {"dt": 40}, {"valid_n_batch": 50}, {"n_neurons": [1, 20, 1]}
    tp, trp, npar = t.init_params(tp, trp, npar)
    check("init_params net widths", npar["n_neurons"] == [feat_expected, 20, 10],
          f"n_neurons={npar['n_neurons']}")
    check("init_params clears prefs", npar["prefs"] is None)

    # train batch shape + masking + one-hot
    xb, yb, mb = t.train_batch(tp, trp, 8, "cpu", torch.float32)
    check("train batch shape", tuple(xb.shape) == (8, T_expected, feat_expected)
          and tuple(yb.shape) == (8, T_expected, 10),
          f"x={tuple(xb.shape)} y={tuple(yb.shape)}")
    check("cost mask on final step only",
          float(mb[:, :-1].sum()) == 0.0 and float(mb[:, -1, :].sum()) == 8 * 10)
    check("labels one-hot at final step",
          torch.allclose(yb[:, -1, :].sum(-1), torch.ones(8)) and float(yb[:, :-1].sum()) == 0.0)

    # valid set is a FIXED slice (identical across calls)
    v1 = t.valid_batch(tp, trp, "cpu", torch.float32)
    v2 = t.valid_batch(tp, trp, "cpu", torch.float32)
    check("valid batch fixed / reproducible",
          torch.equal(v1[0], v2[0]) and torch.equal(v1[1], v2[1]),
          f"valid shape {tuple(v1[0].shape)}")

    # train_batch deterministic under a fixed np seed (lockstep invariant)
    np.random.seed(123); a = t.train_batch(tp, trp, 8, "cpu", torch.float32)
    np.random.seed(123); b = t.train_batch(tp, trp, 8, "cpu", torch.float32)
    check("train batch deterministic per np-seed", torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    # accuracy metric: perfect=1, wrong=0
    B = yb.shape[0]
    perfect = yb.clone()
    wrong = torch.zeros_like(yb)
    wrong_idx = (yb[:, -1, :].argmax(-1) + 1) % 10          # shift every label by 1
    wrong[torch.arange(B), -1, wrong_idx] = 1.0             # per-row one-hot
    check("accuracy(perfect)=1", t.accuracy(None, perfect, yb, mb, xb) == 1.0)
    check("accuracy(wrong)=0", t.accuracy(None, wrong, yb, mb, xb) == 0.0)


def test_adding_task():
    print("── AddingProblemTask ──")
    from adding_tasks import AddingProblemTask

    t = AddingProblemTask(seq_len=200, n_marks=2)
    check("seq_len / feat_dim / n_output",
          t.seq_len == 200 and t.feat_dim == 2 and t.n_output == 1)

    # init_params sets 2 -> 1 widths
    tp, trp, npar = {"dt": 40}, {"valid_n_batch": 32}, {"n_neurons": [1, 20, 1]}
    tp, trp, npar = t.init_params(tp, trp, npar)
    check("init_params net widths", npar["n_neurons"] == [2, 20, 1],
          f"n_neurons={npar['n_neurons']}")
    check("init_params clears prefs", npar["prefs"] is None)

    # batch shape + final-step masking; input channel 1 is a 0/1 marker
    xb, yb, mb = t.train_batch(tp, trp, 8, "cpu", torch.float32)
    check("train batch shape", tuple(xb.shape) == (8, 200, 2) and tuple(yb.shape) == (8, 200, 1),
          f"x={tuple(xb.shape)} y={tuple(yb.shape)}")
    check("cost mask on final step only",
          float(mb[:, :-1].sum()) == 0.0 and float(mb[:, -1, 0].sum()) == 8)
    marker = xb[:, :, 1]
    check("marker is 0/1 with exactly n_marks ones per row",
          bool(((marker == 0) | (marker == 1)).all()) and bool((marker.sum(1) == 2).all()))

    # target at the final step equals the sum of the marked values
    val = xb[:, :, 0]
    true_sum = (val * marker).sum(1)
    check("target = sum of marked values",
          torch.allclose(yb[:, -1, 0], true_sum, atol=1e-5))

    # 'segments' placement: for n_marks=2 exactly one mark in each half
    first_half = marker[:, :100].sum(1)
    second_half = marker[:, 100:].sum(1)
    check("segments placement: one mark per half",
          bool((first_half == 1).all()) and bool((second_half == 1).all()))

    # valid set is FIXED / reproducible across calls
    v1 = t.valid_batch(tp, trp, "cpu", torch.float32)
    v2 = t.valid_batch(tp, trp, "cpu", torch.float32)
    check("valid batch fixed / reproducible", torch.equal(v1[0], v2[0]) and torch.equal(v1[1], v2[1]))

    # train_batch deterministic under a fixed np seed (lockstep invariant)
    np.random.seed(7); a = t.train_batch(tp, trp, 8, "cpu", torch.float32)
    np.random.seed(7); b = t.train_batch(tp, trp, 8, "cpu", torch.float32)
    check("train batch deterministic per np-seed", torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    # accuracy: within-tol
    good = yb.clone()                        # exact prediction -> all within tol
    bad = yb.clone(); bad[:, -1, 0] = bad[:, -1, 0] + 10 * t.tol   # far off -> none within tol
    check("accuracy(exact)=1", t.accuracy(None, good, yb, mb, xb) == 1.0)
    check("accuracy(far off)=0", t.accuracy(None, bad, yb, mb, xb) == 0.0)


def _decode_tables(xb, K):
    """Read both tables back from the INPUTS alone: f[b, a] = B symbol paired with
    A_a in the first K steps, g[b, k] = C symbol paired with B_k in the next K."""
    A, Bs, C = xb[..., :K], xb[..., K:2 * K], xb[..., 2 * K:]
    f = torch.einsum('bsa,bsk->bak', A[:, :K], Bs[:, :K]).argmax(-1)
    g = torch.einsum('bsk,bsc->bkc', Bs[:, K:2 * K], C[:, K:2 * K]).argmax(-1)
    return f, g


def test_twohop_task():
    print("── TwoHopRecallTask ──")
    from associative_recall_tasks import TwoHopRecallTask, two_hop_generator

    K, delay = 4, 4
    t = TwoHopRecallTask(n_symbols=K, delay=delay)
    check("seq_len / feat_dim / n_output",
          t.seq_len == 2 * K + delay + 1 and t.feat_dim == 3 * K and t.n_output == K)

    tp, trp, npar = {"dt": 40}, {"valid_n_batch": 64}, {"n_neurons": [1, 20, 1]}
    tp, trp, npar = t.init_params(tp, trp, npar)
    check("init_params net widths", npar["n_neurons"] == [3 * K, 20, K],
          f"n_neurons={npar['n_neurons']}")
    check("init_params clears prefs", npar["prefs"] is None)
    check("task setup recorded in task_params",
          (tp["n_symbols"], tp["delay"], tp["p_two_hop"], tp["seq_len"]) == (K, delay, 0.5, 13))

    np.random.seed(3)
    B = 256
    xb, yb, mb = t.train_batch(tp, trp, B, "cpu", torch.float32)
    T = t.seq_len
    check("train batch shape", tuple(xb.shape) == (B, T, 3 * K) and tuple(yb.shape) == (B, T, K),
          f"x={tuple(xb.shape)} y={tuple(yb.shape)}")
    check("cost mask on final step only (all K outputs)",
          float(mb[:, :-1].sum()) == 0.0 and float(mb[:, -1].sum()) == B * K)
    check("one-hot label on final step only",
          float(yb[:, :-1].sum()) == 0.0 and bool((yb[:, -1].sum(-1) == 1).all()))

    A, Bs, C = xb[..., :K], xb[..., K:2 * K], xb[..., 2 * K:]
    check("steps 0..K-1 show one A with one B",
          bool((A[:, :K].sum(-1) == 1).all()) and bool((Bs[:, :K].sum(-1) == 1).all())
          and float(C[:, :K].sum()) == 0.0)
    check("steps K..2K-1 show one B with one C",
          bool((Bs[:, K:2 * K].sum(-1) == 1).all()) and bool((C[:, K:2 * K].sum(-1) == 1).all())
          and float(A[:, K:2 * K].sum()) == 0.0)
    check("every symbol appears exactly once per table",
          all(bool((part.sum(1) == 1).all())
              for part in (A[:, :K], Bs[:, :K], Bs[:, K:2 * K], C[:, K:2 * K])))
    check("delay steps are blank", float(xb[:, 2 * K:2 * K + delay].sum()) == 0.0)
    check("query step lights exactly one A or B symbol",
          bool((xb[:, -1].sum(-1) == 1).all()) and float(C[:, -1].sum()) == 0.0)

    # the target is the composition of the tables as they appear in the inputs
    f, g = _decode_tables(xb, K)
    rows = torch.arange(B)
    two_hop = A[:, -1].sum(-1) > 0
    a_q, b_q = A[:, -1].argmax(-1), Bs[:, -1].argmax(-1)
    expected = torch.where(two_hop, g[rows, f[rows, a_q]], g[rows, b_q])
    target = yb[:, -1].argmax(-1)
    check("target = g(f(a)) for two-hop, g(b) for one-hop", torch.equal(target, expected))
    frac = float(two_hop.float().mean())
    check("both query kinds drawn at about p_two_hop=0.5", 0.35 < frac < 0.65, f"two-hop fraction {frac:.2f}")
    check("tables are redrawn per trial",
          len({tuple(r.tolist()) for r in f}) > 1 and len({tuple(r.tolist()) for r in g}) > 1)
    check("all K answers occur", len(set(target.tolist())) == K)

    for p, want in ((0.0, False), (1.0, True)):
        xe, _, _ = TwoHopRecallTask(K, delay, p_two_hop=p).train_batch(tp, trp, 32, "cpu", torch.float32)
        check(f"p_two_hop={p:g} gives only {'two' if want else 'one'}-hop queries",
              bool(((xe[:, -1, :K].sum(-1) > 0) == want).all()))

    # the generator's own bookkeeping agrees with what the inputs show
    X, tgt, info = two_hop_generator(32, K, delay, rng=np.random.RandomState(0))
    f_i, g_i = _decode_tables(X, K)
    r = np.arange(32)
    check("generator info matches the inputs",
          np.array_equal(info["f"], f_i.numpy()) and np.array_equal(info["g"], g_i.numpy())
          and np.array_equal(info["b"], info["f"][r, info["a"]])
          and np.array_equal(tgt.numpy(), info["g"][r, info["b"]])
          and np.array_equal(info["two_hop"], (X[:, -1, :K].sum(-1) > 0).numpy()))

    # held-out set: paired, fixed, and independent of the global numpy stream
    state = np.random.get_state()[1].copy()
    xv, yv, mv = t.valid_batch(tp, trp, "cpu", torch.float32)
    check("valid batch does not consume np.random", np.array_equal(state, np.random.get_state()[1]))
    n = xv.shape[0] // 2
    check("valid batch size = valid_n_batch", xv.shape[0] == 64)
    check("paired: both halves share the stored history", torch.equal(xv[:n, :-1], xv[n:, :-1]))
    check("paired: both halves share the answer", torch.equal(yv[:n], yv[n:]))
    check("paired: first half one-hop, second half two-hop",
          bool((xv[:n, -1, K:2 * K].sum(-1) == 1).all()) and bool((xv[n:, -1, :K].sum(-1) == 1).all()))
    f_v, _ = _decode_tables(xv[:n], K)
    check("paired: the one-hop query is f(a) of the two-hop query",
          torch.equal(f_v[torch.arange(n), xv[n:, -1, :K].argmax(-1)], xv[:n, -1, K:2 * K].argmax(-1)))
    v2 = t.valid_batch(tp, trp, "cpu", torch.float32)
    np.random.seed(99)
    v3 = TwoHopRecallTask(K, delay).valid_batch(tp, trp, "cpu", torch.float32)
    check("valid batch fixed across calls and task instances",
          torch.equal(xv, v2[0]) and torch.equal(yv, v2[1])
          and torch.equal(xv, v3[0]) and torch.equal(yv, v3[1]))

    # train_batch deterministic under a fixed np seed (lockstep invariant)
    np.random.seed(7); a = t.train_batch(tp, trp, 8, "cpu", torch.float32)
    np.random.seed(7); b = t.train_batch(tp, trp, 8, "cpu", torch.float32)
    check("train batch deterministic per np-seed", torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    # accuracy: overall and split by query kind
    wrong = torch.roll(yv, shifts=1, dims=-1)          # every prediction off by one class
    check("accuracy(perfect)=1", t.accuracy(None, yv, yv, mv, xv) == 1.0)
    check("accuracy(all wrong)=0", t.accuracy(None, wrong, yv, mv, xv) == 0.0)
    mixed = yv.clone(); mixed[n:] = wrong[n:]         # right on one-hop, wrong on two-hop
    split = t.query_accuracy(mixed, yv, xv)
    check("query_accuracy separates the two kinds", split == {"one_hop": 1.0, "two_hop": 0.0}, str(split))
    check("overall accuracy is their mean on the paired set", t.accuracy(None, mixed, yv, mv, xv) == 0.5)
    only_one = t.query_accuracy(yv[:n], yv[:n], xv[:n])
    check("query_accuracy gives nan for an absent kind",
          only_one["one_hop"] == 1.0 and math.isnan(only_one["two_hop"]))


def _load_illustration(name):
    """Import scripts/tasks/illustrations/<name>.py by path. Returns (module, path)."""
    import importlib.util
    path = _bootstrap.ROOT / "scripts" / "tasks" / "illustrations" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def test_twohop_illustration():
    """scripts/tasks/illustrations/plot_twohop_task.py: the example it draws is one
    stored history asked both ways, and the script writes its figure."""
    module, path = _load_illustration("plot_twohop_task")

    K, delay = 4, 4
    trial = module.example_trial(K, delay, seed=8)
    one, two = trial["one_hop"], trial["two_hop"]
    a, b, c = trial["a"], trial["b"], trial["c"]
    check("illustration: the two trials share every step except the query",
          one.shape == (2 * K + delay + 1, 3 * K) and np.array_equal(one[:-1], two[:-1])
          and not np.array_equal(one[-1], two[-1]))
    check("illustration: the route it draws is the stored one (b = f[a], c = g[b])",
          trial["f"][a] == b and trial["g"][b] == c)
    check("illustration: the queries are B_b (one-hop) and A_a (two-hop)",
          np.flatnonzero(one[-1]).tolist() == [K + b] and np.flatnonzero(two[-1]).tolist() == [a])
    check("illustration: the outlined steps show the two pairs the answer depends on",
          np.flatnonzero(one[trial["step_ab"]]).tolist() == [a, K + b]
          and np.flatnonzero(one[trial["step_bc"]]).tolist() == [K + b, 2 * K + c])
    check("illustration: default output names",
          module.default_output(4, 4).name == "twohop_task.png"
          and module.default_output(8, 15).name == "twohop_task_K8_d15.png"
          and module.default_output(4, 4).parent == path.parent)
    with tempfile.TemporaryDirectory() as directory:
        written = module.main(["--output", os.path.join(directory, "twohop.png")])
        check("illustration: the script writes its figure", os.path.getsize(written) > 10_000)


def test_wh_illustration():
    """scripts/tasks/illustrations/plot_nonlinear_system_task.py: the signals it draws
    are the task's own, for one input shared by both systems, and it writes its figure."""
    module, path = _load_illustration("plot_nonlinear_system_task")
    data = module.example(seed=5, n_pool=64)
    x = data["x"]
    for variant in ("mid", "out"):
        drawn, task = data[variant], data[variant]["task"]
        y, s = task.targets(x[None])
        check(f"illustration wh_{variant}: the target and the fast state are the task's",
              task.variant == variant and np.array_equal(drawn["y"], y[0])
              and np.array_equal(drawn["s"], s[0]))
        rebuilt = (module.slow_filter(drawn["second"][None], task.beta)[0] if variant == "mid"
                   else np.tanh(task.gain * drawn["second"]))
        check(f"illustration wh_{variant}: the signal between the blocks leads to the target",
              np.allclose(rebuilt, drawn["y"], rtol=0, atol=1e-12))
        baseline = task.fir_predict(torch.as_tensor(x[None])).numpy()[0]
        check(f"illustration wh_{variant}: the linear prediction is the task's FIR baseline",
              np.allclose(drawn["fir"], baseline, rtol=0, atol=1e-10))
        low, high = drawn["tanh_range"]
        check(f"illustration wh_{variant}: a linear filter explains most of the target",
              0.8 < drawn["r2"] < 0.97 and low < 0 < high, f"R^2 {drawn['r2']:.3f}")
    check("illustration wh: both systems get the same input and share the fast memory",
          np.array_equal(data["mid"]["s"], data["out"]["s"]))
    check("illustration wh: the tanh is driven further into saturation in wh_mid",
          np.ptp(data["mid"]["tanh_range"]) > 1.5 * np.ptp(data["out"]["tanh_range"]))
    other = module.example("b95_g2p5_T32", n_pool=16)
    check("illustration wh: --params builds both tasks from the task-name fragments",
          all((other[v]["task"].beta, other[v]["task"].gain, other[v]["task"].seq_len)
              == (0.95, 2.5, 32) for v in ("mid", "out")) and other["x"].shape == (32,))
    check("illustration wh: default output names",
          module.default_output().name == "nonlinear_system_task.png"
          and module.default_output("b95_g2p5").name == "nonlinear_system_task_b95_g2p5.png"
          and module.default_output().parent == path.parent)
    with tempfile.TemporaryDirectory() as directory:
        written = module.main(["--output", os.path.join(directory, "wh.png")])
        check("illustration wh: the script writes its figure", os.path.getsize(written) > 10_000)


def test_wh_task():
    print("── NonlinearSystemTask (wh_mid / wh_out) ──")
    from nonlinear_system_tasks import NonlinearSystemTask, wh_system, lagged_inputs, fir_predict

    # The two recurrences by hand on two steps (alpha = beta = 0.5, gain = 1): the
    # same two inputs in either order. 'out' is linear up to the final tanh, so the
    # order does not matter; 'mid' saturates before it accumulates, so it does.
    x2 = np.array([[2.0, 0.0], [0.0, 2.0]])
    y_mid, s2 = wh_system(x2, "mid", 0.5, 0.5, 1.0)
    y_out, _ = wh_system(x2, "out", 0.5, 0.5, 1.0)
    check("fast state by hand", np.allclose(s2, [[1.0, 0.5], [0.0, 1.0]], atol=1e-12))
    check("wh_out: the last target is tanh(0.5) for both input orders",
          np.allclose(y_out[:, 1], math.tanh(0.5), atol=1e-12), f"{y_out[:, 1]}")
    by_hand = [0.25 * math.tanh(1.0) + 0.5 * math.tanh(0.5), 0.5 * math.tanh(1.0)]
    check("wh_mid: the last targets are 0.4215 and 0.3808",
          np.allclose(y_mid[:, 1], by_hand, atol=1e-12)
          and np.allclose(y_mid[:, 1], [0.4215, 0.3808], atol=5e-5), f"{y_mid[:, 1]}")

    # Independent implementation: each memory is a convolution with its impulse
    # response, (1 - p) * p^n.
    rng = np.random.RandomState(0)
    alpha, beta, gain, T = 0.6, 0.9, 1.5, 40
    x = rng.standard_normal((6, T))
    n = np.arange(T)
    h_fast, h_slow = (1 - alpha) * alpha ** n, (1 - beta) * beta ** n

    def conv(h, v):
        return np.stack([np.convolve(row, h)[:T] for row in v])

    y_mid, s = wh_system(x, "mid", alpha, beta, gain)
    y_out, s_out = wh_system(x, "out", alpha, beta, gain)
    check("fast state = input convolved with the fast impulse response",
          np.allclose(s, conv(h_fast, x), atol=1e-12) and np.array_equal(s, s_out))
    check("wh_mid = slow filter of tanh(gain * fast state)",
          np.allclose(y_mid, conv(h_slow, np.tanh(gain * s)), atol=1e-12))
    check("wh_out = tanh(gain * slow filter of the fast state)",
          np.allclose(np.arctanh(y_out) / gain, conv(h_slow, s), atol=1e-10))
    small_mid, _ = wh_system(x, "mid", alpha, beta, 1e-3)
    small_out, _ = wh_system(x, "out", alpha, beta, 1e-3)
    linear_gap = float(np.abs(small_mid - small_out).max() / np.abs(small_out).max())
    default_gap = float(np.abs(wh_system(x, "mid")[0] - wh_system(x, "out")[0]).max())
    check("the variants coincide in the linear limit and differ at the default gain",
          linear_gap < 1e-5 and default_gap > 0.1,
          f"relative gap {linear_gap:.1e} at gain 1e-3, absolute gap {default_gap:.2f} at gain 6")

    # Causality: a change at step k leaves every earlier target alone.
    k = 17
    x_late = x.copy()
    x_late[:, k:] += 1.0
    for variant in ("mid", "out"):
        y0, _ = wh_system(x, variant)
        y1, _ = wh_system(x_late, variant)
        check(f"wh_{variant}: targets before a change are untouched, the one at it moves",
              np.array_equal(y0[:, :k], y1[:, :k]) and bool(np.all(y0[:, k] != y1[:, k])))

    # Task hooks: widths, recorded setup, batch layout.
    mid, out = NonlinearSystemTask("mid"), NonlinearSystemTask("out")
    check("defaults", (mid.alpha, mid.beta, mid.gain, mid.seq_len, mid.fir_order)
          == (0.6, 0.9, 6.0, 64, 64) and mid.feat_dim == 1 and mid.n_output == 1)
    tp, trp, npar = mid.init_params({"dt": 40}, {"valid_n_batch": 96}, {"n_neurons": [5, 20, 7]})
    tp_out, _, _ = out.init_params({"dt": 40}, {"valid_n_batch": 96}, {"n_neurons": [5, 20, 7]})
    check("init_params net widths", npar["n_neurons"] == [1, 20, 1] and npar["prefs"] is None,
          f"n_neurons={npar['n_neurons']}")
    check("init_params records the system",
          (tp["variant"], tp["alpha"], tp["beta"], tp["gain"], tp["seq_len"], tp["valid_seed"],
           tp["fir_order"], tp["fir_n"], tp["fir_seed"]) == ("mid", 0.6, 0.9, 6.0, 64, 1234, 64, 512, 4321)
          and tp_out["variant"] == "out")

    np.random.seed(3); xb, yb, mb = mid.train_batch(tp, trp, 8, "cpu", torch.float32)
    np.random.seed(3); xo, yo, _ = out.train_batch(tp_out, trp, 8, "cpu", torch.float32)
    np.random.seed(3); xr, yr, _ = mid.train_batch(tp, trp, 8, "cpu", torch.float32)
    check("train batch shape", tuple(xb.shape) == tuple(yb.shape) == tuple(mb.shape) == (8, 64, 1),
          f"x={tuple(xb.shape)} y={tuple(yb.shape)} mask={tuple(mb.shape)}")
    check("every step is scored", bool((mb == 1).all()))
    check("targets match the recurrence on the batch inputs",
          np.allclose(yb[..., 0].numpy(), wh_system(xb[..., 0].numpy(), "mid")[0], atol=1e-5))
    check("train batch deterministic per np-seed", torch.equal(xb, xr) and torch.equal(yb, yr))
    check("same seed: the two variants see the same inputs and different targets",
          torch.equal(xb, xo) and not torch.allclose(yb, yo, atol=1e-2))

    # Held-out set: fixed, independent of the training RNG, shared by the variants.
    v1 = mid.valid_batch(tp, trp, "cpu", torch.float32)
    np.random.seed(11); np.random.standard_normal(5)
    v2 = NonlinearSystemTask("mid").valid_batch(tp, trp, "cpu", torch.float32)
    vo = out.valid_batch(tp_out, trp, "cpu", torch.float32)
    check("valid batch has valid_n_batch trials", tuple(v1[0].shape) == (96, 64, 1))
    check("valid batch fixed / reproducible", torch.equal(v1[0], v2[0]) and torch.equal(v1[1], v2[1]))
    check("valid batch: same waveforms for both variants", torch.equal(v1[0], vo[0])
          and not torch.allclose(v1[1], vo[1], atol=1e-2))
    other = mid.valid_batch({**tp, "valid_seed": 99}, trp, "cpu", torch.float32)
    check("valid_seed selects the held-out set", not torch.equal(v1[0], other[0]))

    # Linear baseline: reproducible, fitted on its own data, and the zero of accuracy().
    w, c = mid.fir_coefficients()
    w2, c2 = NonlinearSystemTask("mid").fir_coefficients()
    check("FIR fit reproducible", np.array_equal(w, w2) and c == c2 and w.shape == (64,))
    check("lagged inputs hold x_{t-k}, zero before the trial",
          np.array_equal(lagged_inputs(x2, 2), [[[2, 0], [0, 2]], [[0, 0], [2, 0]]]))
    xv = v1[0][..., 0].numpy().astype(np.float64)
    check("torch and numpy FIR predictions agree",
          np.allclose(mid.fir_predict(v1[0].double())[..., 0].numpy(), fir_predict(xv, w, c), atol=1e-10)
          and tuple(mid.fir_predict(v1[0]).shape) == (96, 64, 1)
          and tuple(mid.fir_predict(v1[0][..., 0]).shape) == (96, 64))
    for task, params, v in ((mid, tp, v1), (out, tp_out, vo)):
        mse = float(((task.fir_predict(v[0].double()) - v[1].double()) ** 2).mean())
        r2 = 1.0 - params["fir_valid_mse"] / float(v[1].double().var(unbiased=False))
        check(f"wh_{task.variant}: recorded fir_valid_mse is the FIR error on the held-out set",
              abs(params["fir_valid_mse"] - mse) < 1e-6 * mse, f"{params['fir_valid_mse']:.4e} vs {mse:.4e}")
        check(f"wh_{task.variant}: the linear filter explains about 90 % of the variance",
              0.85 < r2 < 0.95, f"R^2 = {r2:.3f}")
        x_in, y_true, m = v
        check(f"wh_{task.variant}: accuracy(exact) = 1, accuracy(FIR prediction) = 0, accuracy(zero) < 0",
              task.accuracy(None, y_true.clone(), y_true, m, x_in) == 1.0
              and abs(task.accuracy(None, task.fir_predict(x_in), y_true, m, x_in)) < 1e-6
              and task.accuracy(None, torch.zeros_like(y_true), y_true, m, x_in) < -1.0)
    short = NonlinearSystemTask("mid", seq_len=16)
    check("FIR order is capped at the sequence length",
          short.fir_order == 16 and short.fir_coefficients()[0].shape == (16,))


def _log_odds_by_enumeration(transition, p_repeat, hazard):
    """Log-odds of the 'repeat' state (index 0) at every step of ONE trial, given the
    transitions so far, straight from the definition: the probability of every state
    path, summed by the path's last state. 0 at step 0."""
    out = np.zeros(len(transition))
    for t in range(1, len(transition)):
        mass = [0.0, 0.0]
        for path in itertools.product((0, 1), repeat=t + 1):
            prob = 0.5
            for k in range(1, t + 1):
                prob *= hazard if path[k] != path[k - 1] else 1.0 - hazard
                p_same = p_repeat if path[k] == 0 else 1.0 - p_repeat
                prob *= p_same if transition[k] == 0 else 1.0 - p_same
            mass[path[t]] += prob
        out[t] = math.log(mass[0] / mass[1])
    return out


def test_repalt_task():
    print("── RepeatAlternateTask (repalt_sym / repalt_trans) ──")
    from repeat_alternate_tasks import (RepeatAlternateTask, repeat_alternate_generator,
                                        latest_transition_log_odds, optimal_log_odds, score,
                                        REPEAT, ALTERNATE)

    # The generator: the three arrays agree with each other and follow the stated process.
    drawn = repeat_alternate_generator(4000, 64, 0.75, 0.025, rng=np.random.RandomState(0))
    state, symbol, transition = drawn["state"], drawn["symbol"], drawn["transition"]
    check("generator: shapes and values",
          state.shape == symbol.shape == transition.shape == (4000, 64)
          and set(np.unique(state)) == {0, 1} and set(np.unique(symbol)) == {0, 1}
          and set(np.unique(transition)) == {-1, 0, 1} and (REPEAT, ALTERNATE) == (0, 1))
    check("transition = whether the symbol differs from the one before; none at step 0",
          np.array_equal(transition[:, 1:], (symbol[:, 1:] != symbol[:, :-1]).astype(np.int64))
          and bool((transition[:, 0] == -1).all()))
    repeats, in_repeat = transition[:, 1:] == REPEAT, state[:, 1:] == REPEAT
    rates = (float(repeats[in_repeat].mean()), float(repeats[~in_repeat].mean()))
    check("a symbol repeats with probability 0.75 in 'repeat' and 0.25 in 'alternate'",
          abs(rates[0] - 0.75) < 0.01 and abs(rates[1] - 0.25) < 0.01,
          f"{rates[0]:.3f} / {rates[1]:.3f}")
    switch = float((state[:, 1:] != state[:, :-1]).mean())
    check("the state switches with probability 0.025 per step", abs(switch - 0.025) < 0.003,
          f"{switch:.4f}")
    check("the first state and the first symbol are each 50/50",
          abs(state[:, 0].mean() - 0.5) < 0.03 and abs(symbol[:, 0].mean() - 0.5) < 0.03)
    still = repeat_alternate_generator(50, 64, 0.75, 0.0, rng=np.random.RandomState(1))["state"]
    check("hazard 0 never switches", bool((still == still[:, :1]).all()))

    # The optimal filter. By hand: p_repeat 0.75 makes one transition worth a factor 3,
    # and with hazard 0.25 the probabilities of 'repeat' go 3/4, 5/6, 2/5.
    by_hand = optimal_log_odds(np.array([[-1, REPEAT, REPEAT, ALTERNATE]]), 0.75, 0.25)[0]
    check("optimal filter by hand: log-odds 0, ln 3, ln 5, ln(2/3)",
          np.allclose(by_hand, [0.0, math.log(3), math.log(5), math.log(2 / 3)], atol=1e-12),
          f"{by_hand}")
    short = repeat_alternate_generator(6, 7, 0.7, 0.2, rng=np.random.RandomState(2))["transition"]
    enumerated = np.stack([_log_odds_by_enumeration(row, 0.7, 0.2) for row in short])
    check("optimal filter = the posterior summed over every state path",
          np.allclose(optimal_log_odds(short, 0.7, 0.2), enumerated, atol=1e-10))
    counts = np.cumsum((transition == REPEAT).astype(float) - (transition == ALTERNATE), axis=1)
    check("hazard 0: the filter counts repeats minus alternations",
          np.allclose(optimal_log_odds(transition[:20], 0.75, 0.0), math.log(3) * counts[:20],
                      atol=1e-9))
    latest = latest_transition_log_odds(transition, 0.75)
    check("latest-transition predictor: +ln 3 after a repeat, -ln 3 after an alternation, 0 at step 0",
          np.allclose(latest[:, 1:], np.where(transition[:, 1:] == REPEAT, 1.0, -1.0) * math.log(3))
          and not latest[:, 0].any())
    s_latest = score(latest, state)
    s_optimal = score(optimal_log_odds(transition, 0.75, 0.025), state)
    coin = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    check("latest transition scores accuracy 0.75 and the cross-entropy of a 0.75 coin",
          abs(s_latest["accuracy"] - 0.75) < 0.01 and abs(s_latest["loss"] - coin) < 0.01,
          f"{s_latest['accuracy']:.3f}, {s_latest['loss']:.3f} nats")
    check("optimal filter scores about 0.88 and 0.30 nats at the defaults",
          0.86 < s_optimal["accuracy"] < 0.90 and 0.27 < s_optimal["loss"] < 0.32,
          f"{s_optimal['accuracy']:.3f}, {s_optimal['loss']:.3f} nats")
    wrong_p = score(optimal_log_odds(transition, 0.9, 0.025), state)["loss"]
    wrong_h = score(optimal_log_odds(transition, 0.75, 0.2), state)["loss"]
    check("a filter with the wrong p_repeat or the wrong hazard scores a higher cross-entropy",
          s_optimal["loss"] < min(wrong_p, wrong_h),
          f"{s_optimal['loss']:.4f} < {wrong_p:.4f}, {wrong_h:.4f}")
    tiny = score(np.array([[9.0, 2.0, -2.0, 0.0]]), np.array([[ALTERNATE, REPEAT, REPEAT, REPEAT]]))
    by_hand = (math.log1p(math.exp(-2)) + math.log1p(math.exp(2)) + math.log(2)) / 3
    check("score: step 0 is not scored, and a zero log-odds counts as half right",
          abs(tiny["accuracy"] - 0.5) < 1e-12 and abs(tiny["loss"] - by_hand) < 1e-12)

    # Task hooks: widths, recorded setup, batch layout, the pairing of the variants.
    sym, trans = RepeatAlternateTask("sym"), RepeatAlternateTask("trans")
    check("defaults", (sym.p_repeat, sym.hazard, sym.seq_len, sym.feat_dim, sym.n_output)
          == (0.75, 0.025, 64, 2, 2))
    tp, trp, npar = sym.init_params({"dt": 40}, {"valid_n_batch": 96}, {"n_neurons": [5, 20, 7]})
    tp_t, _, _ = trans.init_params({"dt": 40}, {"valid_n_batch": 96}, {"n_neurons": [5, 20, 7]})
    check("init_params net widths", npar["n_neurons"] == [2, 20, 2] and npar["prefs"] is None,
          f"n_neurons={npar['n_neurons']}")
    check("init_params records the task",
          (tp["variant"], tp["p_repeat"], tp["hazard"], tp["seq_len"], tp["valid_seed"])
          == ("sym", 0.75, 0.025, 64, 1234) and tp_t["variant"] == "trans")

    np.random.seed(3); xs, ys, ms = sym.train_batch(tp, trp, 8, "cpu", torch.float32)
    np.random.seed(3); xt, yt, mt = trans.train_batch(tp_t, trp, 8, "cpu", torch.float32)
    np.random.seed(3); xr, yr, _ = sym.train_batch(tp, trp, 8, "cpu", torch.float32)
    check("train batch shape", tuple(xs.shape) == tuple(ys.shape) == tuple(ms.shape) == (8, 64, 2),
          f"x={tuple(xs.shape)} y={tuple(ys.shape)} mask={tuple(ms.shape)}")
    check("every step but the first is scored (both outputs)",
          float(ms[:, 0].sum()) == 0.0 and bool((ms[:, 1:] == 1).all()))
    check("the target is one-hot at every step", bool((ys.sum(-1) == 1).all()))
    check("repalt_sym shows one symbol per step", bool((xs.sum(-1) == 1).all()))
    check("train batch deterministic per np-seed", torch.equal(xs, xr) and torch.equal(ys, yr))
    differs = (xs[:, 1:].argmax(-1) != xs[:, :-1].argmax(-1)).long()
    check("same seed: repalt_trans codes whether each symbol of repalt_sym differs from the one before",
          torch.equal(xt[:, 1:].argmax(-1), differs) and bool((xt[:, 1:].sum(-1) == 1).all()))
    check("repalt_trans: the first step is blank", float(xt[:, 0].sum()) == 0.0)
    check("same seed: the two variants share targets and mask",
          torch.equal(ys, yt) and torch.equal(ms, mt))
    two = RepeatAlternateTask("trans", seq_len=2).train_batch(tp_t, trp, 5, "cpu", torch.float32)
    check("the shortest trial (2 steps) has one scored step",
          tuple(two[0].shape) == (5, 2, 2) and float(two[2].sum()) == 5 * 2)

    # Held-out set: fixed, independent of the training RNG, shared by the variants.
    before = np.random.get_state()[1].copy()
    v = sym.valid_batch(tp, trp, "cpu", torch.float32)
    check("valid batch does not consume np.random", np.array_equal(before, np.random.get_state()[1]))
    np.random.seed(11)
    v2 = RepeatAlternateTask("sym").valid_batch(tp, trp, "cpu", torch.float32)
    vt = trans.valid_batch(tp_t, trp, "cpu", torch.float32)
    check("valid batch has valid_n_batch trials", tuple(v[0].shape) == (96, 64, 2))
    check("valid batch fixed across calls and task instances",
          torch.equal(v[0], v2[0]) and torch.equal(v[1], v2[1]))
    check("valid batch: the same trials for both variants",
          torch.equal(v[1], vt[1]) and torch.equal(v[2], vt[2])
          and torch.equal(vt[0][:, 1:].argmax(-1),
                          (v[0][:, 1:].argmax(-1) != v[0][:, :-1].argmax(-1)).long()))
    other = sym.valid_batch({**tp, "valid_seed": 99}, trp, "cpu", torch.float32)
    check("valid_seed selects the held-out set", not torch.equal(v[0], other[0]))

    # The recorded reference scores are what the task's own loss and accuracy give the
    # two predictors, with the transitions read off the INPUTS of the held-out batch.
    x_v, y_v, m_v = (part.double() for part in vt)
    seen = torch.where(x_v.sum(-1) > 0, x_v.argmax(-1), torch.full(x_v.shape[:2], -1)).numpy()
    for name, log_odds in (("latest transition", latest_transition_log_odds(seen, 0.75)),
                           ("optimal filter", optimal_log_odds(seen, 0.75, 0.025))):
        logits = torch.stack([torch.as_tensor(log_odds), torch.zeros(seen.shape, dtype=torch.float64)],
                             dim=-1)
        loss = float(mpn.masked_cross_entropy_loss_and_grad(logits, y_v, m_v)[0])
        accuracy = trans.accuracy(None, logits, y_v, m_v, x_v)
        recorded = tp["reference"][name]
        check(f"recorded reference '{name}' = the task's loss and accuracy for that predictor",
              abs(recorded["loss"] - loss) < 1e-9 and abs(recorded["accuracy"] - accuracy) < 1e-6,
              f"accuracy {recorded['accuracy']:.4f}, loss {recorded['loss']:.4f} nats")
    check("both variants record the same reference scores, optimal filter ahead",
          tp_t["reference"] == tp["reference"] == sym.reference(tp, trp)
          and list(tp["reference"]) == ["latest transition", "optimal filter"]
          and tp["reference"]["optimal filter"]["loss"] < tp["reference"]["latest transition"]["loss"])

    # accuracy: the fraction of scored steps
    wrong = torch.roll(v[1], shifts=1, dims=-1)          # the other state at every step
    check("accuracy(perfect) = 1, accuracy(all wrong) = 0",
          sym.accuracy(None, v[1], v[1], v[2], v[0]) == 1.0
          and sym.accuracy(None, wrong, v[1], v[2], v[0]) == 0.0)
    first_wrong = v[1].clone(); first_wrong[:, 0] = wrong[:, 0]
    check("accuracy ignores the unscored first step",
          sym.accuracy(None, first_wrong, v[1], v[2], v[0]) == 1.0)
    half = v[1].clone(); half[:48] = wrong[:48]
    check("accuracy is the fraction of scored steps",
          abs(sym.accuracy(None, half, v[1], v[2], v[0]) - 0.5) < 1e-6)


def test_repalt_illustration():
    """scripts/tasks/illustrations/plot_repeat_alternate_task.py: the trial it draws is
    the task's own, shown as both tasks code it, and the script writes its figure."""
    from repeat_alternate_tasks import optimal_log_odds, latest_transition_log_odds
    module, path = _load_illustration("plot_repeat_alternate_task")
    data = module.example(seed=0, n_pool=400)
    sym, trans = data["tasks"]["sym"], data["tasks"]["trans"]
    trial = sym._sample(1, np.random.RandomState(0))
    check("illustration repalt: the trial is the task's own",
          (sym.variant, trans.variant) == ("sym", "trans")
          and all(np.array_equal(data[key], trial[key][0]) for key in ("state", "symbol", "transition")))
    for variant, task in data["tasks"].items():
        inputs, labels, mask = task._make_batch(trial, "cpu", torch.float64)
        check(f"illustration repalt_{variant}: the drawn input, target and scored steps are the task's",
              np.array_equal(data["inputs"][variant], inputs[0].numpy())
              and np.array_equal(data["target"], labels[0].numpy())
              and np.array_equal(data["scored"], mask[0, :, 0].numpy() > 0))
    check("illustration repalt: the state changes in the example, and step 0 is not scored",
          len(module.state_runs(data["state"])) >= 2 and not data["scored"][0] and data["scored"][1:].all())
    for key, log_odds in (("p_optimal", optimal_log_odds(trial["transition"], 0.75, 0.025)),
                          ("p_latest", latest_transition_log_odds(trial["transition"], 0.75))):
        check(f"illustration repalt: {key} is the task's reference predictor",
              np.allclose(data[key], 1.0 / (1.0 + np.exp(-log_odds[0])), rtol=0, atol=1e-12))
    check("illustration repalt: the optimal filter beats the latest transition on the pool",
          data["pool"]["optimal filter"]["loss"] < data["pool"]["latest transition"]["loss"]
          and data["pool"]["optimal filter"]["accuracy"] > data["pool"]["latest transition"]["accuracy"])
    runs = module.state_runs(np.array([0, 0, 1, 1, 1, 0]))
    check("illustration repalt: state_runs lists every run of one state", runs == [(0, 1, 0), (2, 4, 1), (5, 5, 0)])
    other = module.example("p65_h1_T32", n_pool=16)
    check("illustration repalt: --params builds both tasks from the task-name fragments",
          all((other["tasks"][v].p_repeat, other["tasks"][v].hazard, other["tasks"][v].seq_len)
              == (0.65, 0.01, 32) for v in ("sym", "trans")) and other["state"].shape == (32,))
    check("illustration repalt: default output names",
          module.default_output().name == "repeat_alternate_task.png"
          and module.default_output("p65_h1").name == "repeat_alternate_task_p65_h1.png"
          and module.default_output().parent == path.parent)
    with tempfile.TemporaryDirectory() as directory:
        written = module.main(["--output", os.path.join(directory, "repalt.png")])
        check("illustration repalt: the script writes its figure", os.path.getsize(written) > 10_000)


def _next_symbol_by_enumeration(symbol, n_symbols, p_follow):
    """The probability of each next symbol at every step of ONE trial, straight from the
    definition: the probability of the symbols so far followed by that symbol, over the
    probability of the symbols so far, each summed over every table. (T, K)."""
    K = int(n_symbols)
    free = (1.0 - p_follow) / K
    tables = list(itertools.permutations(range(K)))

    def probability(sequence):
        total = 0.0
        for table in tables:
            prob = 1.0 / K                                   # the first symbol
            for before, after in zip(sequence[:-1], sequence[1:]):
                prob *= free + (p_follow if table[before] == after else 0.0)
            total += prob / len(tables)
        return total

    out = np.zeros((len(symbol) - 1, K))
    for t in range(len(symbol) - 1):
        so_far = [int(s) for s in symbol[:t + 1]]
        for v in range(K):
            out[t, v] = probability(so_far + [v]) / probability(so_far)
    return out


def test_succ_task():
    print("── SuccessorTask (succ_sym / succ_pair) ──")
    from successor_tasks import (SuccessorTask, successor_generator, seen_before,
                                 last_follower_probabilities, optimal_probabilities, score,
                                 MAX_SYMBOLS)

    # The generator: the three arrays agree with each other and follow the stated process.
    drawn = successor_generator(20000, 32, 4, 0.8, rng=np.random.RandomState(0))
    table, symbol, followed = drawn["table"], drawn["symbol"], drawn["followed"]
    check("generator: shapes and values",
          table.shape == (20000, 4) and symbol.shape == followed.shape == (20000, 33)
          and set(np.unique(symbol)) == {0, 1, 2, 3} and followed.dtype == bool)
    check("every table is a permutation of the symbols, and all 24 of them are drawn",
          bool((np.sort(table, axis=1) == np.arange(4)).all())
          and len({tuple(row) for row in table}) == 24)
    own = float((table == np.arange(4)).mean())
    check("a symbol is its own follower in 1/4 of the tables", abs(own - 0.25) < 0.01, f"{own:.3f}")
    follower = np.take_along_axis(table, symbol[:, :-1], axis=1)      # of the symbol shown at each step
    check("a symbol marked 'followed' is the follower of the one before; the first never is",
          bool((symbol[:, 1:] == follower)[followed[:, 1:]].all()) and not followed[:, 0].any())
    rate = float(followed[:, 1:].mean())
    check("the follower is produced with probability 0.8", abs(rate - 0.8) < 0.005, f"{rate:.4f}")
    free = np.bincount(symbol[:, 1:][~followed[:, 1:]], minlength=4)
    first = np.bincount(symbol[:, 0], minlength=4)
    check("the other draws, and the first symbol, are uniform over the 4 symbols",
          np.abs(free / free.sum() - 0.25).max() < 0.01 and np.abs(first / 20000 - 0.25).max() < 0.015,
          f"{np.round(free / free.sum(), 3)} / {np.round(first / 20000, 3)}")
    hit = float((symbol[:, 1:] == follower).mean())
    check("the next symbol is the follower on 0.8 + 0.2/4 = 0.85 of the steps",
          abs(hit - 0.85) < 0.005, f"{hit:.4f}")
    pairs = np.zeros((4, 4))
    np.add.at(pairs, (symbol[:, :-1], symbol[:, 1:]), 1)
    pairs /= pairs.sum(axis=1, keepdims=True)
    check("over trials every symbol is followed by each of the 4 equally often (nothing to learn across trials)",
          np.abs(pairs - 0.25).max() < 0.02, f"largest deviation {np.abs(pairs - 0.25).max():.4f}")
    check("seen_before by hand: True from a symbol's second appearance on",
          seen_before(np.array([[0, 1, 0, 2, 1, 3]]), 4).tolist() == [[False, False, True, False, True]])

    # The last follower, by hand: 4 symbols and p_follow 0.8 put 0.8 * 0.85 + 0.05 = 0.73
    # on the remembered follower and 0.09 on each of the others.
    by_hand = last_follower_probabilities(np.array([[0, 1, 0, 2, 0, 1, 3]]), 4, 0.8)[0]
    expected = np.full((6, 4), 0.25)                          # steps 0, 1, 3: a first appearance
    expected[[2, 4, 5]] = 0.09
    expected[2, 1] = expected[4, 2] = expected[5, 0] = 0.73   # 0 then 1; 0 then 2 (the later one); 1 then 0
    check("last follower by hand: a guess at a first appearance, then 0.73 on what followed the symbol last time",
          np.allclose(by_hand, expected, atol=1e-12), f"{np.round(by_hand, 3).tolist()}")

    # The optimal filter, by hand: 3 symbols and p_follow 0.7 weigh a table by 0.8 if it
    # has the pair just seen and by 0.1 if not. After "0 then 1" the six tables weigh
    # 0.8 (two of them) and 0.1 (four), so the follower of 1 is 0 or 2 with probability
    # 0.45 each and 1 itself with 0.1. After "1 then 2" the follower of 2 is 0 with
    # probability 65/83 and 1 or 2 with 9/83 each.
    by_hand = optimal_probabilities(np.array([[0, 1, 2, 0]]), 3, 0.7)[0]
    expected = [[1 / 3, 1 / 3, 1 / 3], [0.415, 0.17, 0.415],
                [0.1 + 0.7 * 65 / 83, 0.1 + 0.7 * 9 / 83, 0.1 + 0.7 * 9 / 83]]
    check("optimal filter by hand: a follower another symbol has taken is less likely",
          np.allclose(by_hand, expected, atol=1e-12), f"{np.round(by_hand, 4).tolist()}")
    short = successor_generator(6, 7, 4, 0.7, rng=np.random.RandomState(2))["symbol"]
    enumerated = np.stack([_next_symbol_by_enumeration(row, 4, 0.7) for row in short])
    check("optimal filter = the definition, summed over every table",
          np.allclose(optimal_probabilities(short, 4, 0.7), enumerated, atol=1e-10))
    many = successor_generator(60, 4, MAX_SYMBOLS, 0.8, rng=np.random.RandomState(4))["symbol"]
    check(f"optimal filter with {MAX_SYMBOLS} symbols: 60 trials at once (two chunks) = 20 at a time",
          np.allclose(optimal_probabilities(many, MAX_SYMBOLS, 0.8),
                      np.concatenate([optimal_probabilities(many[i:i + 20], MAX_SYMBOLS, 0.8)
                                      for i in range(0, 60, 20)]), atol=1e-12))
    p_last, p_optimal = last_follower_probabilities(symbol, 4, 0.8), optimal_probabilities(symbol, 4, 0.8)
    check("both predictors give probabilities that sum to 1 at every step",
          np.allclose(p_last.sum(-1), 1.0, atol=1e-12) and np.allclose(p_optimal.sum(-1), 1.0, atol=1e-12))
    s_last, s_optimal = score(p_last, symbol), score(p_optimal, symbol)
    check("last follower scores about 0.69 and 0.91 nats at the defaults",
          0.675 < s_last["accuracy"] < 0.705 and 0.89 < s_last["loss"] < 0.925,
          f"{s_last['accuracy']:.3f}, {s_last['loss']:.3f} nats")
    check("optimal filter scores about 0.78 and 0.69 nats at the defaults",
          0.77 < s_optimal["accuracy"] < 0.795 and 0.67 < s_optimal["loss"] < 0.70,
          f"{s_optimal['accuracy']:.3f}, {s_optimal['loss']:.3f} nats")
    known = -(0.85 * math.log(0.85) + 0.15 * math.log(0.05))      # the table known from the start
    check("the optimal filter lies between guessing (ln 4) and the table known from the start (0.59 nats)",
          known < s_optimal["loss"] < s_last["loss"] < math.log(4) and abs(known - 0.5875) < 1e-3)
    wrong = [score(optimal_probabilities(symbol, 4, p), symbol)["loss"] for p in (0.6, 0.95)]
    check("a filter with the wrong p_follow scores a higher cross-entropy",
          s_optimal["loss"] < min(wrong), f"{s_optimal['loss']:.4f} < {wrong[0]:.4f}, {wrong[1]:.4f}")
    tiny = score(np.array([[[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [1 / 3, 1 / 3, 1 / 3], [0.6, 0.3, 0.1]]]),
                 np.array([[2, 0, 1, 2, 1]]))
    by_hand = -(math.log(0.5) + math.log(0.4) + math.log(1 / 3) + math.log(0.3)) / 4
    check("score: a step counts as one part in as many symbols as share the largest probability",
          abs(tiny["accuracy"] - (1 + 1 / 2 + 1 / 3 + 0) / 4) < 1e-12 and abs(tiny["loss"] - by_hand) < 1e-12)

    # Task hooks: widths, recorded setup, batch layout, the pairing of the variants.
    sym, pair = SuccessorTask("sym"), SuccessorTask("pair")
    check("defaults", (sym.n_symbols, sym.p_follow, sym.seq_len, sym.feat_dim, sym.n_output)
          == (4, 0.8, 32, 8, 4))
    tp, trp, npar = sym.init_params({"dt": 40}, {"valid_n_batch": 96}, {"n_neurons": [5, 20, 7]})
    tp_p, _, npar_p = pair.init_params({"dt": 40}, {"valid_n_batch": 96}, {"n_neurons": [5, 20, 7]})
    check("init_params net widths, the same for both variants",
          npar["n_neurons"] == npar_p["n_neurons"] == [8, 20, 4] and npar["prefs"] is None,
          f"n_neurons={npar['n_neurons']}")
    check("init_params records the task",
          (tp["variant"], tp["n_symbols"], tp["p_follow"], tp["seq_len"], tp["valid_seed"])
          == ("sym", 4, 0.8, 32, 1234) and tp_p["variant"] == "pair")
    for label, kwargs in (("an unknown variant", {"variant": "trans"}), ("1 symbol", {"n_symbols": 1}),
                          (f"{MAX_SYMBOLS + 1} symbols", {"n_symbols": MAX_SYMBOLS + 1}),
                          ("p_follow 0", {"p_follow": 0.0}), ("p_follow 1", {"p_follow": 1.0}),
                          ("1 step", {"seq_len": 1})):
        try:
            SuccessorTask(**kwargs)
            rejected = False
        except ValueError:
            rejected = True
        check(f"SuccessorTask rejects {label}", rejected)

    np.random.seed(3); xs, ys, ms = sym.train_batch(tp, trp, 8, "cpu", torch.float32)
    np.random.seed(3); xp, yp, mp_ = pair.train_batch(tp_p, trp, 8, "cpu", torch.float32)
    np.random.seed(3); xr, yr, _ = sym.train_batch(tp, trp, 8, "cpu", torch.float32)
    check("train batch shape",
          tuple(xs.shape) == (8, 32, 8) and tuple(ys.shape) == tuple(ms.shape) == (8, 32, 4),
          f"x={tuple(xs.shape)} y={tuple(ys.shape)} mask={tuple(ms.shape)}")
    check("every step is scored (all outputs)", bool((ms == 1).all()))
    check("the target is one-hot at every step", bool((ys.sum(-1) == 1).all()))
    check("succ_sym shows one symbol per step on channels 0-3 and leaves channels 4-7 blank",
          bool((xs[..., :4].sum(-1) == 1).all()) and float(xs[..., 4:].abs().sum()) == 0.0)
    check("the target of a step is the symbol shown at the next step", torch.equal(ys[:, :-1], xs[:, 1:, :4]))
    check("train batch deterministic per np-seed", torch.equal(xs, xr) and torch.equal(ys, yr))
    check("same seed: succ_pair shows the same current symbol, and on channels 4-7 the symbol of the step before",
          torch.equal(xp[..., :4], xs[..., :4]) and torch.equal(xp[:, 1:, 4:], xs[:, :-1, :4]))
    check("succ_pair: channels 4-7 are blank at the first step", float(xp[:, 0, 4:].abs().sum()) == 0.0)
    check("same seed: the two variants share targets and mask",
          torch.equal(ys, yp) and torch.equal(ms, mp_))
    two = SuccessorTask("pair", seq_len=2).train_batch(tp_p, trp, 5, "cpu", torch.float32)
    check("the shortest trial (2 steps)",
          tuple(two[0].shape) == (5, 2, 8) and float(two[2].sum()) == 5 * 2 * 4)

    # Held-out set: fixed, independent of the training RNG, shared by the variants.
    before = np.random.get_state()[1].copy()
    v = sym.valid_batch(tp, trp, "cpu", torch.float32)
    check("valid batch does not consume np.random", np.array_equal(before, np.random.get_state()[1]))
    np.random.seed(11)
    v2 = SuccessorTask("sym").valid_batch(tp, trp, "cpu", torch.float32)
    vp = pair.valid_batch(tp_p, trp, "cpu", torch.float32)
    check("valid batch has valid_n_batch trials", tuple(v[0].shape) == (96, 32, 8))
    check("valid batch fixed across calls and task instances",
          torch.equal(v[0], v2[0]) and torch.equal(v[1], v2[1]))
    check("valid batch: the same trials for both variants",
          torch.equal(v[1], vp[1]) and torch.equal(v[2], vp[2])
          and torch.equal(v[0][..., :4], vp[0][..., :4])
          and torch.equal(vp[0][:, 1:, 4:], v[0][:, :-1, :4]))
    other = sym.valid_batch({**tp, "valid_seed": 99}, trp, "cpu", torch.float32)
    check("valid_seed selects the held-out set", not torch.equal(v[0], other[0]))

    # The recorded reference scores are what the task's own loss and accuracy give the
    # two predictors, with the symbols read off the held-out batch itself: its inputs,
    # then its last target. accuracy() takes the first of several equal logits, so it is
    # asked about the steps with a single largest probability; a step where several
    # symbols share the largest counts as one part in as many, as in score().
    x_v, y_v, m_v = (part.double() for part in vp)
    shown = torch.cat([x_v[..., :4].argmax(-1), y_v[:, -1:].argmax(-1)], dim=1).numpy()
    for name, probabilities in (("last follower", last_follower_probabilities(shown, 4, 0.8)),
                                ("optimal filter", optimal_probabilities(shown, 4, 0.8))):
        log_p = torch.log(torch.as_tensor(probabilities))
        loss = float(mpn.masked_cross_entropy_loss_and_grad(log_p, y_v, m_v)[0])
        top = np.isclose(probabilities, probabilities.max(-1, keepdims=True), rtol=0.0, atol=1e-9)
        single = top.sum(-1) == 1
        on_single = pair.accuracy(None, log_p, y_v, m_v * torch.as_tensor(single)[..., None], x_v)
        shared = ((top & (y_v.numpy() > 0)).sum(-1) / top.sum(-1))[~single].sum()
        accuracy = (on_single * single.sum() + shared) / single.size
        recorded = tp["reference"][name]
        check(f"recorded reference '{name}' = the task's loss and accuracy for that predictor",
              abs(recorded["loss"] - loss) < 1e-9 and abs(recorded["accuracy"] - accuracy) < 1e-6,
              f"accuracy {recorded['accuracy']:.4f}, loss {recorded['loss']:.4f} nats")
    check("both variants record the same reference scores, optimal filter ahead",
          tp_p["reference"] == tp["reference"] == sym.reference(tp, trp)
          and list(tp["reference"]) == ["last follower", "optimal filter"]
          and tp["reference"]["optimal filter"]["loss"] < tp["reference"]["last follower"]["loss"]
          and tp["reference"]["optimal filter"]["accuracy"] > tp["reference"]["last follower"]["accuracy"])

    # accuracy: the fraction of steps; query_accuracy: the same, split by whether the
    # symbol of the step has appeared before in its trial.
    wrong = torch.roll(v[1], shifts=1, dims=-1)          # another symbol at every step
    check("accuracy(perfect) = 1, accuracy(all wrong) = 0",
          sym.accuracy(None, v[1], v[1], v[2], v[0]) == 1.0
          and sym.accuracy(None, wrong, v[1], v[2], v[0]) == 0.0)
    half = v[1].clone(); half[:48] = wrong[:48]
    check("accuracy is the fraction of steps",
          abs(sym.accuracy(None, half, v[1], v[2], v[0]) - 0.5) < 1e-6)
    seen = torch.as_tensor(seen_before(shown, 4))
    only_seen = torch.where(seen[..., None], v[1], wrong)      # right exactly where the symbol was seen before
    for variant, batch in (("sym", v), ("pair", vp)):
        split = SuccessorTask(variant).query_accuracy(only_seen, batch[1], batch[0])
        check(f"query_accuracy (succ_{variant}) separates first appearances from later ones",
              split == {"new": 0.0, "seen": 1.0}, str(split))
    check("the first step is always 'new', and most steps are 'seen'",
          not bool(seen[:, 0].any()) and 0.8 < float(seen.float().mean()) < 0.95,
          f"seen on {float(seen.float().mean()):.3f} of the steps")
    no_repeat = torch.eye(8)[None, [0, 1, 2]]                 # one trial: symbols 0, 1, 2
    absent = sym.query_accuracy(torch.eye(4)[None, [1, 2, 3]], torch.eye(4)[None, [1, 2, 3]], no_repeat)
    check("query_accuracy gives nan for an absent kind",
          absent["new"] == 1.0 and math.isnan(absent["seen"]), str(absent))
    pool_x, pool_y, _ = sym._make_batch({"symbol": symbol[:4000]}, "cpu", torch.float64)
    split = sym.query_accuracy(torch.log(torch.as_tensor(p_optimal[:4000])), pool_y, pool_x)
    check("the optimal filter is right on about 0.4 of the 'new' steps and 0.83 of the 'seen' ones",
          0.36 < split["new"] < 0.45 and 0.82 < split["seen"] < 0.85,
          f"new {split['new']:.3f}, seen {split['seen']:.3f}")


def test_succ_illustration():
    """scripts/tasks/illustrations/plot_successor_task.py: the trial it draws is the
    task's own, shown as both tasks code it, and the script writes its figure."""
    from successor_tasks import last_follower_probabilities, optimal_probabilities, seen_before
    module, path = _load_illustration("plot_successor_task")
    data = module.example(n_pool=400)
    sym, pair = data["tasks"]["sym"], data["tasks"]["pair"]
    trial = sym._sample(1, np.random.RandomState(1))
    check("illustration succ: the trial is the task's own (seed 1 by default)",
          (sym.variant, pair.variant) == ("sym", "pair")
          and all(np.array_equal(data[key], trial[key][0]) for key in ("table", "symbol", "followed")))
    for variant, task in data["tasks"].items():
        inputs, labels, _ = task._make_batch(trial, "cpu", torch.float64)
        check(f"illustration succ_{variant}: the drawn input and target are the task's",
              np.array_equal(data["inputs"][variant], inputs[0].numpy())
              and np.array_equal(data["target"], labels[0].numpy()))
    follower = trial["table"][0][trial["symbol"][0, :-1]]
    check("illustration succ: 'seen' and 'follows' are read off the trial",
          np.array_equal(data["seen"], seen_before(trial["symbol"], 4)[0])
          and np.array_equal(data["follows"], trial["symbol"][0, 1:] == follower))
    check("illustration succ: the example has every symbol, and steps whose next symbol is not the follower",
          set(data["symbol"][:-1]) == {0, 1, 2, 3} and 2 <= int((~data["follows"]).sum()) <= 10)
    for key, probabilities in (("p_optimal", optimal_probabilities(trial["symbol"], 4, 0.8)),
                               ("p_last", last_follower_probabilities(trial["symbol"], 4, 0.8))):
        check(f"illustration succ: {key} is what the task's reference predictor gives the follower",
              np.allclose(data[key], probabilities[0][np.arange(32), follower], rtol=0, atol=1e-12))
    check("illustration succ: the optimal filter beats the last follower on the pool",
          data["pool"]["optimal filter"]["loss"] < data["pool"]["last follower"]["loss"]
          and data["pool"]["optimal filter"]["accuracy"] > data["pool"]["last follower"]["accuracy"])
    other = module.example("K5_p90_T24", n_pool=16)
    check("illustration succ: --params builds both tasks from the task-name fragments",
          all((other["tasks"][v].n_symbols, other["tasks"][v].p_follow, other["tasks"][v].seq_len)
              == (5, 0.9, 24) for v in ("sym", "pair"))
          and other["symbol"].shape == (25,) and other["inputs"]["pair"].shape == (24, 10))
    check("illustration succ: default output names",
          module.default_output().name == "successor_task.png"
          and module.default_output("K5_p90").name == "successor_task_K5_p90.png"
          and module.default_output().parent == path.parent)
    with tempfile.TemporaryDirectory() as directory:
        written = module.main(["--output", os.path.join(directory, "succ.png")])
        check("illustration succ: the script writes its figure", os.path.getsize(written) > 10_000)
        written = module.main(["--params", "K6_T20", "--output", os.path.join(directory, "succ6.png")])
        check("illustration succ: it also draws 6 symbols", os.path.getsize(written) > 10_000)


def test_registry():
    print("── registry (make_task / acc_label_for) ──")
    check("seqmnist -> SeqMNISTTask row",
          isinstance(tasks.make_task("seqmnist"), tasks.SeqMNISTTask)
          and tasks.make_task("seqmnist").mode == "row")
    check("seqmnist_pixel -> SeqMNISTTask pixel",
          tasks.make_task("seqmnist_pixel").mode == "pixel")
    check("adding -> AddingProblemTask (200, 2)",
          isinstance(tasks.make_task("adding"), tasks.AddingProblemTask)
          and tasks.make_task("adding").seq_len == 200
          and tasks.make_task("adding").n_marks == 2)
    check("adding_L500_m3 parses len/marks",
          tasks.make_task("adding_L500_m3").seq_len == 500
          and tasks.make_task("adding_L500_m3").n_marks == 3)
    check("twohop -> TwoHopRecallTask (K=4, delay=4)",
          isinstance(tasks.make_task("twohop"), tasks.TwoHopRecallTask)
          and tasks.make_task("twohop").n_symbols == 4
          and tasks.make_task("twohop").delay == 4)
    parsed = tasks.make_task("twohop_K6_d2")
    check("twohop_K6_d2 parses symbols/delay",
          (parsed.n_symbols, parsed.delay, parsed.seq_len, parsed.feat_dim) == (6, 2, 15, 18))
    check("twohop_d0 keeps the default K",
          (tasks.make_task("twohop_d0").n_symbols, tasks.make_task("twohop_d0").delay) == (4, 0))
    for bad in ("twohop_x3", "twohop_K4_K5", "twohop_K"):
        try:
            tasks.make_task(bad)
            rejected = False
        except ValueError:
            rejected = True
        check(f"malformed name {bad} is rejected", rejected)
    check("acc_label / metric twohop",
          tasks.acc_label_for("twohop") == "classification accuracy (%)"
          and tasks.metric_for("twohop") == "accuracy")
    wh = tasks.make_task("wh_mid")
    check("wh_mid -> NonlinearSystemTask (alpha=0.6, beta=0.9, gain=6, T=64)",
          isinstance(wh, tasks.NonlinearSystemTask)
          and (wh.variant, wh.alpha, wh.beta, wh.gain, wh.seq_len) == ("mid", 0.6, 0.9, 6.0, 64))
    check("wh_out -> the 'out' variant", tasks.make_task("wh_out").variant == "out")
    parsed = tasks.make_task("wh_mid_b95_g2p5_T32_a50")
    check("wh_mid_b95_g2p5_T32_a50 parses beta/gain/length/alpha",
          (parsed.variant, parsed.alpha, parsed.beta, parsed.gain, parsed.seq_len)
          == ("mid", 0.5, 0.95, 2.5, 32))
    check("wh_out_b97p5 reads 'p' as the decimal point", tasks.make_task("wh_out_b97p5").beta == 0.975)
    for bad in ("wh", "wh_foo", "wh_mid_x3", "wh_mid_b", "wh_mid_b95_b90", "wh_mid_T3p5",
                "wh_mid_b100", "wh_mid_g0", "wh_mid_T1"):
        try:
            tasks.make_task(bad)
            rejected = False
        except ValueError:
            rejected = True
        check(f"malformed name {bad} is rejected", rejected)
    check("acc_label / metric wh", tasks.acc_label_for("wh_mid") == "MSE loss"
          and tasks.metric_for("wh_out") == "loss")
    repalt = tasks.make_task("repalt_sym")
    check("repalt_sym -> RepeatAlternateTask (p_repeat=0.75, hazard=0.025, T=64)",
          isinstance(repalt, tasks.RepeatAlternateTask)
          and (repalt.variant, repalt.p_repeat, repalt.hazard, repalt.seq_len) == ("sym", 0.75, 0.025, 64))
    check("repalt_trans -> the 'trans' variant", tasks.make_task("repalt_trans").variant == "trans")
    parsed = tasks.make_task("repalt_trans_T128_p60_h0p5")
    check("repalt_trans_T128_p60_h0p5 parses length/p_repeat/hazard",
          (parsed.variant, parsed.p_repeat, parsed.hazard, parsed.seq_len) == ("trans", 0.6, 0.005, 128))
    check("repalt_sym_p62p5 reads 'p' as the decimal point",
          tasks.make_task("repalt_sym_p62p5").p_repeat == 0.625)
    for bad in ("repalt", "repalt_foo", "repalt_sym_x3", "repalt_sym_p", "repalt_sym_p75_p80",
                "repalt_sym_T3p5", "repalt_sym_p50", "repalt_sym_p100", "repalt_sym_h60",
                "repalt_sym_T1"):
        try:
            tasks.make_task(bad)
            rejected = False
        except ValueError:
            rejected = True
        check(f"malformed name {bad} is rejected", rejected)
    check("acc_label / metric repalt", tasks.acc_label_for("repalt_sym") == "cross-entropy (nats)"
          and tasks.metric_for("repalt_trans") == "loss")
    succ = tasks.make_task("succ_sym")
    check("succ_sym -> SuccessorTask (4 symbols, p_follow=0.8, T=32)",
          isinstance(succ, tasks.SuccessorTask)
          and (succ.variant, succ.n_symbols, succ.p_follow, succ.seq_len) == ("sym", 4, 0.8, 32))
    check("succ_pair -> the 'pair' variant", tasks.make_task("succ_pair").variant == "pair")
    parsed = tasks.make_task("succ_pair_T48_K5_p90")
    check("succ_pair_T48_K5_p90 parses length/symbols/p_follow",
          (parsed.variant, parsed.n_symbols, parsed.p_follow, parsed.seq_len, parsed.feat_dim)
          == ("pair", 5, 0.9, 48, 10))
    check("succ_sym_p87p5 reads 'p' as the decimal point",
          tasks.make_task("succ_sym_p87p5").p_follow == 0.875)
    for bad in ("succ", "succ_foo", "succ_sym_x3", "succ_sym_K", "succ_sym_K4_K5", "succ_sym_K3p5",
                "succ_sym_T3p5", "succ_sym_K1", "succ_sym_K9", "succ_sym_p0", "succ_sym_p100",
                "succ_sym_T1"):
        try:
            tasks.make_task(bad)
            rejected = False
        except ValueError:
            rejected = True
        check(f"malformed name {bad} is rejected", rejected)
    check("acc_label / metric succ", tasks.acc_label_for("succ_sym") == "cross-entropy (nats)"
          and tasks.metric_for("succ_pair") == "loss")
    check("ring task -> MultiTaskAdapter",
          isinstance(tasks.make_task("delaygo"), tasks.MultiTaskAdapter))
    check("acc_label seqmnist", tasks.acc_label_for("seqmnist") == "classification accuracy (%)")
    check("acc_label adding", tasks.acc_label_for("adding") == "masked-MSE loss")
    check("acc_label ring", tasks.acc_label_for("contextdelaydm1") == "angle accuracy (%)")
    # plotted metric per task: adding plots loss, the rest plot accuracy
    check("metric adding = loss", tasks.metric_for("adding") == "loss")
    check("metric seqmnist = accuracy", tasks.metric_for("seqmnist") == "accuracy")
    check("metric ring = accuracy", tasks.metric_for("delaygo") == "accuracy")


# ─── 7: integration — a few steps reduce the loss for both nets ──────────────
def _net_params(net_type, n_in, n_hidden, n_out):
    npar = {
        "n_neurons": [n_in, n_hidden, n_out], "loss_type": "MSE", "activation": "tanh",
        "output_bias": False, "output_matrix": "", "dt": 40,
        "learning_rule": "bptt", "feedback_mode": "exact_spatial",
        "ml_params": {"bias": True, "mp_type": "mult", "m_update_type": "hebb_assoc",
                      "m_activation": "linear", "modulation_bounds": False,
                      "eta_type": "scalar", "eta_train": False, "lam_type": "scalar",
                      "lam_train": False, "m_time_scale": 4000, "W_freeze": False},
    }
    if net_type == "dmpn":
        npar.update({"linear_embed": n_hidden, "input_layer_add": True,
                     "input_layer_add_trainable": True, "input_layer_bias": True,
                     "input_init_type": "xavier"})
    if net_type == "vanilla":
        npar.update({"hidden_bias": True, "leaky": True, "alpha": 0.8})
    return npar


def _train_a_bit(net, t, tp, trp, steps=40, lr=5e-3, batch=32):
    """Run `steps` optimizer steps; return (loss_first, loss_last)."""
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    first = last = None
    np.random.seed(0)
    for s in range(steps):
        xb, yb, mb = t.train_batch(tp, trp, batch, "cpu", torch.float32)
        opt.zero_grad()
        g = net.sequence_gradients(xb, yb, mb)
        torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 10)
        opt.step()
        if net.param_clamping:
            net.param_clamp()
        if s == 0:
            first = float(g["loss"])
        last = float(g["loss"])
    return first, last


def _integration_for(task_name, t, n_out, steps=40):
    """A few optimizer steps on task `t` should reduce the loss for both nets and
    both rules (pipeline works end to end)."""
    tp, trp, _ = t.init_params({"dt": 40}, {"valid_n_batch": 100}, {"n_neurons": [1, 32, 1]})
    for net_type, cls, label in (("dmpn", mpn.DeepMultiPlasticNet, "MPN"),
                                 ("vanilla", rnn.LeakyRNN, "RNN")):
        for rule in ("bptt", "local_diag_rflo"):
            torch.manual_seed(0); np.random.seed(0)
            npar = _net_params(net_type, t.feat_dim, 32, n_out)
            npar["learning_rule"] = rule
            net = cls(npar, verbose=False).to(torch.float32)
            net.learning_rule = rule
            f, l = _train_a_bit(net, t, tp, trp, steps=steps)
            check(f"{task_name} {label} {rule}: loss decreases", l < f, f"{f:.3e} -> {l:.3e}")


def test_integration_seqmnist():
    print("── integration: loss decreases on seq-MNIST (both nets, both rules) ──")
    t = tasks.SeqMNISTTask(mode="row")
    if not _mnist_available(t):
        print(f"  [SKIP] MNIST idx files not found at {t._root({})}")
        return
    _integration_for("seqmnist", t, t.n_classes, steps=40)


def test_integration_adding():
    print("── integration: loss decreases on adding (short seq, both nets, both rules) ──")
    # Short sequence so the test stays fast; the framing is identical to seq_len=200.
    t = tasks.make_task("adding_L30_m2")
    _integration_for("adding", t, t.n_output, steps=40)


def test_integration_wh():
    print("── integration: loss decreases on wh_mid / wh_out (both nets, both rules) ──")
    for name in ("wh_mid_T24", "wh_out_T24"):
        t = tasks.make_task(name)
        _integration_for(name, t, t.n_output, steps=40)


def test_integration_twohop():
    print("── integration: one real update on two-hop recall (cross-entropy) ──")
    t = tasks.make_task("twohop")
    tp, trp, _ = t.init_params({"dt": 40}, {"valid_n_batch": 32}, {"n_neurons": [1, 16, 16, 1]})
    np.random.seed(0)
    xb, yb, mb = t.train_batch(tp, trp, 16, "cpu", torch.float32)
    target = yb[:, -1].argmax(-1)
    cases = [("MPN (2 MP layers)", "dmpn", mpn.DeepMultiPlasticNet, rule, ("W", "W1", "W_output"))
             for rule in ("bptt", "local_direct")]
    cases += [(label, "vanilla", cls, rule, ("W_input", "W_rec", "W_output"))
              for label, cls in (("RNN", rnn.LeakyRNN), ("GRU", gru.GRU))
              for rule in ("bptt", "local_diag_rflo")]
    for label, net_type, cls, rule, keys in cases:
        torch.manual_seed(0); np.random.seed(0)
        npar = _net_params(net_type, t.feat_dim, 16, t.n_output)
        if net_type == "dmpn":
            npar["n_neurons"] = [t.feat_dim, 16, 16, t.n_output]      # embedding + two MP layers
        npar["learning_rule"] = rule
        net = cls(npar, verbose=False).to(torch.float32)
        net.learning_rule = rule
        if net_type == "dmpn":
            check(f"twohop {label}: two MP layers built", len(net.mp_layers) == 2)
        params = [p for p in net.parameters() if p.requires_grad]
        before = [p.detach().clone() for p in params]
        opt = torch.optim.Adam(params, lr=1e-3)
        opt.zero_grad()
        g = net.sequence_gradients(xb, yb, mb, loss_and_grad=t.loss_and_grad)
        ce = F.cross_entropy(g["outputs"][:, -1], target)
        check(f"twohop {label} {rule}: loss is the final-step cross-entropy",
              abs(float(g["loss"]) - float(ce)) < 1e-5, f"{float(g['loss']):.4f} vs {float(ce):.4f}")
        check(f"twohop {label} {rule}: gradients finite and nonzero ({', '.join(keys)})",
              all(bool(torch.isfinite(g[k]).all()) and float(g[k].abs().sum()) > 0 for k in keys))
        opt.step()
        if net.param_clamping:
            net.param_clamp()
        check(f"twohop {label} {rule}: the update changes the parameters and keeps them finite",
              any(not torch.equal(p, b) for p, b in zip(params, before))
              and all(bool(torch.isfinite(p).all()) for p in params))


def test_integration_repalt():
    print("── integration: repeat/alternate, cross-entropy at every scored step ──")
    for name in ("repalt_sym_T12", "repalt_trans_T12"):
        t = tasks.make_task(name)
        tp, trp, _ = t.init_params({"dt": 40}, {"valid_n_batch": 32}, {"n_neurons": [1, 16, 16, 1]})
        np.random.seed(0)
        xb, yb, mb = t.train_batch(tp, trp, 16, "cpu", torch.float32)
        target = yb[:, 1:].argmax(-1)
        cases = [("MPN (2 MP layers)", "dmpn", mpn.DeepMultiPlasticNet, rule, ("W", "W1", "W_output"))
                 for rule in ("bptt", "local_direct", "local_diag_rflo")]
        cases += [(label, "vanilla", cls, rule, ("W_input", "W_rec", "W_output"))
                  for label, cls in (("RNN", rnn.LeakyRNN), ("GRU", gru.GRU))
                  for rule in ("bptt", "local_diag_rflo")]
        for label, net_type, cls, rule, keys in cases:
            torch.manual_seed(0); np.random.seed(0)
            npar = _net_params(net_type, t.feat_dim, 16, t.n_output)
            if net_type == "dmpn":
                npar["n_neurons"] = [t.feat_dim, 16, 16, t.n_output]      # embedding + two MP layers
            npar["learning_rule"] = rule
            net = cls(npar, verbose=False).to(torch.float32)
            net.learning_rule = rule
            params = [p for p in net.parameters() if p.requires_grad]
            before = [p.detach().clone() for p in params]
            opt = torch.optim.Adam(params, lr=1e-3)
            opt.zero_grad()
            g = net.sequence_gradients(xb, yb, mb, loss_and_grad=t.loss_and_grad)
            ce = F.cross_entropy(g["outputs"][:, 1:].reshape(-1, t.n_output), target.reshape(-1))
            check(f"{name} {label} {rule}: loss is the cross-entropy over every step but the first",
                  abs(float(g["loss"]) - float(ce)) < 1e-5, f"{float(g['loss']):.4f} vs {float(ce):.4f}")
            check(f"{name} {label} {rule}: gradients finite and nonzero ({', '.join(keys)})",
                  all(bool(torch.isfinite(g[k]).all()) and float(g[k].abs().sum()) > 0 for k in keys))
            opt.step()
            if net.param_clamping:
                net.param_clamp()
            check(f"{name} {label} {rule}: the update changes the parameters and keeps them finite",
                  any(not torch.equal(p, b) for p, b in zip(params, before))
                  and all(bool(torch.isfinite(p).all()) for p in params))


def test_integration_succ():
    print("── integration: successor tasks, cross-entropy at every step ──")
    start = {}
    for name in ("succ_sym_T12", "succ_pair_T12"):
        t = tasks.make_task(name)
        tp, trp, _ = t.init_params({"dt": 40}, {"valid_n_batch": 32}, {"n_neurons": [1, 16, 16, 1]})
        np.random.seed(0)
        xb, yb, mb = t.train_batch(tp, trp, 16, "cpu", torch.float32)
        target = yb.argmax(-1)
        cases = [("MPN (2 MP layers)", "dmpn", mpn.DeepMultiPlasticNet, rule, ("W", "W1", "W_output"))
                 for rule in ("bptt", "local_direct", "local_diag_rflo")]
        cases += [(label, "vanilla", cls, rule, ("W_input", "W_rec", "W_output"))
                  for label, cls in (("RNN", rnn.LeakyRNN), ("GRU", gru.GRU))
                  for rule in ("bptt", "local_diag_rflo")]
        for label, net_type, cls, rule, keys in cases:
            torch.manual_seed(0); np.random.seed(0)
            npar = _net_params(net_type, t.feat_dim, 16, t.n_output)
            if net_type == "dmpn":
                npar["n_neurons"] = [t.feat_dim, 16, 16, t.n_output]      # embedding + two MP layers
            npar["learning_rule"] = rule
            net = cls(npar, verbose=False).to(torch.float32)
            net.learning_rule = rule
            params = [p for p in net.parameters() if p.requires_grad]
            before = [p.detach().clone() for p in params]
            if (label, rule) == ("MPN (2 MP layers)", "bptt"):
                start[name] = before
            opt = torch.optim.Adam(params, lr=1e-3)
            opt.zero_grad()
            g = net.sequence_gradients(xb, yb, mb, loss_and_grad=t.loss_and_grad)
            ce = F.cross_entropy(g["outputs"].reshape(-1, t.n_output), target.reshape(-1))
            check(f"{name} {label} {rule}: loss is the cross-entropy over every step",
                  abs(float(g["loss"]) - float(ce)) < 1e-5, f"{float(g['loss']):.4f} vs {float(ce):.4f}")
            check(f"{name} {label} {rule}: gradients finite and nonzero ({', '.join(keys)})",
                  all(bool(torch.isfinite(g[k]).all()) and float(g[k].abs().sum()) > 0 for k in keys))
            opt.step()
            if net.param_clamping:
                net.param_clamp()
            check(f"{name} {label} {rule}: the update changes the parameters and keeps them finite",
                  any(not torch.equal(p, b) for p, b in zip(params, before))
                  and all(bool(torch.isfinite(p).all()) for p in params))
    check("the same seed builds the same network for succ_sym and succ_pair",
          len(start["succ_sym_T12"]) == len(start["succ_pair_T12"])
          and all(torch.equal(a, b) for a, b in zip(start["succ_sym_T12"], start["succ_pair_T12"])))


if __name__ == "__main__":
    print("=" * 68)
    check_seqmnist_task("row", 28, 28)
    check_seqmnist_task("pixel", 784, 1)
    test_adding_task()
    test_twohop_task()
    test_twohop_illustration()
    test_wh_task()
    test_wh_illustration()
    test_repalt_task()
    test_repalt_illustration()
    test_succ_task()
    test_succ_illustration()
    test_registry()
    test_integration_seqmnist()
    test_integration_adding()
    test_integration_wh()
    test_integration_twohop()
    test_integration_repalt()
    test_integration_succ()
    print("=" * 68)
    print(f"{'ALL TASK TESTS PASSED' if FAIL == 0 else f'{FAIL} CHECK(S) FAILED'}  "
          f"({PASS} passed, {FAIL} failed)")
    raise SystemExit(1 if FAIL else 0)
