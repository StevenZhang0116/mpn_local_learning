#!/usr/bin/env python
# coding: utf-8
"""
fixed_random_top1 with equal widths is a set of independent chains: train them directly.

With --mp-input-routing fixed_random_top1 and equal layer widths, every MP unit reads one
unit of the layer below and the assignment is a permutation. A deep MPN with an embedding
and L MP layers of width N is then N separate scalar chains of L synapses, mixed only by
the dense embedding in front and the linear readout behind:

    a_0(t) = tanh(e . u(t) + beta)                           the chain's embedding unit
    a_l(t) = tanh(w_l (1 + m_l(t-1)) a_(l-1)(t) + b_l)       MP layer l = 1..L, one synapse
    m_l(t) = clip(lam m_l(t-1) + eta a_l(t) a_(l-1)(t), -1, 1)
    logits = V a_L(T)                                        at the last step, no output bias

A trial then costs L N numbers per step instead of the network's L modulation matrices of
N x N, so two-hop recall can be trained for hundreds of thousands of steps at many widths
at once. scripts/analysis/illustrations/top1_chains.png draws the equivalence for L = 2.

The recursion is core/mpn_chains.py's, which train_mpn.py --mp-chains also runs. That flag
trains one network with everything the training script offers (any task, rule and input
mode, its logs, figures and checkpoints). This script is for what the training script
does not do: many widths and initial scales side by side in one run on two-hop recall,
and the analyses of the chains below.

    check     the chains against the network train_mpn.py builds, or against a saved one:
              final-step logits, loss and every gradient of every rule on one batch
    train     several independent networks ("blocks") on one stream of batches
    summary   per block of a run: from which step one-hop and two-hop accuracy hold
    tuning    over a run's snapshots: how the chains' tuning to the answer grows
    readout   one snapshot: where the answer sits, by taking chains out of the readout

    python scripts/analysis/top1_chains.py check
    python scripts/analysis/top1_chains.py check --layers 3
    python scripts/analysis/top1_chains.py train --symbols 5 --widths 64 256 256 1024c256 \\
        --rules bptt local_direct local_diag_rflo --steps 100000 --snap-every 10000 --tag demo
    python scripts/analysis/top1_chains.py summary demo
    python scripts/analysis/top1_chains.py tuning demo --blocks 1 3
    python scripts/analysis/top1_chains.py readout demo --block 3 --step 100000

`train` follows REFERENCE below, the train_mpn.py command of the saved runs: the same
initial distributions, Adam at 1e-3, batch 128, gradient-norm clip 10, eta 0.3, lam 0.99,
float32. --layers sets the number of MP layers of every block (default 2, as in the saved
runs). --rules takes bptt, local_direct and local_diag_rflo as that command defines them
(--input-mode exact, --local-bias-mode exact, --cross-layer-steps 0, the global
exact_spatial signal); chain_gradients says what each one is for a chain. There is one
block per rule and width. Every block has its own readout, loss, clip and Adam state, so
the blocks do not interact. They share the training batches and the held-out set, and
the blocks of one width start from the same parameters under every rule. A width written
1024c256 is a block of 1024 chains whose per-chain initial scales (embedding weights,
embedding bias and the MP biases, which all shrink with the width in train_mpn.py) are
those of a width-256 network. A plain 1024 uses the scales of width 1024.

Outputs go to scripts/analysis/top1_chains/ (or --output-dir), named after --tag:
<tag>.json (the setting), <tag>.log, <tag>_metrics.tsv (one row per logged step and
block), <tag>_step<step>.pt (parameters) and <tag>_resume.pt (state for --resume). A
tag that already has files there is not overwritten: `train` then needs --resume or
another --tag. A resumed run logs to <tag>_<pid>.log. `tuning` and `readout` log what
they print, to <tag>_tuning_<time>_<pid>.log and <tag>_readout_<time>_<pid>.log. Blocks
are numbered rule by rule, each rule in the order of --widths. The results of the runs
kept there are in docs/fixed_random_top1_twohop.md.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))  # the training scripts and their _bootstrap
import _bootstrap  # noqa: E402,F401  (puts core/ and scripts/tasks/ on sys.path)
import mpn_chains  # noqa: E402
import tasks  # noqa: E402
import train_mpn  # noqa: E402
from associative_recall_tasks import two_hop_generator  # noqa: E402
from embedding_credit_paths import training_config  # noqa: E402
from run_logging import rename_active_log, tee_output  # noqa: E402

NAME = Path(__file__).stem

# The train_mpn.py command of the saved fixed_random_top1 two-hop runs, without --task,
# --hidden, --seed and --steps, and with --rules cut down to bptt. Those runs used seed 0
# and 30000 steps and trained local_direct and local_diag_rflo alongside. Their logs are
# in log/ and their networks in checkpoints/:
#   dmpn_twohop_K4_d15_20261128_172917_ce7c7dabf335   --hidden 256 256
#   dmpn_twohop_K4_d15_20261129_211727_8e51f9ad4bc5   --hidden 128 128
#   dmpn_twohop_K8_d15_20261129_205059_28ce0a8ffdfc   --hidden 256 256
REFERENCE = (
    "--no-residual --eta 0.3 --lam 0.99 --mp-input-routing fixed_random_top1 "
    "--mp-weight-init-scale active_fanin --local-bias-mode exact --cross-layer-steps 0 "
    "--input-mode exact --rules bptt --optimizer adam --lr 0.001 --lr-schedule constant "
    "--runs 1"
).split()
ETA, LAM, CLIP = 0.3, 0.99, 10.0      # --eta, --lam and train_mpn.py's gradient-norm clip
RULES = ("bptt", "local_direct", "local_diag_rflo")

COLUMNS = ("step", "minutes", "block", "rule", "spec", "width", "acc_1hop", "acc_2hop",
           "ce_1hop", "ce_2hop", "eA", "eB", "eC")
PARTS = ("A", "B", "C", "AB", "AC", "BC", "ABC", "total")
VALID_SEED, EVAL_CHUNK, RESUME_EVERY = 1234, 512, 5000
TOLERANCE = 1e-9                      # of `check`, in float64


# ── the chain model ──────────────────────────────────────────────────────────────────
def names(layers):
    """The parameters of chains with `layers` MP layers, in the order they are stored:
    the embedding (e, beta), w<l> and b<l> of MP layer l = 1..layers, and the readout V.
    Each has one row per chain, except V, which is (symbols, chains)."""
    return ("e", "beta", *(f"{kind}{l}" for l in range(1, layers + 1) for kind in "wb"), "V")


def depth_of(P):
    """The number of MP layers of the chain parameters P."""
    return (len(P) - 3) // 2


def as_chains(P, eta=ETA, lam=LAM):
    """The chain parameters P as core/mpn_chains.py steps them: every unit reads the unit at
    its own position, the units are tanh and the modulations are clipped to [-1, 1]."""
    depth = depth_of(P)
    return mpn_chains.Chains(
        weights=[P[f"w{l}"] for l in range(1, depth + 1)],
        biases=[P[f"b{l}"] for l in range(1, depth + 1)],
        routes=[None] * depth, eta=[eta] * depth, lam=[lam] * depth,
        write=[mpn_chains.hard_bound(-1.0, 1.0)] * depth, additive=[False] * depth, act=torch.tanh)


def last_step(P, X, eta=ETA, lam=LAM):
    """(acts, m) at the last step for inputs X of shape (trials, steps, 3 * symbols).
    acts[0] is the embedding output and acts[l] the activity of MP layer l; m[l - 1] is
    the modulation of layer l as the step before left it, which is what the last step
    reads. Each is (trials, chains). The modulations start at zero."""
    xs = torch.tanh(X @ P["e"].T + P["beta"])
    start = [xs.new_zeros(xs.shape[0], xs.shape[-1]) for _ in range(depth_of(P))]
    for acts, m in mpn_chains.unroll(as_chains(P, eta, lam), xs, start):
        pass
    return acts, m


def final_activity(P, X, eta=ETA, lam=LAM):
    """The top MP layer's activity at the last step, (trials, chains)."""
    return last_step(P, X, eta, lam)[0][-1]


def chain_gradients(P, X, loss, direct=None, rflo=None, eta=ETA, lam=LAM):
    """{name: gradient} of `loss`, a function of the top layer's final activity, for the
    chain parameters P, each chain by its own rule. `direct` and `rflo` are boolean masks
    over the chains (None: no such chain); every other chain uses BPTT.

    With the loss at the last step only, the three rules of REFERENCE agree on the
    readout V, whose gradient is exact in each, and on the embedding (e, beta), which
    --input-mode exact gives the BPTT gradient. They differ in the MP parameters:

      bptt             autograd through the whole trial
      local_diag_rflo  the top layer as BPTT: with one input per unit its diagonal
                       eligibility is exact. Every layer below with its own history
                       through its memory, but credited through the present weights
                       w (1 + m) of the layers above alone, their memories held fixed:
                       what its activity wrote into those memories earns nothing
      local_direct     every layer through the last step alone, all memories held fixed
    """
    depth = depth_of(P)
    order = names(depth)
    acts, m = last_step(P, X, eta, lam)
    chains = as_chains(P, eta, lam)

    def above(h, l):
        """Layer l's activity h, carried through the layers above with fixed memories."""
        return mpn_chains.replay(chains, h, l, m)

    lower = range(1, depth) if rflo is not None else ()
    grads = dict(zip(order, torch.autograd.grad(loss(acts[-1]), [P[name] for name in order],
                                                retain_graph=len(lower) > 0)))
    for l in lower:
        mine = (f"w{l}", f"b{l}")
        local = torch.autograd.grad(loss(above(acts[l], l)), [P[name] for name in mine],
                                    retain_graph=l < depth - 1)
        for name, value in zip(mine, local):
            grads[name] = torch.where(rflo, value, grads[name])
    if direct is not None:
        mine = order[2:-1]
        local = torch.autograd.grad(loss(above(acts[0].detach(), 0)), [P[name] for name in mine])
        for name, value in zip(mine, local):
            grads[name] = torch.where(direct, value, grads[name])
    return grads


def chain_index(net):
    """[units of the embedding, of MP layer 1, ..., of the top MP layer] on every chain,
    for a network under fixed_random_top1 with equal widths: chain k ends in unit k of the
    top MP layer, and each of its units reads the chain's unit one layer below. With two
    MP layers this is (j, i, k)."""
    if getattr(net, "mp_input_routing", None) != "fixed_random_top1":
        raise ValueError("the chain model is written for --mp-input-routing fixed_random_top1")
    layers = list(net.mp_layers)
    index = [torch.arange(layers[-1].n_output)]
    for layer in reversed(layers):
        route = layer.routing_index.long()
        if sorted(route.tolist()) != list(range(layer.n_input)):
            raise ValueError("every MP layer's routing must be a permutation: "
                             "fixed_random_top1 with equal widths")
        index.insert(0, route[index[0]])
    return index


def chain_params(net):
    """The network's routed entries, one row per chain: {name: tensor} over names()."""
    index = chain_index(net)
    P = {"e": net.W_initial_linear.weight[index[0]], "beta": net.W_initial_linear.bias[index[0]]}
    for l, layer in enumerate(net.mp_layers, start=1):
        P[f"w{l}"], P[f"b{l}"] = layer.W[index[l], index[l - 1]], layer.b[index[l]]
    P["V"] = net.W_output
    return {name: value.detach().clone() for name, value in P.items()}


def reference_network(symbols, width, delay, seed=0, batch=32, layers=2):
    """(net, batch, loss_and_grad): the network train_mpn.py builds for REFERENCE with
    `layers` MP layers of one width, at its initial weights and in float64, one training
    batch and the task's loss, set up as in train_common.run_seed. It is the standard
    class, with its dense memories: what `check` compares the chains with."""
    cfg = training_config(["--task", f"twohop_K{symbols}_d{delay}", "--net", "dmpn",
                           "--hidden", *[str(width)] * layers, *REFERENCE, "--no-mp-chains",
                           "--seed", str(seed)])
    np.random.seed(seed)
    torch.manual_seed(seed)
    task = cfg.task if cfg.task is not None else tasks.make_task(cfg.ruleset)
    task_params, train_params, net_params = task.init_params(*cfg.build_params())
    net = cfg.net_factory(net_params, False).double()
    data = task.train_batch(task_params, train_params, batch, torch.device("cpu"), torch.float64)
    return net, data, task.loss_and_grad


def saved_network(path, delay, seed=0, batch=32):
    """(net, batch, loss_and_grad) for a network train_mpn.py saved, in float64 and as the
    standard class, which is what `check` compares the chains with (also for a network
    trained with --mp-chains)."""
    net = train_mpn.load_net(path, device=torch.device("cpu"), dtype=torch.float64, chains=False)
    task = tasks.make_task(f"twohop_K{net.n_output}_d{delay}")
    np.random.seed(seed)
    data = task.train_batch({}, {}, batch, torch.device("cpu"), torch.float64)
    return net, data, task.loss_and_grad


def has_reference_rules(net):
    """Whether the network's local rules are the ones chain_gradients implements."""
    return (net.input_mode == "exact" and net.cross_layer_steps == 0
            and net.learning_signal == "global" and net.feedback_mode == "exact_spatial"
            and all(layer.local_bias_mode == "exact" and layer.rflo_trace_rho is None
                    for layer in net.mp_layers))


def check(net, batch, loss_and_grad):
    """{quantity: largest absolute difference} between the chain model and the network on
    one batch: final-step logits, loss and, for every rule, each gradient on the routed
    entries and the largest gradient the network gives an MP weight that is not routed
    (the chain model has none). The local rules are compared when the network's own are
    the ones of REFERENCE (has_reference_rules); otherwise BPTT alone."""
    inputs, labels, mask = batch
    layers = list(net.mp_layers)
    rates = {(float(layer.eta), float(layer.lam)) for layer in layers}
    if len(rates) != 1:
        raise ValueError("the chain model takes one eta and one lam for every MP layer")
    (eta, lam), = rates
    index = chain_index(net)
    everyone = torch.ones(len(index[0]), dtype=torch.bool)
    gaps, rule_of_net = {}, net.learning_rule
    try:
        for rule in (RULES if has_reference_rules(net) else RULES[:1]):
            net.learning_rule = rule
            ref = net.sequence_gradients(inputs, labels, mask, loss_and_grad=loss_and_grad)
            P = {name: value.requires_grad_(True) for name, value in chain_params(net).items()}

            def loss(a):
                return loss_and_grad((a @ P["V"].T + net.b_output)[:, None], labels[:, -1:], mask[:, -1:])[0]

            grads = chain_gradients(P, inputs, loss, direct=everyone if rule == "local_direct" else None,
                                    rflo=everyone if rule == "local_diag_rflo" else None, eta=eta, lam=lam)
            if rule == "bptt":
                with torch.no_grad():
                    a = final_activity(P, inputs, eta, lam)
                    gaps["final-step logits"] = (ref["outputs"][:, -1] - (a @ P["V"].T + net.b_output)).abs().max()
                    gaps["loss"] = (ref["loss"] - loss(a)).abs()
            routed = {"e": ref["W_in"][index[0]], "beta": ref["b_in"][index[0]], "V": ref["W_output"]}
            stray = {}
            for l in range(1, len(layers) + 1):         # the network's keys: W, b, then W1, b1, ...
                key = "" if l == 1 else str(l - 1)
                routed[f"w{l}"] = ref[f"W{key}"][index[l], index[l - 1]]
                routed[f"b{l}"] = ref[f"b{key}"][index[l]]
                stray[f"W{key}"] = ref[f"W{key}"].clone()
                stray[f"W{key}"][index[l], index[l - 1]] = 0.0
            for name in names(len(layers)):
                gaps[f"{rule}: d loss / d {name}"] = (routed[name] - grads[name]).abs().max()
            for key, value in stray.items():
                gaps[f"{rule}: {key}, entries off the route"] = value.abs().max()
    finally:
        net.learning_rule = rule_of_net
    return {name: float(gap) for name, gap in gaps.items()}


# ── blocks and their training ────────────────────────────────────────────────────────
def parse_width(spec):
    """'1024' -> (1024, 1024); '1024c256' -> (1024, 256): the number of chains, and the
    network width whose initial scales they take."""
    chains, _, scale = str(spec).partition("c")
    return int(chains), int(scale or chains)


def with_defaults(config):
    """A run's setting, with the keys that runs made before --rules and --layers do not
    have: they trained two MP layers by BPTT."""
    return {"rules": ["bptt"], "layers": 2, **config}


def block_layout(config):
    """[(rule, width label, chains)] of a run: one block per rule and width, rule by rule."""
    return [(rule, label, parse_width(label)[0]) for rule in config["rules"] for label in config["widths"]]


def init_block(symbols, chains, rs, scale_width=None, layers=2):
    """Initial parameters of one block, drawn from `rs` with the distributions of a
    train_mpn.py network of width `scale_width` (default: `chains`): Xavier-uniform
    embedding and readout weights; MP weights Xavier-uniform times the active_fanin gain
    sqrt(width), so bounded by sqrt(3) at any width; Gaussian biases of standard deviation
    1 / sqrt(width)."""
    width = chains if scale_width is None else scale_width
    embedding = math.sqrt(6.0 / (3 * symbols + width))
    readout = math.sqrt(6.0 / (chains + symbols))
    weight, bias = math.sqrt(3.0), 1 / math.sqrt(width)
    block = {"e": rs.uniform(-embedding, embedding, (chains, 3 * symbols)), "beta": rs.normal(0, bias, chains)}
    for l in range(1, layers + 1):
        block[f"w{l}"] = rs.uniform(-weight, weight, chains)
        block[f"b{l}"] = rs.normal(0, bias, chains)
    block["V"] = rs.uniform(-readout, readout, (symbols, chains))
    return block


def initial_blocks(config):
    """The blocks of a run at step 0, in the order of block_layout. One draw per width
    from RandomState(seed), repeated for every rule, so the rules start from the same
    parameters."""
    rs = np.random.RandomState(config["seed"])
    drawn = [init_block(config["symbols"], chains, rs, scale, config["layers"])
             for chains, scale in map(parse_width, config["widths"])]
    return [block for _ in config["rules"] for block in drawn]


def save_atomic(obj, path):
    scratch = path.with_suffix(".tmp")
    torch.save(obj, scratch)
    os.replace(scratch, path)


def train(config, out, tag, steps, device, log_every=1000, snap_every=0, resume=False):
    """Train the blocks of `config` up to `steps`. The parameters are saved every
    `snap_every` steps (0: never) and at the last step; with `resume`, training continues
    from <tag>_resume.pt."""
    K, delay, order = config["symbols"], config["delay"], names(config["layers"])
    layout = block_layout(config)
    widths = [chains for _, _, chains in layout]
    per_rule = len(config["widths"])
    bounds = np.concatenate([[0], np.cumsum(widths)])
    block_id = torch.as_tensor(np.repeat(np.arange(len(widths)), widths), device=device)
    rule_of_chain = np.repeat([rule for rule, _, _ in layout], widths)
    direct, rflo = (torch.as_tensor(rule_of_chain == rule, device=device) if rule in config["rules"] else None
                    for rule in ("local_direct", "local_diag_rflo"))
    drawn = initial_blocks(config)
    P = {}
    for name in order:
        joined = np.concatenate([block[name] for block in drawn], axis=1 if name == "V" else 0)
        P[name] = torch.as_tensor(joined, dtype=torch.float32, device=device).requires_grad_(True)
    optimizer = torch.optim.Adam([P[name] for name in order], lr=config["lr"])
    # the training batches: a stream of its own, so it does not depend on the widths
    data = np.random.RandomState(config["seed"] + 100003)

    out.mkdir(parents=True, exist_ok=True)
    metrics_path, resume_path = out / f"{tag}_metrics.tsv", out / f"{tag}_resume.pt"
    start, minutes, columns = 0, 0.0, list(COLUMNS)
    if resume:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if with_defaults(state["config"]) != config:
            raise SystemExit(f"{resume_path} holds another setting: {state['config']}")
        with torch.no_grad():
            for name in order:
                P[name].copy_(state["params"][name])
        optimizer.load_state_dict(state["optimizer"])
        data.set_state(state["rng"])
        start, minutes = state["step"], state["minutes"]
        # keep the file's own columns, and drop the rows logged after the state was saved
        # (an interrupted run): they will be written again
        rows = metrics_path.read_text().splitlines()
        columns = rows[0].split("\t")
        metrics_path.write_text("\n".join(
            [rows[0]] + [row for row in rows[1:] if int(row.split("\t")[0]) <= start]) + "\n")
    else:
        (out / f"{tag}.json").write_text(json.dumps(config, indent=2) + "\n")
        metrics_path.write_text("\t".join(columns) + "\n")

    Xv, yv, info = two_hop_generator(config["valid"], K, delay,
                                     rng=np.random.RandomState(VALID_SEED), paired=True)
    Xv, yv = Xv.to(device), yv.to(device)
    two = torch.as_tensor(info["two_hop"], device=device)
    print(f"{tag}: symbols={K} delay={delay} layers={config['layers']} rules={config['rules']} "
          f"widths={config['widths']} chains={int(bounds[-1])} batch={config['batch']} lr={config['lr']} "
          f"p_two_hop={config['p_two_hop']} seed={config['seed']} steps {start}..{steps} "
          f"device={device}", flush=True)
    print(f"per block: accuracy one-hop/two-hop on {len(yv)} held-out trials, then the two-hop "
          f"cross-entropy (uniform guess {math.log(K):.3f})", flush=True)
    print(f"    step    min  {'rule':<15s}  " + "  ".join(f"{label:>17s}" for label in config["widths"]),
          flush=True)

    def block_logits(a):
        return [a[:, bounds[r]:bounds[r + 1]] @ P["V"][:, bounds[r]:bounds[r + 1]].T
                for r in range(len(widths))]

    def evaluate():
        with torch.no_grad():
            parts = [[] for _ in widths]
            for first in range(0, len(yv), EVAL_CHUNK):
                chunk = final_activity(P, Xv[first:first + EVAL_CHUNK])
                for r, logits in enumerate(block_logits(chunk)):
                    parts[r].append(logits)
            e = P["e"].abs()
            rows = []
            for r in range(len(widths)):
                logits = torch.cat(parts[r])
                right = (logits.argmax(-1) == yv).float()
                ce = F.cross_entropy(logits, yv, reduction="none")
                mine = slice(int(bounds[r]), int(bounds[r + 1]))
                rows.append((float(right[~two].mean()), float(right[two].mean()),
                             float(ce[~two].mean()), float(ce[two].mean()),
                             float(e[mine, :K].mean()), float(e[mine, K:2 * K].mean()),
                             float(e[mine, 2 * K:].mean())))
        return rows

    def log(step, minutes):
        rows = evaluate()
        for n, rule in enumerate(config["rules"]):
            lead = f"{step:8d} {minutes:6.1f}" if n == 0 else " " * 15
            print(f"{lead}  {rule:<15s}  " + "  ".join(
                f"{row[0]:.3f}/{row[1]:.3f} {row[3]:5.3f}" for row in rows[n * per_rule:(n + 1) * per_rule]),
                flush=True)
        with open(metrics_path, "a") as handle:
            for r, row in enumerate(rows):
                record = dict(zip(COLUMNS, (step, f"{minutes:.2f}", r, *layout[r],
                                            *(f"{value:.5f}" for value in row))))
                handle.write("\t".join(str(record[column]) for column in columns) + "\n")

    began = time.time() - 60.0 * minutes
    for step in range(start, steps + 1):
        fresh = not (resume and step == start)       # a resumed run has this step on file
        if fresh and step % log_every == 0:
            log(step, (time.time() - began) / 60)
        if fresh and step > 0 and (step == steps or (snap_every and step % snap_every == 0)):
            save_atomic({"config": config, "step": step,
                         "params": {name: P[name].detach().cpu() for name in order}},
                        out / f"{tag}_step{step:07d}.pt")
        if step == steps:
            break
        X, y, _ = two_hop_generator(config["batch"], K, delay, config["p_two_hop"], rng=data)
        y = y.to(device)

        def loss(a):
            return sum(F.cross_entropy(logits, y) for logits in block_logits(a))

        grads = chain_gradients(P, X.to(device), loss, direct, rflo)
        with torch.no_grad():                         # clip every block's gradient on its own
            per_chain = (grads["e"].square().sum(1) + grads["V"].square().sum(0)
                         + sum(grads[name].square() for name in order[1:-1]))
            norm = torch.zeros(len(widths), device=device).index_add_(0, block_id, per_chain).sqrt()
            scale = (CLIP / (norm + 1e-6)).clamp(max=1.0)[block_id]
            for name in order:
                P[name].grad = grads[name] * (scale[:, None] if name == "e" else scale)
        optimizer.step()
        if (step + 1) % RESUME_EVERY == 0 or step + 1 == steps:
            save_atomic({"config": config, "step": step + 1, "minutes": (time.time() - began) / 60,
                         "params": {name: P[name].detach().cpu() for name in order},
                         "optimizer": optimizer.state_dict(), "rng": data.get_state()}, resume_path)
    print(f"done: {tag}", flush=True)


# ── summary of a run ─────────────────────────────────────────────────────────────────
def load_config(out, tag):
    return with_defaults(json.loads((out / f"{tag}.json").read_text()))


def load_run(out, tag):
    """(config, blocks): the setting of a run and, per block, its rule, its width label
    and one array per metric over the logged steps."""
    config = load_config(out, tag)
    lines = (out / f"{tag}_metrics.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    per_block = {}
    for line in lines[1:]:
        row = dict(zip(head, line.split("\t")))
        per_block.setdefault(int(row["block"]), []).append(row)
    blocks = []
    for r in sorted(per_block):
        rows = per_block[r]
        block = {"spec": rows[0]["spec"], "rule": rows[0].get("rule", "bptt")}
        for key in head:
            if key not in ("block", "rule", "spec", "width"):
                block[key] = np.array([float(row[key]) for row in rows])
        blocks.append(block)
    return config, blocks


def stays(steps, ok, run=3):
    """The first logged step from which `ok` holds for `run` logged steps in a row, or
    None."""
    for first in range(len(ok) - run + 1):
        if ok[first:first + run].all():
            return int(steps[first])
    return None


def summary(out, tag, curve=0):
    """Per block: the step from which one-hop accuracy stays >= 0.99 and two-hop accuracy
    stays clear of chance (above 1/K by 5 standard errors of the held-out set), >= 0.5 and
    >= 0.9, each for three logged steps in a row; then means over the last five logged
    steps. `curve` adds two-hop accuracy at that many evenly spaced logged steps."""
    config, blocks = load_run(out, tag)
    K, steps = config["symbols"], blocks[0]["step"]
    chance = 1.0 / K
    clear = chance + 5 * math.sqrt(chance * (1 - chance) / config["valid"])

    def cell(step):
        return f"{step:>10d}" if step is not None else f"{'-':>10s}"

    print(f"\n{tag}: symbols={K}, layers={config['layers']}, logged to step {int(steps[-1])} "
          f"({blocks[0]['minutes'][-1]:.0f} min); chance {chance:.3f}, clear of chance above {clear:.3f}; "
          f"(K-1)^3 = {(K - 1) ** 3}")
    print(f"{'rule':<15s} {'block':>10s} {'1hop>=.99':>10s} {'2hop clear':>10s} {'2hop>=.5':>10s} "
          f"{'2hop>=.9':>10s} | {'1hop':>6s} {'2hop':>6s} {'best2':>6s} {'ce_2hop':>7s} {'|e_A|':>6s} {'|e_B|':>6s}")
    for block in blocks:
        one, two = block["acc_1hop"], block["acc_2hop"]
        print(f"{block['rule']:<15s} {block['spec']:>10s} {cell(stays(steps, one >= 0.99))} "
              f"{cell(stays(steps, two > clear))} {cell(stays(steps, two >= 0.5))} "
              f"{cell(stays(steps, two >= 0.9))} | "
              f"{one[-5:].mean():6.3f} {two[-5:].mean():6.3f} {two.max():6.3f} "
              f"{block['ce_2hop'][-5:].mean():7.3f} {block['eA'][-5:].mean():6.3f} {block['eB'][-5:].mean():6.3f}")
    if curve:
        picked = np.unique(np.linspace(0, len(steps) - 1, curve).round().astype(int))
        for rule in config["rules"]:
            mine = [block for block in blocks if block["rule"] == rule]
            print(f"two-hop accuracy over training, {rule}")
            print(f"{'step':>10s} " + " ".join(f"{block['spec']:>8s}" for block in mine))
            for index in picked:
                print(f"{int(steps[index]):>10d} " + " ".join(f"{block['acc_2hop'][index]:8.3f}" for block in mine))


# ── what the chains of a snapshot are tuned to ───────────────────────────────────────
def block_params(snapshot, r):
    """The float32 parameters of block r of a snapshot."""
    widths = [chains for _, _, chains in block_layout(with_defaults(snapshot["config"]))]
    lo, hi = sum(widths[:r]), sum(widths[:r + 1])
    return {name: (value[:, lo:hi] if name == "V" else value[lo:hi]).float()
            for name, value in snapshot["params"].items()}


def trials(config, n, two_hop, seed):
    """(X, target, cell): n trials of one query kind and, per trial, the index of its
    queried triple (a, b = f(a), c = g(b))."""
    K = config["symbols"]
    X, target, info = two_hop_generator(n, K, config["delay"], 1.0 if two_hop else 0.0,
                                        rng=np.random.RandomState(seed))
    cell = (torch.as_tensor(info["a"]) * K + torch.as_tensor(info["b"])) * K + target
    return X, target, cell


def activity(P, X, config, device, chunk=8192):
    """final_activity on `device`, in chunks of trials, returned on the CPU."""
    P = {name: value.to(device) for name, value in P.items()}
    with torch.no_grad():
        return torch.cat([final_activity(P, X[first:first + chunk].to(device), config["eta"], config["lam"]).cpu()
                          for first in range(0, len(X), chunk)])


def cv_tuning(a2, cell, K, generator):
    """Split every chain's tuning to the queried triple into parts. a2: (trials, chains),
    the top layer's final activity; cell: (trials,) index (a * K + b) * K + c. Returns
    {part: (chains,) variance} over PARTS: the main effects A, B and C, the two-way parts
    AB, AC and BC, the three-way part ABC and the total. Each is the product of two
    estimates, the cell means of two random halves of the trials, so trial-to-trial noise
    averages to zero.

    C, the main effect of the answer, is how much a chain's mean activity differs between
    answers. It is the only part a linear readout can use for the two-hop answer, and it
    is zero for a chain that does not link a -> b -> c. The three-way part is not a
    marker of that link: a response to the query multiplied by a memory of the stored
    (b, c) pairs has a three-way part and no C part."""
    half = torch.rand(len(cell), generator=generator) < 0.5
    tables = []
    for chosen in (half, ~half):
        sums = torch.zeros(K ** 3, a2.shape[1], dtype=torch.float64).index_add_(0, cell[chosen], a2[chosen].double())
        count = torch.bincount(cell[chosen], minlength=K ** 3).clamp(min=1).unsqueeze(1)
        tables.append((sums / count).T.reshape(-1, K, K, K))

    def parts(table):
        d = table - table.mean((1, 2, 3), keepdim=True)
        A, B, C = d.mean((2, 3), keepdim=True), d.mean((1, 3), keepdim=True), d.mean((1, 2), keepdim=True)
        AB = d.mean(3, keepdim=True) - A - B
        AC = d.mean(2, keepdim=True) - A - C
        BC = d.mean(1, keepdim=True) - B - C
        full = torch.ones_like(d)
        out = dict(A=A * full, B=B * full, C=C * full, AB=AB * full, AC=AC * full, BC=BC * full)
        out["ABC"] = d - sum(out.values())
        out["total"] = d
        return out

    first, second = parts(tables[0]), parts(tables[1])
    return {key: (first[key] * second[key]).mean((1, 2, 3)) for key in PARTS}


def tuning(out, tag, blocks, steps, n_trials, device):
    """Per block and snapshot: two-hop accuracy on a fixed sample of two-hop trials, the
    answer part and the three-way part of the chains' tuning (summed over chains, and the
    number of chains above 1e-4 and 1e-3), the total, and the mean |embedding weight| on
    the A symbols."""
    config = load_config(out, tag)
    K, layout = config["symbols"], block_layout(config)
    if not steps:
        steps = sorted(int(path.stem.rsplit("step", 1)[1]) for path in out.glob(f"{tag}_step*.pt"))
    X, target, cell = trials(config, n_trials, True, seed=77)
    print(f"{tag}: symbols={K}, {n_trials} two-hop trials, about {n_trials // K ** 3} per queried "
          f"triple; chance {1 / K:.3f}")
    for r in (range(len(layout)) if blocks is None else blocks):
        print(f"block {r}: {layout[r][0]}, width {layout[r][1]}")
        print(f"{'step':>8s} {'two-hop':>8s} {'answer chains':>14s} {'answer var':>11s} {'3-way chains':>13s} "
              f"{'3-way var':>10s} {'total var':>10s} {'|e_A|':>6s}")
        for step in steps:
            P = block_params(torch.load(out / f"{tag}_step{step:07d}.pt", weights_only=False), r)
            a2 = activity(P, X, config, device)
            accuracy = float(((a2 @ P["V"].T).argmax(-1) == target).float().mean())
            v = cv_tuning(a2, cell, K, torch.Generator().manual_seed(5))
            chains = len(v["C"])
            print(f"{step:>8d} {accuracy:>8.3f} {int((v['C'] > 1e-4).sum()):>7d} of {chains:<4d} "
                  f"{float(v['C'].sum()):>10.4f} {int((v['ABC'] > 1e-3).sum()):>6d} of {chains:<4d} "
                  f"{float(v['ABC'].sum()):>9.4f} {float(v['total'].sum()):>10.4f} "
                  f"{float(P['e'][:, :K].abs().mean()):>6.3f}", flush=True)


def rank_correlation(a, b):
    ranks = [torch.argsort(torch.argsort(value)).double() for value in (a, b)]
    ra, rb = (rank - rank.mean() for rank in ranks)
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


def readout(out, tag, r, step, n_trials, device, draws=20):
    """One block of one snapshot: the parts of the chains' tuning; accuracy when chains
    are taken out of the readout (those with the largest answer part, or drawn at random,
    mean of `draws`) or when only the largest are kept; and whether the chains that carry
    the answer could be told apart by the size of their initial parameters."""
    snapshot = torch.load(out / f"{tag}_step{step:07d}.pt", weights_only=False)
    config = with_defaults(snapshot["config"])
    K, (rule, label, _) = config["symbols"], block_layout(config)[r]
    P = block_params(snapshot, r)
    P0 = {name: torch.as_tensor(value, dtype=torch.float32) for name, value in initial_blocks(config)[r].items()}
    N = P["w1"].numel()

    X2, target2, cell = trials(config, n_trials, True, seed=77)
    X1, target1, _ = trials(config, n_trials // 4, False, seed=78)
    two, one = activity(P, X2, config, device), activity(P, X1, config, device)
    v = cv_tuning(two, cell, K, torch.Generator().manual_seed(5))

    def accuracies(keep):
        """two-hop/one-hop accuracy when only the chains in the mask `keep` reach the readout."""
        return [float((((a2 * keep) @ P["V"].T).argmax(-1) == target).float().mean())
                for a2, target in ((two, target2), (one, target1))]

    def show(pair):
        return f"{pair[0]:.3f}/{pair[1]:.3f}"

    everyone = torch.ones(N, dtype=torch.bool)
    total = float(v["total"].sum())
    print(f"{tag} block {r} ({rule}, width {label}), step {step}: symbols={K}, chance {1 / K:.3f}; "
          f"all {N} chains in the readout: two-hop/one-hop {show(accuracies(everyone))}")
    print("variance of the final activity across queried triples, summed over chains; share of the total")
    print("   " + "   ".join(f"{key} {float(v[key].sum()):.4f} ({float(v[key].sum()) / total:.1%})" for key in PARTS[:-1])
          + f"   total {total:.4f}")
    print(f"chains with an answer part (C) above 1e-4: {int((v['C'] > 1e-4).sum())} of {N}")

    order = torch.argsort(v["C"], descending=True)
    generator = torch.Generator().manual_seed(11)
    print("accuracy as two-hop/one-hop when n chains are taken out of the readout, or only n are kept")
    print(f"{'n':>6s} {'out: largest answer part':>25s} {'out: random':>13s} {'only: largest answer part':>26s}")
    for n in (m for m in (8, 16, 32, 64, 128, 256, 512, 1024, 2048) if m < N):
        top = torch.zeros(N, dtype=torch.bool)
        top[order[:n]] = True
        random = []
        for _ in range(draws):
            keep = everyone.clone()
            keep[torch.randperm(N, generator=generator)[:n]] = False
            random.append(accuracies(keep))
        print(f"{n:>6d} {show(accuracies(~top)):>25s} {show(np.mean(random, axis=0)):>13s} {show(accuracies(top)):>26s}")

    layers = range(1, config["layers"] + 1)

    def sizes(Q):
        e = Q["e"]
        return {**{f"|w{l}|": Q[f"w{l}"].abs() for l in layers},
                "|e_A|": e[:, :K].norm(dim=1), "|e_B|": e[:, K:2 * K].norm(dim=1), "|e_C|": e[:, 2 * K:].norm(dim=1),
                "|beta|": Q["beta"].abs(), **{f"|b{l}|": Q[f"b{l}"].abs() for l in layers}}

    before, now = sizes(P0), sizes(P)
    answer = v["C"].float()
    print("rank correlation across chains of the answer part with the size of each parameter "
          f"(w1 at step 0 against w1 now: {rank_correlation(P0['w1'], P['w1']):.3f})")
    print(f"{'':>8s} {'at step 0':>10s} {'now':>7s}")
    for name in before:
        print(f"{name:>8s} {rank_correlation(answer, before[name]):>10.3f} {rank_correlation(answer, now[name]):>7.3f}")
    print("share of the summed answer part in each quarter of the chains, by size at step 0 (smallest first)")
    for name in (f"|w{l}|" for l in layers):
        quarter = torch.bucketize(before[name], torch.quantile(before[name], torch.tensor([0.25, 0.5, 0.75])))
        print(f"{name:>8s}  " + "  ".join(f"{float(v['C'][quarter == q].sum() / v['C'].sum()):.3f}" for q in range(4)))


# ── command line ─────────────────────────────────────────────────────────────────────
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text, outputs=True, device=True):
        sub = commands.add_parser(name, help=text, description=text, allow_abbrev=False)
        if outputs:
            sub.add_argument("--output-dir", type=Path, default=HERE / NAME)
        if device:
            sub.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        return sub

    def positive(text):
        value = int(text)
        if value < 1:
            raise argparse.ArgumentTypeError("needs at least one MP layer")
        return value

    sub = command("check", "compare the chain model with a network on one batch (float64, CPU)",
                  outputs=False, device=False)
    sub.add_argument("--symbols", type=int, default=8, help="symbols per set, K (default 8)")
    sub.add_argument("--width", type=int, default=256, help="width of the network to build (default 256)")
    sub.add_argument("--layers", type=positive, default=2, help="MP layers of the network to build (default 2)")
    sub.add_argument("--delay", type=int, default=15, help="blank steps before the query (default 15)")
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--batch-size", type=int, default=32)
    sub.add_argument("--checkpoint", type=Path, default=None,
                     help="a network train_mpn.py saved, instead of building one "
                          "(checkpoints/<run>/seed<seed>/bptt.pt); --symbols, --width and --layers "
                          "are then its own")

    sub = command("train", "train several blocks of chains on two-hop recall")
    sub.add_argument("--symbols", type=int, default=8, help="symbols per set, K (default 8)")
    sub.add_argument("--delay", type=int, default=15, help="blank steps before the query (default 15)")
    sub.add_argument("--widths", nargs="+", default=["256"], metavar="WIDTH",
                     help="one block per entry and rule: a number of chains, or <chains>c<width> for "
                          "the initial scales of another width (default: 256)")
    sub.add_argument("--layers", type=positive, default=2,
                     help="MP layers, the synapses in series on every chain (default 2)")
    sub.add_argument("--rules", nargs="+", default=["bptt"], choices=RULES,
                     help="the rules to train, each on its own copy of every block (default: bptt)")
    sub.add_argument("--steps", type=int, default=30000)
    sub.add_argument("--batch-size", type=int, default=128)
    sub.add_argument("--lr", type=float, default=1e-3)
    sub.add_argument("--p-two-hop", type=float, default=0.5, help="share of two-hop trials in a batch")
    sub.add_argument("--seed", type=int, default=0, help="of the initial parameters and the batches")
    sub.add_argument("--valid", type=int, default=4096,
                     help="held-out histories, each asked both ways (default 4096)")
    sub.add_argument("--log-every", type=int, default=1000)
    sub.add_argument("--snap-every", type=int, default=0,
                     help="save the parameters every this many steps (default: only at the end)")
    sub.add_argument("--resume", action="store_true",
                     help="continue the run of this --tag from its saved state, up to --steps")
    sub.add_argument("--tag", default=None, help="name of the run's files (default: K<symbols>)")

    sub = command("summary", "when each block of a run reached one-hop and two-hop accuracy", device=False)
    sub.add_argument("tags", nargs="+", metavar="TAG")
    sub.add_argument("--curve", type=int, default=0, metavar="N",
                     help="also print two-hop accuracy at N evenly spaced logged steps")

    sub = command("tuning", "the chains' tuning to the answer over a run's snapshots")
    sub.add_argument("tag")
    sub.add_argument("--blocks", type=int, nargs="+", default=None, help="block indices (default: all)")
    sub.add_argument("--steps", type=int, nargs="+", default=None, help="snapshot steps (default: all)")
    sub.add_argument("--trials", type=int, default=80000, help="two-hop trials to evaluate (default 80000)")

    sub = command("readout", "where one block of one snapshot holds the answer")
    sub.add_argument("tag")
    sub.add_argument("--block", type=int, required=True)
    sub.add_argument("--step", type=int, required=True)
    sub.add_argument("--trials", type=int, default=80000, help="two-hop trials to evaluate (default 80000)")

    args = parser.parse_args(argv)
    if args.command == "check":
        if args.checkpoint is None:
            network = reference_network(args.symbols, args.width, args.delay, args.seed, args.batch_size,
                                        args.layers)
            print(f"twohop_K{args.symbols}_d{args.delay}, layers={args.layers}, width {args.width}, "
                  f"seed {args.seed}: the network train_mpn.py builds, at its initial weights; "
                  f"{args.batch_size} trials")
        else:
            network = saved_network(args.checkpoint, args.delay, args.seed, args.batch_size)
            print(f"{args.checkpoint}: twohop_K{network[0].n_output}_d{args.delay}, "
                  f"layers={len(network[0].mp_layers)}, {args.batch_size} trials")
        if not has_reference_rules(network[0]):
            print("  this network's local rules are not the ones of REFERENCE: BPTT only")
        try:
            gaps = check(*network)
        except ValueError as error:           # not a network the chain model describes
            raise SystemExit(str(error))
        for name, gap in gaps.items():
            print(f"  {name:<44s} largest difference {gap:.1e}")
        if max(gaps.values()) > TOLERANCE:
            raise SystemExit(f"the chain model does not reproduce this network (tolerance {TOLERANCE:g})")
    elif args.command == "train":
        tag = args.tag or f"K{args.symbols}"
        if len(set(args.rules)) != len(args.rules):
            raise SystemExit("--rules names a rule twice")
        config = dict(symbols=args.symbols, delay=args.delay, widths=[str(width) for width in args.widths],
                      layers=args.layers, rules=list(args.rules), seed=args.seed, batch=args.batch_size,
                      lr=args.lr, p_two_hop=args.p_two_hop, valid=args.valid, eta=ETA, lam=LAM)
        on_file = sorted(path.name for path in args.output_dir.glob(f"{tag}[._]*"))
        if on_file and not args.resume:       # a second run would mix its files with these
            raise SystemExit(f"{args.output_dir} already holds a run tagged {tag} ({on_file[0]}, ...): "
                             "continue it with --resume or choose another --tag")
        with tee_output(NAME, log_dir=args.output_dir):
            rename_active_log(tag)
            train(config, args.output_dir, tag, args.steps, torch.device(args.device),
                  args.log_every, args.snap_every, args.resume)
    elif args.command == "summary":
        for tag in args.tags:
            summary(args.output_dir, tag, args.curve)
    elif args.command == "tuning":
        with tee_output(f"{args.tag}_tuning", log_dir=args.output_dir):
            tuning(args.output_dir, args.tag, args.blocks, args.steps, args.trials, torch.device(args.device))
    else:
        with tee_output(f"{args.tag}_readout", log_dir=args.output_dir):
            readout(args.output_dir, args.tag, args.block, args.step, args.trials, torch.device(args.device))


if __name__ == "__main__":
    main()
