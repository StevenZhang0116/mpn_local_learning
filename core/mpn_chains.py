"""The deep MPN under `fixed_random_top1` routing, computed one synapse per unit.

With --mp-input-routing fixed_random_top1 every MP unit reads one fixed unit of the layer
below, so of a layer's (batch, post, pre) memory only one entry per post unit is ever used.
The functions here run the same recursion on (batch, units) tensors:

    a_0(t) = the embedding's activity
    a_l(t) = act(w_l (1 + m_l(t-1)) a_{l-1}(t)[route_l] + b_l)
    m_l(t) = bound(lam m_l(t-1) + eta a_l(t) a_{l-1}(t)[route_l])          m_l starts at 0

with w_l the weight of each unit's one synapse and route_l the unit it reads. With equal
widths route_l is a permutation and the units form independent chains, which is where the
name comes from; the computation only needs one input per unit.

ChainMultiPlasticNet is a DeepMultiPlasticNet that steps this way. Its parameters, their
initial values and its state_dict are the standard class's, so either class loads the
other's checkpoint and train_mpn.py --mp-chains trains the same model. BPTT is the standard
class's own code, run on the compact steps. The local rules are taken by automatic
differentiation instead of forward traces: under this routing every one of them is the
gradient of the outputs recomputed from one layer's activity with the memories above that
layer held fixed (see ChainMultiPlasticNet._local_sequence_gradients).

scripts/analysis/top1_chains.py runs the same three functions on many widths at once.
"""
from typing import Callable, NamedTuple, Sequence

import torch
import torch.nn.functional as F

import mpn


class Chains(NamedTuple):
    """An embedding followed by layers whose units read one unit each. One entry per layer."""
    weights: Sequence      # (units,) the weight of each unit's one synapse
    biases: Sequence       # (units,)
    routes: Sequence       # (units,) which unit of the layer below each unit reads; None: the same position
    eta: Sequence          # write rate
    lam: Sequence          # memory decay
    write: Sequence        # raw memory -> stored memory (the bound)
    additive: Sequence     # the synapse is w + m instead of w (1 + m)
    act: Callable          # the units' activation


def _reads(chains, layer, below):
    route = chains.routes[layer]
    return below if route is None else below[..., route]


def _unit(chains, layer, pre, memory):
    weight = chains.weights[layer]
    synapse = weight + memory if chains.additive[layer] else weight * (1 + memory)
    return chains.act(synapse * pre + chains.biases[layer])


def chain_step(chains, x, memories):
    """One time step from the embedding's activity x (batch, units): every layer's activity,
    read through the memories the previous step left, and the memories after this step's
    write. Activities are [x, layer 1, ..., top layer]. All layers are stepped before any
    write is formed: the order fixes how autograd sums a unit's gradients, and with it the
    last digits of a run (the stored runs of scripts/analysis/top1_chains.py repeat
    exactly)."""
    acts, pres = [x], []
    for layer, memory in enumerate(memories):
        pres.append(_reads(chains, layer, acts[-1]))
        acts.append(_unit(chains, layer, pres[-1], memory))
    written = [chains.write[layer](
        chains.lam[layer] * memory + chains.eta[layer] * acts[layer + 1] * pres[layer])
        for layer, memory in enumerate(memories)]
    return acts, written


def unroll(chains, xs, memories):
    """A trial from the embedding's activity xs (batch, time, units), starting at `memories`.
    Yields (activities, memories that step read) step by step, so a caller that wants the
    last step alone holds one step at a time."""
    for t in range(xs.shape[1]):
        acts, written = chain_step(chains, xs[:, t], memories)
        yield acts, memories
        memories = written


def replay(chains, h, level, memories):
    """The top layer's activity recomputed from h, the activity at `level` (0: the embedding,
    l: MP layer l), through the layers above with their memories held fixed. h and the
    memories share their leading axes, so a whole trial (batch, time, units) is one call."""
    for layer in range(level, len(chains.weights)):
        h = _unit(chains, layer, _reads(chains, layer, h), memories[layer].detach())
    return h


def blockers(*, net="dmpn", routing, residual, input_norm, feedback, learning_signal,
             cross_layer_steps, rflo_trace_rho):
    """What a configuration lacks for the chain computation, in train_mpn.py's options. Empty
    when it can run. Shared by the command line and the network's constructor."""
    exact_signal = mpn.canonical_feedback_mode(feedback) == "exact_spatial" and learning_signal == "global"
    checks = ((net == "dmpn", "--net dmpn"),
              (routing == "fixed_random_top1", "--mp-input-routing fixed_random_top1"),
              (not residual, "--no-residual"),
              (input_norm == "none", "--mp-input-norm none"),
              (exact_signal, "--learning-signal exact_spatial"),
              (cross_layer_steps == 0, "--cross-layer-steps 0"),
              (rflo_trace_rho is None, "no --rflo-trace-rho"))
    return [needed for met, needed in checks if not met]


def hard_bound(lower, upper):
    """Clip the raw memory. torch.clamp has slope one at either endpoint, the convention
    MultiPlasticLayer._apply_modulation_bounds spells out with comparisons."""
    return lambda raw: torch.clamp(raw, lower, upper)


def _bound(layer):
    """A standard layer's map from the raw memory to the stored one, on any shape."""
    if layer.m_act == "scaled_tanh":
        scale = layer.m_scale
        return lambda raw: scale * torch.tanh(raw / scale)
    if not layer.modulation_bounds:
        return lambda raw: raw
    return hard_bound(*map(float, layer.M_bound_vals))


def _keys(layer):
    """The names _trainable_params gives MP layer `layer` (0-based)."""
    suffix = "" if layer == 0 else str(layer)
    return f"W{suffix}", f"b{suffix}"


class ChainMultiPlasticNet(mpn.DeepMultiPlasticNet):
    """DeepMultiPlasticNet under fixed_random_top1 with (batch, units) memories. Steps through
    reset_state and network_step only; to inspect a step (forward, track_states, a layer's M)
    load the same state_dict into a DeepMultiPlasticNet."""

    def __init__(self, net_params, verbose=False):
        super().__init__(net_params, verbose=verbose)
        layers = self.mp_layers
        missing = blockers(routing=self.mp_input_routing, residual=self.mp_residual,
                           input_norm=self.mp_input_norm, feedback=self.feedback_mode,
                           learning_signal=self.learning_signal,
                           cross_layer_steps=self.cross_layer_steps,
                           rflo_trace_rho=next((layer.rflo_trace_rho for layer in layers
                                                if layer.rflo_trace_rho is not None), None))
        model = ((self.input_layer_active, "an input embedding"),
                 (all(layer.m_update_type == "hebb_assoc" for layer in layers), "the hebb_assoc write"),
                 (all(layer.m_act in ("linear", "scaled_tanh") for layer in layers),
                  "a linear or scaled_tanh memory"),
                 (all(layer.eta_type == layer.lam_type == "scalar" for layer in layers),
                  "one eta and one lam per layer"))
        missing += [needed for met, needed in model if not met]
        if missing:
            raise ValueError("the chain computation requires " + ", ".join(missing))

    def _trial(self, B):
        """The chains at the current weights and their memories at the start of a trial."""
        weights, routes, memories = [], [], []
        for layer in self.mp_layers:
            route = layer.routing_index
            rows = torch.arange(layer.n_output, device=route.device)
            weights.append(layer.W[rows, route])
            routes.append(route)
            memories.append(layer.M_init[rows, route].expand(B, -1))
        layers = self.mp_layers
        return Chains(weights, [layer.b for layer in layers], routes,
                      [layer.eta for layer in layers], [layer.lam for layer in layers],
                      [_bound(layer) for layer in layers],
                      [layer.mp_type == "add" for layer in layers], self.act_fn), memories

    def reset_state(self, B=1):
        """Start a trial: read each unit's one weight and set the memories, (B, units) a layer."""
        self._chains, self._memories = self._trial(B)

    def network_step(self, current_input, run_mode='minimal', verbose=False, seq_idx=None):
        """One time step and its write, as DeepMultiPlasticNet.network_step returns it."""
        if run_mode != 'minimal':
            raise NotImplementedError(
                f"ChainMultiPlasticNet has no run_mode {run_mode!r}; to inspect a step, load "
                "the state_dict into a DeepMultiPlasticNet (train_mpn.load_net(path, chains=False))")
        x = self.act_fn(self.W_initial_linear(current_input))
        acts, self._memories = chain_step(self._chains, x, self._memories)
        return F.linear(acts[-1], self.W_output, self.b_output), acts, None

    def forward(self, inputs, run_mode='minimal', verbose=False, *, seq_idx=None):
        raise NotImplementedError(
            "ChainMultiPlasticNet steps through reset_state and network_step; for forward, load "
            "the state_dict into a DeepMultiPlasticNet (train_mpn.load_net(path, chains=False))")

    _forward_stack = forward

    def _grads_for_rule(self, rule, inputs, labels, masks, **kwargs):
        """As the standard class, except that a local rule under input_mode 'exact' takes the
        embedding's BPTT gradient from its own unroll (the standard class runs a BPTT pass
        for it in _apply_input_mode)."""
        if rule != 'bptt' and self.input_mode == 'exact':
            kwargs = dict(kwargs, exact_embedding=True)
        return super()._grads_for_rule(rule, inputs, labels, masks, **kwargs)

    def _apply_input_mode(self, grads, inputs, labels, masks, **kwargs):
        if self.learning_rule != 'bptt' and self.input_mode == 'exact':
            return grads                   # already exact, see _grads_for_rule
        return super()._apply_input_mode(grads, inputs, labels, masks, **kwargs)

    def _local_sequence_gradients(self, inputs, labels, masks, mode,
                                  loss_and_grad=mpn.masked_mse_loss_and_output_grad,
                                  update_masks=None, return_outputs=True, use_local_heads=True,
                                  exact_embedding=False):
        """The local rules of DeepMultiPlasticNet._local_sequence_gradients, by automatic
        differentiation. With one synapse per unit a layer's row-local and diagonal traces
        are the same thing, the derivative of its activity through its own memory, so every
        parameter's local gradient is the gradient of the outputs recomputed from the
        activity at one level with the memories above that level held fixed:

            readout                       the top layer's activity: the outputs themselves
            MP layer l, exact and diag    its own activity, which carries its history
            MP layer l, direct            the embedding's: no memory is differentiated
            a bias with the direct factor the embedding's
            embedding, three_factor       its own
            embedding, diag_mtrace        MP layer 1's, with what the embedding wrote there
            embedding, exact_embedding    the top layer's: nothing is held fixed (BPTT)
        """
        if update_masks is not None:
            raise NotImplementedError("ChainMultiPlasticNet does not take update_masks")
        rule = {'exact': 'local_exact_rowlocal', 'diag': 'local_diag_rflo',
                'direct': 'local_direct'}[mode]
        depth = len(self.mp_layers)
        level = {'W_output': depth, 'b_output': depth}
        for n, layer in enumerate(self.mp_layers):
            own = 0 if mode == 'direct' else n + 1
            exact_bias = mpn.resolve_local_bias_mode(layer.local_bias_mode, rule) == 'exact'
            level.update(zip(_keys(n), (own, own if exact_bias else 0)))
        level['W_in'] = level['b_in'] = depth if exact_embedding else int(
            mpn.resolve_input_mode(self.input_mode, rule) == 'diag_mtrace')
        params = self._trainable_params()

        with torch.enable_grad():
            inputs = self._standardize_input(inputs)
            chains, memories = self._trial(inputs.shape[0])
            steps = list(unroll(chains, self.act_fn(self.W_initial_linear(inputs)), memories))
            read = [torch.stack([memory[n] for _, memory in steps], dim=1) for n in range(depth)]

            def outputs(start):
                h = torch.stack([acts[start] for acts, _ in steps], dim=1)
                return F.linear(replay(chains, h, start, read), self.W_output, self.b_output)

            result = outputs(depth)
            loss, signal = loss_and_grad(result.detach(), labels, masks)
            grads = {}
            for start in sorted(set(level[name] for name in params)):
                names = [name for name in params if level[name] == start]
                out = result if start == depth else outputs(start)
                grads.update(zip(names, torch.autograd.grad(
                    (signal * out).sum(), [params[name] for name in names], retain_graph=True)))
        grads = {name: grads[name].detach() for name in params}
        grads['loss'] = loss.detach()
        grads['outputs'] = result.detach() if return_outputs else None
        return grads
