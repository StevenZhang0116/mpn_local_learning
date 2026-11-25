"""Per-neuron top-1 routing: forward, local traces and spatial credit."""
import unittest

import torch

import _bootstrap
import mpn
import train_mpn
from test_mp_input_norm import build_deep, build_single, make_data, mp_keys


class TestRowTop1(unittest.TestCase):
    def test_signed_winners_are_fixed_per_row_and_survive_reload(self):
        net = build_single(3, 3, 2, norm='rms', routing='row_top1_abs')
        gains = net.mp_layer.routing_gain
        self.assertTrue(((gains >= .5) & (gains < 1.5)).all())
        self.assertIn('mp_layer.routing_gain', dict(net.named_buffers()))
        gains.copy_(torch.tensor([[1.4, .6, .6], [.6, 1.4, .6], [1., 1., 1.]]))
        x = torch.tensor([[-1., 1., .5], [0., 0., 0.]], dtype=torch.double, requires_grad=True)
        selected, ctx = net._prepare_mp_input(x, 0)
        self.assertEqual(ctx.winners.squeeze(-1).tolist(), [[0, 1, 0], [0, 0, 0]])
        norm = x / (x.square().mean(-1, keepdim=True) + net.mp_input_norm_eps).sqrt()
        mask = torch.nn.functional.one_hot(torch.tensor([[0, 1, 0], [0, 0, 0]]), 3)
        expected = norm[:, None] * mask
        torch.testing.assert_close(selected, expected)
        upstream = torch.arange(18, dtype=x.dtype).reshape_as(expected)
        grad, = torch.autograd.grad(expected, x, upstream)
        torch.testing.assert_close(net._mp_input_backward(upstream, ctx), grad)
        loaded = build_single(3, 3, 2, routing='row_top1_abs', seed=9)
        loaded.load_state_dict(net.state_dict(), strict=True)
        torch.testing.assert_close(loaded._prepare_mp_input(x, 0)[0], expected)

    def test_independent_read_write_and_gradient_reference(self):
        net = build_single(4, 5, 2, norm='none', routing='row_top1_abs')
        x, y, mask = make_data(4, 8, 4, 2)
        layer = net.mp_layer
        state = torch.zeros(len(x), 5, 4, dtype=x.dtype)
        outputs = []
        for sample in x.unbind(1):
            # Compute each row separately, selecting only from this sample and
            # this row's frozen preferences. Read the old state before writing.
            activations, writes = [], []
            for i in range(layer.n_output):
                j = (sample.abs() * layer.routing_gain[i]).argmax(-1)
                route = torch.nn.functional.one_hot(j, layer.n_input) * sample
                h = torch.tanh((layer.W[i] * (1 + state[:, i]) * route).sum(-1) + layer.b[i])
                activations.append(h)
                writes.append(h[:, None] * route)
            state = layer.lam * state + layer.eta * torch.stack(writes, 1)
            outputs.append(torch.stack(activations, 1) @ net.W_output.T + net.b_output)
        expected = torch.stack(outputs, 1)
        loss = mpn.masked_mse_loss_only(expected, y, mask)
        params = net._trainable_params()
        grad = torch.autograd.grad(loss, tuple(params.values()))
        for method in (net.bptt_gradients, net.local_gradients, net.local_diag_rflo_gradients):
            result = method(x, y, mask)
            torch.testing.assert_close(result['outputs'], expected)
            torch.testing.assert_close(layer.M, state)
            for key, value in zip(params, grad):
                torch.testing.assert_close(result[key], value, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(train_mpn.forward_outputs(net, x), expected)

    def test_deep_credit_and_all_ones_control(self):
        x, y, mask = make_data(5, 7, 4, 2)
        for cross in (0, 1):
            net = build_deep([4, 4, 4, 2], cross=cross, residual=True, routing='row_top1_abs')
            row = net.local_gradients(x, y, mask)
            diag = net.local_diag_rflo_gradients(x, y, mask)
            for key in mp_keys(net):
                torch.testing.assert_close(diag[key], row[key], rtol=1e-10, atol=1e-12)
            for layer in net.mp_layers:
                torch.testing.assert_close(layer.P, torch.diag_embed(layer.P.diagonal(dim1=-2, dim2=-1)))
            # At T=2 the one-hop correction includes all MP-weight temporal paths.
            if cross:
                short = [v[:, :2] for v in (x, y, mask)]
                ref = net.bptt_gradients(*short)
                diag = net.local_diag_rflo_gradients(*short)
                for key in mp_keys(net):
                    torch.testing.assert_close(diag[key], ref[key], rtol=1e-10, atol=1e-12)
            for layer in net.mp_layers:
                layer.routing_gain.fill_(1.)
            for method in (net.bptt_gradients, net.local_direct_gradients, net.local_diag_rflo_gradients):
                net.mp_input_routing = 'row_top1_abs'
                actual = method(x, y, mask)
                net.mp_input_routing = 'top1_abs'
                ref = method(x, y, mask)
                for key in ref:
                    torch.testing.assert_close(actual[key], ref[key], rtol=1e-10, atol=1e-12)

    def test_layerwise_feedback_masks_rows_before_summing(self):
        net = build_deep([4, 5, 5, 2], norm='rms', residual=True, feedback='layerwise_fa',
                         routing='row_top1_abs')
        x, _, _ = make_data(3, 1, 4, 2)
        net.reset_state(B=len(x))
        out, h, _, phi, _, _, norm = net._forward_local_stack(
            x[:, 0], return_blocks=True, return_norm=True)
        error = torch.ones_like(out)
        actual = net._same_time_boundary_signals(error, phi, True, norm=norm)
        signal = error @ net.B_feedback
        for n in reversed(range(len(net.mp_layers))):
            stream = h[n].detach().requires_grad_()
            routed, _ = net._prepare_mp_input(stream, n)
            feedback = getattr(net, net._B_inter_names[n])
            surrogate = (routed * feedback).sum(-1)
            delta = net._branch_scales[n] * signal * phi[n].detach()
            branch, = torch.autograd.grad(surrogate, stream, delta)
            signal = branch + signal if net._residual_at[n] else branch
            torch.testing.assert_close(actual[n], signal)

    def test_embedding_trace_with_row_winners(self):
        net = build_deep([4, 5, 2], norm='none', input_mode='diag_mtrace', residual=True,
                         routing='row_top1_abs')
        x, y, mask = make_data(5, 7, 4, 2)
        diag = net.local_diag_rflo_gradients(x, y, mask)
        ref = net.bptt_gradients(x, y, mask)
        for key in ('W_in', 'b_in'):
            torch.testing.assert_close(diag[key], ref[key], rtol=1e-10, atol=1e-12)
