"""Fixed per-row MP routing, plastic state and local credit."""
import unittest

import torch

import _bootstrap
import mpn
import train_mpn
from test_mp_input_norm import build_deep, build_single, make_data, mp_keys


class TestFixedRandomTop1(unittest.TestCase):
    def test_each_layer_draws_its_own_seeded_permutation(self):
        def maps(seed):
            net = build_deep([4, 16, 16, 2], seed=seed, routing='fixed_random_top1')
            return [layer.routing_index.tolist() for layer in net.mp_layers]

        first = maps(7)
        self.assertEqual(first, maps(7))
        self.assertNotEqual(first, maps(8))
        self.assertNotEqual(first[0], first[1])
        for index in first:
            self.assertEqual(sorted(index), list(range(16)))

    def test_balanced_assignment_persists_across_batches_updates_and_reload(self):
        for pre, post in ((7, 7), (7, 3), (3, 8), (1, 4)):
            with self.subTest(pre=pre, post=post):
                net = build_single(pre, post, 2, norm='none', routing='fixed_random_top1')
                index = net.mp_layer.routing_index.clone()
                counts = index.bincount(minlength=pre)
                self.assertEqual(len(index), post)
                self.assertLessEqual((counts.max() - counts.min()).item(), 1)
                self.assertIn('mp_layer.routing_index', dict(net.named_buffers()))
                mask = torch.nn.functional.one_hot(index, pre)
                for batch in (3, 2):
                    x, y, m = make_data(batch, 4, pre, 2, seed=batch)
                    routed, _ = net._prepare_mp_input(x, 0)
                    expected = x.unsqueeze(-2) * mask
                    torch.testing.assert_close(routed, expected)
                    for t in range(x.size(1)):
                        step, _ = net._prepare_mp_input(x[:, t], 0, seq_idx=t)
                        torch.testing.assert_close(step, expected[:, t])
                    grads = net.local_diag_rflo_gradients(x, y, m)
                    with torch.no_grad():
                        net.mp_layer.W.add_(grads['W'], alpha=-0.01)
                restored = build_single(pre, post, 2, norm='none', seed=13, routing='fixed_random_top1')
                restored.load_state_dict(net.state_dict(), strict=True)
                restored.eval()
                torch.testing.assert_close(restored.mp_layer.routing_index, index)
                torch.testing.assert_close(restored._prepare_mp_input(x, 0)[0], expected)
                torch.testing.assert_close(train_mpn.forward_outputs(restored, x),
                                           train_mpn.forward_outputs(net, x))

    def test_single_layer_matches_one_scalar_plastic_synapse_per_row(self):
        net = build_single(4, 6, 2, norm='none', routing='fixed_random_top1')
        x, y, mask = make_data(3, 6, 4, 2)
        layer = net.mp_layer
        index = layer.routing_index
        weights = layer.W[torch.arange(layer.n_output), index]
        state = x.new_zeros(len(x), layer.n_output)
        outputs = []
        for step in x.unbind(1):
            selected = step[:, index]
            h = torch.tanh(weights * (1 + state) * selected + layer.b)
            outputs.append(h @ net.W_output.T + net.b_output)
            state = layer.lam * state + layer.eta * h * selected
        expected = torch.stack(outputs, 1)
        full_state = state.unsqueeze(-1) * torch.nn.functional.one_hot(index, layer.n_input)
        params = net._trainable_params()
        loss = mpn.masked_mse_loss_only(expected, y, mask)
        grads = torch.autograd.grad(loss, tuple(params.values()))
        for method in (net.bptt_gradients, net.local_gradients, net.local_diag_rflo_gradients):
            actual = method(x, y, mask)
            torch.testing.assert_close(actual['outputs'], expected)
            torch.testing.assert_close(layer.M, full_state)
            for key, grad in zip(params, grads):
                torch.testing.assert_close(actual[key], grad, rtol=1e-10, atol=1e-12)

    def test_deep_rms_and_cross_layer_credit(self):
        data = make_data(3, 5, 4, 2)
        for cross in (0, 1):
            net = build_deep([4, 5, 7, 2], norm='rms', cross=cross, routing='fixed_random_top1')
            row = net.local_gradients(*data)
            diag = net.local_diag_rflo_gradients(*data)
            for key in mp_keys(net):
                torch.testing.assert_close(diag[key], row[key], rtol=1e-10, atol=1e-12)
            # One supervised step (or two with one cross-layer correction)
            # also gives an independent BPTT reference for the spatial mask.
            short = tuple(v[:, :1 + cross] for v in data)
            ref = net.bptt_gradients(*short)
            diag = net.local_diag_rflo_gradients(*short)
            for key in mp_keys(net):
                torch.testing.assert_close(diag[key], ref[key], rtol=1e-10, atol=1e-12)
