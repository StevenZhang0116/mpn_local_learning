"""Grouped top-1 routing must isolate each MP row in both the forward and the traces."""
import contextlib
import io
import unittest

import numpy as np
import torch

import _bootstrap
import mpn
import train_mpn
from test_mp_input_norm import _ml_params, make_data, mp_keys, rel
from test_mp_input_routing import script_rule_gradients


def make_net(arch, routing, *, single=False, norm='none', cross=0, residual=False,
             mp_type='mult', embed=False, input_mode='match', feedback='exact_spatial'):
    ml = dict(_ml_params(), mp_type=mp_type)
    cfg = dict(n_neurons=arch, activation='tanh', output_bias=True, output_matrix='',
               loss_type='MSE', dt=40, ml_params=ml, feedback_mode=feedback,
               mp_input_routing=routing, mp_input_norm=norm, mp_residual=residual,
               cross_layer_steps=cross, input_mode=input_mode, learning_rule='local_diag_rflo')
    if embed:
        cfg.update(input_layer_add=True, input_layer_add_trainable=True,
                   input_layer_bias=True, linear_embed=arch[1])
    cls = mpn.MultiPlasticNet if single else mpn.DeepMultiPlasticNet
    net = cls(cfg, verbose=False).double()
    with torch.no_grad():
        for layer in net.mp_layers:
            layer.eta.fill_(0.3)
            layer.lam.fill_(0.9)
    return net


class TestGroupedTop1(unittest.TestCase):
    def test_one_group_reproduces_global_top1(self):
        x, y, mask = make_data(3, 5, 6, 2)
        for single, arch in [(True, [6, 6, 2]), (False, [6, 6, 6, 2])]:
            ref = make_net(arch, 'top1_abs', single=single, norm='rms')
            grouped = make_net(arch, 'group1_top1_abs', single=single, norm='rms')
            grouped.load_state_dict(ref.state_dict(), strict=True)
            for method in ['bptt_gradients', 'local_direct_gradients', 'local_diag_rflo_gradients',
                           'local_gradients']:
                lhs = getattr(ref, method)(x, y, mask)
                rhs = getattr(grouped, method)(x, y, mask)
                for k in lhs:
                    torch.testing.assert_close(lhs[k], rhs[k], atol=0, rtol=0)

    def test_group_reads_writes_and_rms_against_independent_blocks(self):
        # Uneven 5 -> 3 split: the first two rows see columns 0..2, row 2 sees 3..4.
        inputs = torch.tensor([[-3., 3., 1., 0., -4.], [1., 2., -4., 5., 3.]],
                              dtype=torch.double)
        for mode in ['mult', 'add']:
            net = make_net([5, 3, 1], 'group2_top1_abs', single=True, mp_type=mode, norm='rms')
            layer = net.mp_layer
            mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 1, 1]],
                                dtype=torch.bool)
            with torch.no_grad():
                # A dense checkpoint can have arbitrary cross-group weights / M_init.
                layer.W.fill_(0.5)
                layer.M_init.fill_(0.1)
            net.reset_state(B=2)
            M = (layer.M_init * mask).expand(2, -1, -1)
            for x in (inputs, inputs.flip(0)):
                winning = torch.zeros_like(x)
                for block in (slice(0, 3), slice(3, 5)):
                    local = x[:, block]
                    z = local / (local.square().mean(-1, keepdim=True) + net.mp_input_norm_eps).sqrt()
                    idx = local.abs().argmax(-1, keepdim=True)
                    winning[:, block].scatter_(1, idx, z.gather(1, idx))
                effective = layer.W * (1 + M) if mode == 'mult' else layer.W + M
                post = torch.tanh(((effective * mask) * winning[:, None]).sum(-1) + layer.b)
                M = (layer.lam * M + layer.eta * post[:, :, None] * winning[:, None]) * mask
                out, db = net.network_step(x, run_mode='track_states')
                torch.testing.assert_close(db['input'], winning)
                torch.testing.assert_close(out, post @ net.W_output.T + net.b_output)
                torch.testing.assert_close(layer.M, M)
                self.assertFalse(layer.get_modulated_weights()[:, ~mask].any())

    def test_singletons_are_independent_scalar_mp_branches(self):
        net = make_net([4, 4, 2], 'group4_top1_abs', single=True)
        x = torch.randn(3, 4, dtype=torch.double, requires_grad=True)
        net.reset_state(B=3)
        value, _ = net._prepare_mp_input(x, 0)
        self.assertIs(value, x)
        _, h, _ = net(x)
        for i in range(4):
            dx, = torch.autograd.grad(h[:, i].sum(), x, retain_graph=True)
            self.assertFalse(dx[:, torch.arange(4) != i].any())
        torch.testing.assert_close(net.mp_layer.input_groups.connections, torch.eye(4, dtype=torch.bool))

    def test_deep_eligibility_and_cross_layer_oracle(self):
        for mode in ('mult', 'add'):
            for cross, T in [(0, 7), (1, 7), (1, 2)]:
                net = make_net([5, 6, 6, 2], 'group3_top1_abs', mp_type=mode,
                               cross=cross, residual=True, embed=True, norm='rms')
                x, y, mask = make_data(8, T, 5, 2)
                diag = net.local_diag_rflo_gradients(x, y, mask)
                row = net.local_gradients(x, y, mask)
                for layer in net.mp_layers:
                    self.assertFalse((layer.P - layer.P.diagonal(dim1=-2, dim2=-1).diag_embed()).any())
                for key in diag:
                    torch.testing.assert_close(diag[key], row[key], rtol=1e-10, atol=1e-12)
                ref = net.bptt_gradients(x, y, mask)
                for n, layer in enumerate(net.mp_layers):
                    key = 'W' if n == 0 else f'W{n}'
                    self.assertFalse(ref[key][~layer.input_groups.connections].any())
                keys = mp_keys(net) if cross and T == 2 else ['W1', 'b1']
                for key in keys:
                    torch.testing.assert_close(row[key], ref[key], rtol=1e-10, atol=1e-12)

    def test_changing_winners_do_not_couple_but_top_k_of_equal_count_does(self):
        # One input sequence under two routings that keep the same two components at
        # every step. In each group of three the largest component sits on a different
        # unit at every step, so a grouped row uses all three of its synapses in turn.
        np.random.seed(0)
        torch.manual_seed(0)
        B, T = 4, 6
        x = 0.1 * torch.randn(B, T, 6, dtype=torch.double)
        unit = (torch.arange(T) + torch.arange(B)[:, None]) % 3              # (B, T)
        sign = 1.0 - 2.0 * torch.randint(0, 2, (B, T, 2)).double()
        for group in range(2):
            x.scatter_(-1, (3 * group + (unit + group) % 3)[..., None], 2.0 * sign[..., group:group + 1])
        _, y, mask = make_data(B, T, 6, 2)
        grouped = make_net([6, 6, 6, 2], 'group2_top1_abs')
        shared = make_net([6, 6, 6, 2], 'top2_abs')
        kept, _ = grouped._prepare_mp_input(x, 0)
        torch.testing.assert_close(shared._prepare_mp_input(x, 0)[0], kept, rtol=0, atol=0)
        active = kept != 0
        self.assertTrue((active.view(B, T, 2, 3).sum(-1) == 1).all())
        self.assertFalse((active[:, 1:] & active[:, :-1]).any())

        # Grouped: a row sees one of the two. Its trace has an entry for each synapse
        # it used and no entry between two of them, and the two rules agree.
        diag = grouped.local_diag_rflo_gradients(x, y, mask)
        row = grouped.local_gradients(x, y, mask)
        for layer in grouped.mp_layers:
            self.assertFalse((layer.P - layer.P.diagonal(dim1=-2, dim2=-1).diag_embed()).any())
        used = grouped.mp_layers[0].P.diagonal(dim1=-2, dim2=-1) != 0        # (B, row, synapse)
        self.assertTrue((used.sum(-1) == 3).all())
        for key in diag:
            torch.testing.assert_close(diag[key], row[key], rtol=1e-10, atol=1e-12)

        # top2_abs: every row sees both, the pair couples, and the diagonal trace is
        # an approximation.
        diag = shared.local_diag_rflo_gradients(x, y, mask)
        row = shared.local_gradients(x, y, mask)
        P = shared.mp_layers[0].P
        self.assertGreater((P - P.diagonal(dim1=-2, dim2=-1).diag_embed()).abs().max().item(), 1e-6)
        self.assertGreater(rel(diag['W'], row['W']), 1e-3)

    def test_embedding_trace_and_residual(self):
        net = make_net([3, 6, 2], 'group3_top1_abs', embed=True, input_mode='diag_mtrace',
                       residual=True, mp_type='add')
        data = make_data(4, 7, 3, 2)
        diag = net.local_diag_rflo_gradients(*data)
        ref = net.bptt_gradients(*data)
        for key in ('W_in', 'b_in'):
            torch.testing.assert_close(diag[key], ref[key], rtol=1e-10, atol=1e-12)

    def test_layerwise_feedback_isolated_to_matching_group(self):
        net = make_net([4, 4, 4, 1], 'group2_top1_abs', feedback='layerwise_fa')
        with torch.no_grad():
            net.B_feedback.copy_(torch.tensor([[1., 1., 0., 0.]]))
            net.B_inter1.fill_(1.)
        net.reset_state(B=1)
        x = torch.tensor([[1., 2., 3., 4.]], dtype=torch.double)
        _, _, _, phi, _, contexts = net._forward_local_stack(x, return_norm=True)
        signal = net._same_time_boundary_signals(torch.ones(1, 1, dtype=x.dtype), phi,
                                                 need_input_signal=False, norm=contexts)
        self.assertTrue(signal[1][:, :2].any())
        self.assertFalse(signal[1][:, 2:].any())

    def test_training_tasks_and_invalid_layouts(self):
        args = train_mpn._parse_args(['--mp-input-routing', 'group3_top1_abs'])
        for task in ('twohop_K4_d2', 'wh_mid_T12'):
            diag, row, _ = script_rule_gradients(task, args.mp_input_routing, 'exact', 1)
            for key in diag:
                torch.testing.assert_close(diag[key], row[key], rtol=1e-10, atol=1e-12)
        with self.assertRaisesRegex(ValueError, 'at least one input and output'):
            make_net([8, 6, 3, 2], 'group4_top1_abs')
        for routing in ('group0_top1_abs', 'group2_top2_abs', 'group_top1_abs'):
            with self.assertRaises(ValueError):
                mpn.mp_input_routing_k(routing)

    def test_cli_rejects_more_groups_than_the_narrowest_layer(self):
        for routing, groups in [('dense', 1), ('top4_abs', 1), ('group1_top1_abs', 1),
                                ('group8_top1_abs', 8)]:
            self.assertEqual(mpn.mp_input_routing_groups(routing), groups)
        # One unit per group is the limit, and it is accepted.
        args = train_mpn._parse_args(['--mp-input-routing', 'group32_top1_abs',
                                      '--hidden', '32', '64'])
        self.assertEqual(args.mp_input_routing, 'group32_top1_abs')
        # Beyond it the parser stops with one line, before any network is built.
        for hidden in (['32', '32'], ['128', '16'], ['16']):
            err = io.StringIO()
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(err):
                train_mpn._parse_args(['--mp-input-routing', 'group64_top1_abs',
                                       '--hidden', *hidden])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn('needs at least 64 units', err.getvalue())
            self.assertIn(f'narrowest --hidden width is {min(map(int, hidden))}', err.getvalue())
        # Without groups the widths are unconstrained (a narrow layer stays dense).
        for routing in ('dense', 'top64_abs'):
            train_mpn._parse_args(['--mp-input-routing', routing, '--hidden', '4', '4'])


if __name__ == '__main__':
    unittest.main()
