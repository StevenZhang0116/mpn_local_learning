"""Fixed-start cyclic routing in single and deep MPNs."""
import contextlib
import io
import unittest
from unittest.mock import patch

import torch

import _bootstrap
import tasks
import train_common
import train_mpn
from test_mp_input_norm import build_deep, build_single, make_data, mp_keys


class TestCyclicTop1(unittest.TestCase):
    def test_fixed_phase_sequence_slices_and_rms_gradient(self):
        net = build_single(3, 4, 2)
        net.mp_input_routing = 'cyclic_top1'
        x, _, _ = make_data(2, 7, 3, 2)
        x[0, 1] = 0
        x.requires_grad_()
        upstream = torch.arange(x.numel(), dtype=x.dtype).reshape_as(x)
        for layer, schedule in enumerate(([0, 1, 2, 0, 1, 2, 0], [1, 2, 0, 1, 2, 0, 1])):
            with self.subTest(layer=layer):
                value, context = net._prepare_mp_input(x, layer)
                mask = torch.nn.functional.one_hot(torch.tensor(schedule), num_classes=3)
                expected = mask * x / (x.square().mean(-1, keepdim=True) + net.mp_input_norm_eps).sqrt()
                torch.testing.assert_close(value, expected)
                expected_grad, = torch.autograd.grad(expected, x, upstream)
                torch.testing.assert_close(net._mp_input_backward(upstream, context), expected_grad)
                actual_grad, = torch.autograd.grad(value, x, upstream)
                torch.testing.assert_close(actual_grad, expected_grad)
                chunk, _ = net._prepare_mp_input(x[:, 2:], layer, seq_idx=2)
                torch.testing.assert_close(chunk, expected[:, 2:])
        with self.assertRaisesRegex(ValueError, 'seq_idx'):
            net.network_step(x[:, 0])

    def test_single_layer_matches_explicitly_masked_dense_net(self):
        x, y, mask = make_data(3, 9, 4, 2)
        schedule = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0])
        routed = x * torch.nn.functional.one_hot(schedule, num_classes=4)
        dense = build_single(4, 4, 2, norm='none')
        net = build_single(4, 4, 2, norm='none')
        net.mp_input_routing = 'cyclic_top1'
        ref = dense.bptt_gradients(routed, y, mask)
        for gradients in (net.bptt_gradients, net.local_diag_rflo_gradients, net.local_gradients):
            result = gradients(x, y, mask)
            for key in ref:
                torch.testing.assert_close(result[key], ref[key], rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(train_mpn.forward_outputs(net, x), ref['outputs'])
        dense.reset_state(B=len(x))
        net.reset_state(B=len(x))
        for t in range(x.size(1)):
            prediction, _, _ = net(x[:, t], seq_idx=t)
            out, _ = net.network_step(x[:, t], seq_idx=t)
            target, _ = dense.network_step(routed[:, t])
            torch.testing.assert_close(prediction, target)
            torch.testing.assert_close(out, target)
            torch.testing.assert_close(net.mp_layer.M, dense.mp_layer.M)

    def test_first_revisit_reads_the_hebbian_write(self):
        net = build_single(4, 2, 2, norm='none')
        net.mp_input_routing = 'cyclic_top1'
        x = torch.ones(2, 5, 4, dtype=torch.double)
        x[0, 0, 0] = 0  # The two trials differ only in the first write.
        with torch.no_grad():
            net.mp_layer.W.fill_(0.5)
            net.mp_layer.b.zero_()
            net.W_output.fill_(1.)
            for eta in (0.5, 0.):
                net.mp_layer.eta.fill_(eta)
                out = train_mpn.forward_outputs(net, x)
                torch.testing.assert_close(out[0, 1:4], out[1, 1:4])
                if eta:
                    self.assertGreater(out[1, 4, 0].item(), out[0, 4, 0].item() + 1e-5)
                else:
                    torch.testing.assert_close(out[0, 4], out[1, 4])

    def test_lower_weights_receive_bptt_credit_only_through_an_upper_write(self):
        net = build_deep([4, 4, 4, 1], embed=False, norm='none', residual=False,
                         feedback='exact_spatial', cross=0)
        net.mp_input_routing = 'cyclic_top1'
        lower, upper = net.mp_layers
        with torch.no_grad():
            lower.eta.zero_()
            lower.W.fill_(0.5)
            lower.b.fill_(0.4)  # Supplies an upper-layer read even when the query input is zero.
            upper.W.fill_(0.5)
            upper.b.fill_(0.1)
            upper.lam.fill_(0.9)
            net.W_output.fill_(0.5)
            net.b_output.zero_()

        for query, eta, reads_write in [(3, 0.5, False), (4, 0.5, True), (4, 0., False)]:
            with self.subTest(query=query, upper_eta=eta):
                with torch.no_grad():
                    upper.eta.fill_(eta)
                # Two trials differ only in their initial stimulus. At the query
                # the lower weight has zero instantaneous derivative in both.
                x = torch.zeros(2, query + 1, 4, dtype=torch.double)
                x[1, 0, 0] = 1.
                y = torch.zeros(2, query + 1, 1, dtype=x.dtype)
                y[1, query] = 1.
                mask = torch.zeros_like(y)
                mask[:, query] = 1.
                ref = net.bptt_gradients(x, y, mask)
                difference = (ref['outputs'][1, query] - ref['outputs'][0, query]).abs().item()
                lower_grad = ref['W'].norm().item()
                if reads_write:
                    self.assertGreater(difference, 1e-8)
                    self.assertGreater(lower_grad, 1e-8)
                else:
                    self.assertLess(difference, 1e-12)
                    self.assertLess(lower_grad, 1e-12)
                for gradients in (net.local_gradients, net.local_diag_rflo_gradients):
                    local = gradients(x, y, mask)
                    torch.testing.assert_close(local['outputs'], ref['outputs'])
                    self.assertLess(local['W'].norm().item(), 1e-12)

    def test_startup_notice_uses_actual_widths_and_prints_once(self):
        # The deep trainer sets the embedding to hidden[0]. With [8, 3]
        # the MP input widths are [8, 8]; a third layer can actually read width 3.
        cases = [('cyclic_top1', [8, 3], True), ('cyclic_top1', [9, 3], True),
                 ('cyclic_top1', [8, 3, 8], False), ('top1_abs', [8, 3], False)]
        for routing, hidden, expect_notice in cases:
            with self.subTest(routing=routing, hidden=hidden), patch.multiple(
                train_mpn, NET_TYPE='dmpn', RULESET='twohop_K3_d1', N_HIDDEN=hidden,
                MP_INPUT_ROUTING=routing, RULES_TO_RUN=['bptt', 'local_direct'],
                MP_RESIDUAL=False, BATCH=2, N_DATASETS=0, SEED=17, LOG_GRAD_ALIGN=False,
                SAVE_NETS=False, DEVICE=torch.device('cpu'),
            ):
                cfg = train_mpn._cfg()
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    for seed in (cfg.seed, cfg.seed + 1):
                        train_common.run_seed(cfg, seed, [])
                notices = [line for line in log.getvalue().splitlines()
                           if 'No layer revisits a written column' in line]
                if expect_notice:
                    self.assertEqual(len(notices), 1)
                    self.assertIn(f'trial length 8, MP input widths {[hidden[0]] * 2}', notices[0])
                else:
                    self.assertEqual(notices, [])

    def test_deep_phase_and_local_gradients_on_twohop(self):
        task = tasks.make_task('twohop_K3_d5')
        x, y, mask = task.valid_batch({}, {'valid_n_batch': 6}, torch.device('cpu'), torch.double)
        for cross in (0, 1):
            with self.subTest(cross=cross):
                # Twelve time steps revisit both MP input widths (9 and 5).
                net = build_deep([9, 5, 4, 3], embed=False, norm='rms', cross=cross)
                net.mp_input_routing = 'cyclic_top1'
                net.reset_state(B=len(x))
                outputs = []
                for t in range(x.size(1)):
                    out, stream, db = net.network_step(x[:, t], seq_idx=t, run_mode='track_states')
                    outputs.append(out)
                    for layer, mp in enumerate(net.mp_layers):
                        h = stream[layer]
                        j = (t + layer) % h.size(-1)
                        expected = torch.zeros_like(h)
                        rms = (h.square().mean(-1) + net.mp_input_norm_eps).sqrt()
                        expected[:, j] = h[:, j] / rms
                        torch.testing.assert_close(db['mp_input' + mp.mp_layer_name], expected)
                expected_outputs = torch.stack(outputs, dim=1).detach()
                expected_loss, _ = task.loss_and_grad(expected_outputs, y, mask)
                ref = net.bptt_gradients(x, y, mask, loss_and_grad=task.loss_and_grad)
                diag = net.local_diag_rflo_gradients(x, y, mask, loss_and_grad=task.loss_and_grad)
                row = net.local_gradients(x, y, mask, loss_and_grad=task.loss_and_grad)
                for result in (ref, diag, row):
                    torch.testing.assert_close(result['outputs'], expected_outputs)
                    torch.testing.assert_close(result['loss'], expected_loss)
                for name in mp_keys(net):
                    torch.testing.assert_close(diag[name], row[name], rtol=1e-10, atol=1e-12)
                torch.testing.assert_close(diag['W1'], ref['W1'], rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
