"""Learned per-row input gains (core/mpn.py LEARNED_ROW_GAIN, train_mpn.py
--mp-input-routing learned_row_gain): each MP row i reads u[i, j] = g[i, j] x[j] with
g = p / max(p) from a preference row p on the simplex.

What is checked: uniform preferences give the dense network and one-hot ones the
fixed_random_top1 network, for every rule; a general gain is the dense network with
weights g * W and write rates g * eta; BPTT's gradient of the preferences against finite
differences; the exactness the local rules keep (the top layer, the one-step correction at
two steps, diagonal RFLO on one-hot rows); the penalty, the projection and the update of
the preferences; where a local rule gets the preferences' task gradient; what the
option selects, records, logs and refuses; and scripts/analysis/row_gain_check.py."""
import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import _bootstrap

sys.path.insert(0, str(_bootstrap.ROOT / 'scripts' / 'analysis'))
import mpn  # noqa: E402
import row_gain_check  # noqa: E402
import train_common as tc  # noqa: E402
import train_mpn  # noqa: E402
from embedding_credit_paths import training_config  # noqa: E402


GAIN = mpn.LEARNED_ROW_GAIN
RULES = ('bptt', 'local_exact_rowlocal', 'local_diag_rflo', 'local_direct')
CPU = torch.device('cpu')


def build(routing=GAIN, widths=(5, 5), embed=None, residual=False, input_mode='match', cross=0,
          norm='none', mp_type='mult', matrix=False, rho=None, seed=11, **overrides):
    """A small deep net in float64: 3 inputs, an embedding, one MP layer per width, 2 outputs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    kind = 'matrix' if matrix else 'scalar'
    cfg = dict(net_type='dmpn', n_neurons=[3, *widths, 2], dt=1, activation='tanh',
               output_matrix='', output_bias=True, input_layer_add=True,
               input_layer_add_trainable=True, input_layer_bias=True,
               linear_embed=widths[0] if embed is None else embed,
               input_init_type='xavier', learning_rule='bptt', feedback_mode='exact_spatial',
               input_mode=input_mode, cross_layer_steps=cross, mp_residual=residual,
               mp_input_norm=norm, mp_input_routing=routing,
               ml_params=dict(bias=True, mp_type=mp_type, m_update_type='hebb_assoc',
                              m_activation='linear', modulation_bounds=False,
                              eta_type=kind, eta_train=False, lam_type=kind,
                              lam_train=False, m_time_scale=10, local_bias_mode='exact',
                              rflo_trace_rho=rho))
    cfg.update(overrides)
    with contextlib.redirect_stdout(io.StringIO()):
        net = mpn.DeepMultiPlasticNet(cfg, verbose=False).double()
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, layer in enumerate(net.mp_layers):
            if matrix:
                layer.eta.copy_(.3 + .4 * torch.rand(layer.eta.shape, generator=generator, dtype=torch.double))
                layer.lam.copy_(.5 + .4 * torch.rand(layer.lam.shape, generator=generator, dtype=torch.double))
            else:
                layer.eta.fill_(.6 - .2 * n)
                layer.lam.fill_(.8)
    return net


def batch(B=4, T=5, seed=5):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(B, T, 3, generator=generator, dtype=torch.double)
    labels = torch.randn(B, T, 2, generator=generator, dtype=torch.double)
    mask = torch.rand(B, T, 2, generator=generator, dtype=torch.double)
    return inputs, labels, mask


def soft_rows(net, seed=3):
    """Give every layer preference rows far from uniform and far from one-hot."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in net.mp_layers:
            pref = .05 + torch.rand(layer.row_pref.shape, generator=generator, dtype=torch.double)
            layer.row_pref.copy_(pref / pref.sum(-1, keepdim=True))
    return net


def gradients(net, rule, data):
    net.learning_rule = rule
    return net.sequence_gradients(*data)


def gap(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))


def rules_of(options):
    return [rule for rule in RULES
            if not (options.get('input_mode') == 'paired' and rule == 'local_exact_rowlocal')]


# Options the routing is offered with; each is compared with the dense network and with
# fixed_random_top1 below.
OPTIONS = (dict(), dict(residual=True), dict(cross=1), dict(norm='rms'), dict(mp_type='add'),
           dict(input_mode='exact'), dict(input_mode='three_factor'),
           dict(input_mode='diag_mtrace'), dict(input_mode='paired'),
           dict(widths=(6, 4), embed=4), dict(rho=.5), dict(cross=1, residual=True))


class TestTheTwoEnds(unittest.TestCase):
    def compare(self, net, reference, options, data):
        keys = [*reference._trainable_params(), 'loss', 'outputs']
        for rule in rules_of(options):
            got, expected = gradients(net, rule, data), gradients(reference, rule, data)
            for key in keys:
                with self.subTest(rule=rule, key=key, **options):
                    self.assertLess(gap(got[key], expected[key]), 1e-11)

    def test_uniform_preferences_are_the_dense_network(self):
        data = batch()
        for options in OPTIONS:
            net, dense = build(**options), build(routing='dense', **options)
            for name, value in dense.state_dict().items():      # the same seed, the same start
                with self.subTest(name=name, **options):
                    self.assertTrue(torch.equal(net.state_dict()[name], value))
            with torch.no_grad():
                for layer in net.mp_layers:
                    layer.row_pref.fill_(1.0 / layer.n_input)
            self.compare(net, dense, options, data)

    def test_one_hot_preferences_are_fixed_random_top1(self):
        data = batch()
        for options in OPTIONS:
            net, top1 = build(**options), build(routing='fixed_random_top1', **options)
            net.load_state_dict(top1.state_dict(), strict=False)
            with torch.no_grad():
                for layer, routed in zip(net.mp_layers, top1.mp_layers):
                    layer.row_pref.copy_(torch.nn.functional.one_hot(
                        routed.routing_index, layer.n_input).double())
            self.compare(net, top1, options, data)

    def test_initial_rows_are_near_uniform_and_seeded(self):
        net = build(widths=(6, 4), embed=5)
        for layer in net.mp_layers:
            rows = layer.row_pref
            self.assertEqual(tuple(rows.shape), (layer.n_output, layer.n_input))
            torch.testing.assert_close(rows.sum(-1), torch.ones(layer.n_output, dtype=torch.double))
            self.assertLess(float((rows * layer.n_input - 1).abs().max()), 2.1 * mpn.ROW_PREF_INIT_NOISE)
            self.assertEqual(rows.unique().numel(), rows.numel())        # no tie for a row's largest entry
            self.assertGreater(float(mpn.row_gains(rows).min()), .97)    # close to the dense layer
        again, other = build(widths=(6, 4), embed=5), build(widths=(6, 4), embed=5, seed=12)
        self.assertTrue(torch.equal(again.mp_layers[1].row_pref, net.mp_layers[1].row_pref))
        self.assertFalse(torch.equal(other.mp_layers[1].row_pref, net.mp_layers[1].row_pref))
        self.assertFalse(torch.equal(net.mp_layers[0].row_pref[:, :4], net.mp_layers[1].row_pref[:4, :4]))


class TestGeneralGains(unittest.TestCase):
    def test_gains_scale_the_read_and_the_write(self):
        """u = g x in the read and in the Hebbian write is the dense layer with weights
        g * W and write rates g * eta (g^2 * eta for the additive type, whose memory then
        holds g * M), whose gradients for W are 1 / g times ours. Every rule, every
        parameter, under each option the routing is offered with."""
        data = batch()
        for options in OPTIONS:
            net = soft_rows(build(matrix=True, **options))
            dense = build(routing='dense', matrix=True, **options)
            dense.load_state_dict(net.state_dict(), strict=False)
            gains = [mpn.row_gains(layer.row_pref.detach()) for layer in net.mp_layers]
            with torch.no_grad():
                for layer, gain in zip(dense.mp_layers, gains):
                    layer.W.mul_(gain)
                    layer.eta.mul_(gain ** 2 if options.get('mp_type') == 'add' else gain)
            scale = dict(zip(('W', 'W1'), gains))
            for rule in rules_of(options):
                got, expected = gradients(net, rule, data), gradients(dense, rule, data)
                for key in [*dense._trainable_params(), 'loss', 'outputs']:
                    with self.subTest(rule=rule, key=key, **options):
                        reference = expected[key] * scale[key] if key in scale else expected[key]
                        self.assertLess(gap(got[key], reference), 1e-10)

    def test_bptt_gradient_of_the_preferences(self):
        data = batch(B=3, T=4)
        net = soft_rows(build(widths=(3, 3)))
        grads = net.bptt_gradients(*data)

        def loss_at(rows, index, value):
            with torch.no_grad():
                rows[index] = value
            return float(net.bptt_gradients(*data)['loss'])

        step = 1e-6
        for name, rows in net._row_pref_params().items():
            numeric = torch.zeros(rows.shape, dtype=torch.double)
            for index in np.ndindex(*rows.shape):       # every entry, each row's largest included
                kept = rows[index].item()
                up, down = loss_at(rows, index, kept + step), loss_at(rows, index, kept - step)
                with torch.no_grad():
                    rows[index] = kept
                numeric[index] = (up - down) / (2 * step)
            with self.subTest(name=name):
                self.assertGreater(float(numeric.abs().max()), 1e-4)
                self.assertLess(gap(grads[name], numeric), 1e-6)

    def test_top_layer_stays_exact(self):
        data = batch()
        for options in (dict(), dict(residual=True), dict(norm='rms')):
            net = soft_rows(build(**options))
            reference, got = net.bptt_gradients(*data), net.local_gradients(*data)
            for key in ('W1', 'b1', 'W_output', 'b_output'):
                with self.subTest(key=key, **options):
                    self.assertLess(gap(got[key], reference[key]), 1e-11)
            self.assertGreater(gap(got['W'], reference['W']), 1e-3)      # the layer below is not

    def test_one_step_correction_stays_exact_at_two_steps(self):
        data = batch(T=2)
        for options in (dict(), dict(residual=True)):
            net = soft_rows(build(cross=1, **options))
            reference, got = net.bptt_gradients(*data), net.local_gradients(*data)
            for key in ('W', 'b', 'W1', 'b1'):
                with self.subTest(key=key, **options):
                    self.assertLess(gap(got[key], reference[key]), 1e-11)

    def test_diagonal_rflo_is_exact_on_the_one_hot_rows(self):
        """A row with a single nonzero gain has no second input to pair with, whichever
        input the other rows read; two rows may share a channel."""
        data = batch()
        net = soft_rows(build(widths=(5, 6)))
        with torch.no_grad():
            net.mp_layers[1].row_pref[:3] = torch.nn.functional.one_hot(torch.tensor([2, 2, 4]), 5).double()
        diag, rowlocal = net.local_diag_rflo_gradients(*data), net.local_gradients(*data)
        difference = (diag['W1'] - rowlocal['W1']).abs().amax(-1) / rowlocal['W1'].abs().max()
        self.assertLess(float(difference[:3].max()), 1e-13)
        self.assertGreater(float(difference[3:].min()), 1e-4)
        self.assertLess(gap(diag['b1'][:3], rowlocal['b1'][:3]), 1e-13)


class TestPenaltyAndProjection(unittest.TestCase):
    def test_penalty_values(self):
        eye = torch.eye(4, dtype=torch.double)
        rows, columns, _ = mpn.row_pref_penalty_and_grad(eye[[2, 0, 3, 1]], 1.0)
        self.assertEqual((float(rows), float(columns)), (0.0, 0.0))          # a permutation
        rows, columns, _ = mpn.row_pref_penalty_and_grad(eye[[1, 1, 1, 1]], 1.0)
        self.assertEqual(float(rows), 0.0)                                     # one-hot rows,
        self.assertAlmostEqual(float(columns), (9 + 3) / 4)                    # one shared channel
        uniform = torch.full((4, 4), .25, dtype=torch.double)
        rows, columns, _ = mpn.row_pref_penalty_and_grad(uniform, 1.0)
        self.assertAlmostEqual(float(rows), .75)
        self.assertAlmostEqual(float(columns), 0.0)
        # six rows on three channels: an even share is two rows a channel
        even = torch.eye(3, dtype=torch.double)[[0, 1, 2, 0, 1, 2]]
        self.assertEqual(float(mpn.row_pref_penalty_and_grad(even, 1.0)[1]), 0.0)
        self.assertGreater(float(mpn.row_pref_penalty_and_grad(even[[0, 0, 2, 3, 4, 5]], 1.0)[1]), 0.0)

    def test_penalty_gradient(self):
        generator = torch.Generator().manual_seed(2)
        for shape, balance in (((5, 5), 0.0), ((5, 5), 1.7), ((6, 3), .4), ((3, 7), 2.0)):
            pref = torch.rand(shape, generator=generator, dtype=torch.double).requires_grad_()
            rows, columns, grad = mpn.row_pref_penalty_and_grad(pref, balance)
            expected, = torch.autograd.grad(rows + balance * columns, pref)
            with self.subTest(shape=shape, balance=balance):
                torch.testing.assert_close(grad.detach(), expected, rtol=1e-12, atol=1e-14)

    def test_projection(self):
        generator = torch.Generator().manual_seed(4)
        points = 2 * torch.randn(50, 7, generator=generator, dtype=torch.double)
        projected = mpn.project_rows_to_simplex(points)
        self.assertTrue(bool((projected >= 0).all()))
        torch.testing.assert_close(projected.sum(-1), torch.ones(50, dtype=torch.double))
        self.assertTrue(bool((projected == 0).any()))                 # exact zeros
        # the nearest point: one threshold per row, subtracted from the entries kept
        shift = points - projected
        for row, kept, moved in zip(projected, projected > 0, shift):
            threshold = moved[kept]
            torch.testing.assert_close(threshold, threshold[:1].expand_as(threshold), atol=1e-13, rtol=0)
            self.assertTrue(bool((moved[~kept] <= threshold[0] + 1e-13).all()))
        torch.testing.assert_close(mpn.project_rows_to_simplex(projected), projected, atol=1e-15, rtol=0)
        corner = torch.tensor([[0., 1., 0.], [5., -2., 0.]], dtype=torch.double)
        self.assertTrue(torch.equal(mpn.project_rows_to_simplex(corner),
                                    torch.tensor([[0., 1., 0.], [1., 0., 0.]], dtype=torch.double)))

    def test_gains(self):
        pref = torch.tensor([[.2, .5, .3], [0., 1., 0.], [1 / 3, 1 / 3, 1 / 3]], dtype=torch.double)
        expected = torch.tensor([[.4, 1., .6], [0., 1., 0.], [1., 1., 1.]], dtype=torch.double)
        torch.testing.assert_close(mpn.row_gains(pref), expected)


class TestPreferenceUpdate(unittest.TestCase):
    def penalty(self, net):
        stats = net.row_pref_stats()
        return float((stats['penalty_rows'] + net.row_gain_balance * stats['penalty_columns']).sum())

    def test_the_penalty_alone_concentrates_the_rows(self):
        net = build(widths=(6, 6), row_gain_signal='none', row_gain_reg=1.0, row_gain_balance=0.0,
                    row_gain_lr=.5)
        rows = net.mp_layers[0].row_pref
        spread = lambda: (rows - 1 / 6).norm().item()
        leading = [layer.row_pref.argmax(-1) for layer in net.mp_layers]
        before, values = spread(), [self.penalty(net)]
        norms = net.row_pref_step()
        # while every entry is positive a row's distance from uniform grows by the factor
        # 1 + 2 lr beta / n_out a step, so by e every n_out / (2 lr beta) steps
        self.assertAlmostEqual(spread() / before, 1 + 2 * .5 * 1.0 / 6, places=9)
        self.assertEqual(float(norms['task_grad'].abs().max()), 0.0)
        self.assertTrue(bool((norms['penalty_grad'] > 0).all()))
        for _ in range(300):
            net.row_pref_step()
            values.append(self.penalty(net))
            for layer in net.mp_layers:
                self.assertTrue(bool((layer.row_pref >= 0).all()))
                torch.testing.assert_close(layer.row_pref.sum(-1), torch.ones(6, dtype=torch.double))
        self.assertTrue(all(later <= earlier + 1e-15 for earlier, later in zip(values, values[1:])))
        stats = net.row_pref_stats()
        self.assertEqual(stats['one_hot'].tolist(), [1.0, 1.0])
        self.assertEqual(stats['concentration'].tolist(), [1.0, 1.0])
        self.assertEqual(float(stats['penalty_rows'].abs().max()), 0.0)
        # without the column term the rows do not interact: each ends on the input it
        # started with as its largest, shared with another row or not
        for layer, start in zip(net.mp_layers, leading):
            self.assertTrue(torch.equal(layer.row_pref.argmax(-1), start))
        self.assertEqual(stats['channels'].tolist(), [float(start.unique().numel()) for start in leading])

    def test_the_column_term_spreads_the_rows_over_the_channels(self):
        used = {}
        for balance in (0.0, 1.0):
            net = build(widths=(6, 6), row_gain_signal='none', row_gain_reg=1.0,
                        row_gain_balance=balance, row_gain_lr=.5)
            values = [self.penalty(net)]
            for _ in range(400):
                net.row_pref_step()
                values.append(self.penalty(net))
            self.assertTrue(all(later <= earlier + 1e-15 for earlier, later in zip(values, values[1:])))
            used[balance] = net.row_pref_stats()['channels'].tolist()
        # with this seed: two rows start on the same input in each layer, and the column
        # term moves them apart until every input has one row
        self.assertEqual(used[1.0], [6.0, 6.0])
        self.assertTrue(all(without < 6 for without in used[0.0]))

    def test_step_follows_the_task_gradient_and_clips_it(self):
        net = build(row_gain_reg=0.0, row_gain_lr=.01)
        data = batch()
        grads = gradients(net, 'bptt', data)
        rows = {name: p.clone() for name, p in net._row_pref_params().items()}
        norms = net.row_pref_step()
        for name, p in net._row_pref_params().items():
            torch.testing.assert_close(p.detach(), mpn.project_rows_to_simplex(rows[name] - .01 * grads[name]))
            self.assertTrue(torch.equal(p.grad, grads[name]))
        self.assertEqual(float(norms['penalty_grad'].abs().max()), 0.0)
        self.assertTrue(bool((norms['task_grad'] > 0).all()))
        # clipped together over the layers, like a parameter group
        with torch.no_grad():
            for name, p in net._row_pref_params().items():
                p.copy_(rows[name])
        total = torch.sqrt(sum(g.square().sum() for name, g in grads.items() if name.startswith('row_pref')))
        clipped = net.row_pref_step(grad_clip=float(total) / 4)
        for name, p in net._row_pref_params().items():
            torch.testing.assert_close(p.detach(), mpn.project_rows_to_simplex(rows[name] - .01 * grads[name] / 4))
        # the norms returned are those of the terms as applied
        torch.testing.assert_close(clipped['task_grad'], norms['task_grad'] / 4)
        expected = torch.stack([(g - g.mean(-1, keepdim=True)).norm() for name, g in grads.items()
                                if name.startswith('row_pref')])
        torch.testing.assert_close(norms['task_grad'], expected)

    def count_bptt(self, net):
        calls, bptt = [], net.bptt_gradients

        def counted(*args, **kwargs):
            calls.append(1)
            return bptt(*args, **kwargs)

        net.bptt_gradients = counted
        return calls

    def test_local_rules_take_the_task_gradient_from_bptt(self):
        data = batch()
        for input_mode in ('match', 'exact'):
            net = soft_rows(build(input_mode=input_mode))
            reference = net.bptt_gradients(*data)
            for rule, method in (('local_exact_rowlocal', net.local_gradients),
                                 ('local_diag_rflo', net.local_diag_rflo_gradients),
                                 ('local_direct', net.local_direct_gradients)):
                own = method(*data)
                self.assertNotIn('row_pref', own)                    # no local rule for the rows
                calls = self.count_bptt(net)
                got = gradients(net, rule, data)
                del net.bptt_gradients
                with self.subTest(rule=rule, input_mode=input_mode):
                    self.assertEqual(len(calls), 1)                  # one pass, whatever is spliced
                    for name, p in net._row_pref_params().items():
                        self.assertTrue(torch.equal(got[name], reference[name]))
                        self.assertTrue(torch.equal(p.grad, reference[name]))
                    for key in ('W', 'b', 'W1', 'b1', 'W_output', 'b_output'):
                        self.assertTrue(torch.equal(got[key], own[key]))
                    source = reference if input_mode == 'exact' else own
                    self.assertTrue(torch.equal(got['W_in'], source['W_in']))

    def test_without_the_task_signal_the_rows_follow_the_penalty_only(self):
        data = batch()
        net = soft_rows(build(row_gain_signal='none', row_gain_reg=.3))
        for rule in RULES:
            calls = self.count_bptt(net)
            got = gradients(net, rule, data)
            del net.bptt_gradients
            with self.subTest(rule=rule):
                self.assertEqual(len(calls), 1 if rule == 'bptt' else 0)     # a local run stays local
                self.assertNotIn('row_pref', got)
                self.assertTrue(all(p.grad is None for p in net._row_pref_params().values()))
        rows = net.mp_layers[0].row_pref.clone()
        expected = mpn.project_rows_to_simplex(
            rows - net.row_gain_lr * .3 * mpn.row_pref_penalty_and_grad(rows, 1.0)[2])
        net.row_pref_step(grad_clip=10.0)
        torch.testing.assert_close(net.mp_layers[0].row_pref.detach(), expected)
        # a task gradient left by an earlier 'task' pass is cleared, not reused
        task = soft_rows(build())
        gradients(task, 'bptt', data)
        task.row_gain_signal = 'none'
        gradients(task, 'bptt', data)
        self.assertTrue(all(p.grad is None for p in task._row_pref_params().values()))


class TestModelConfiguration(unittest.TestCase):
    def test_what_the_model_refuses(self):
        for overrides, needed in ((dict(feedback_mode='layerwise_fa'), "feedback_mode='exact_spatial'"),
                                  (dict(feedback_mode='direct_fa'), "feedback_mode='exact_spatial'"),
                                  (dict(learning_signal='local_readout'), "learning_signal='global'"),
                                  (dict(learning_signal='mixed'), "learning_signal='global'"),
                                  (dict(row_gain_reg=-1.0), 'row_gain_reg must be finite and nonnegative'),
                                  (dict(row_gain_balance=float('nan')), 'row_gain_balance must be'),
                                  (dict(row_gain_lr=0.0), 'row_gain_lr must be finite and positive'),
                                  (dict(row_gain_signal='local'), "row_gain_signal must be 'task' or 'none'"),
                                  (dict(coactivation_reg=.1), "coactivation_reg requires mp_input_routing='dense'")):
            with self.subTest(**overrides), self.assertRaises(ValueError) as raised:
                build(**overrides)
            self.assertIn(needed, str(raised.exception))
        for routing in ('dense', 'fixed_random_top1'):
            with self.subTest(routing=routing), self.assertRaises(ValueError) as raised:
                build(routing=routing, row_gain_reg=.1)
            self.assertIn(f"row_gain_reg need mp_input_routing='{GAIN}'", str(raised.exception))
        with self.assertRaises(ValueError) as raised, contextlib.redirect_stdout(io.StringIO()):
            mpn.MultiPlasticNet(dict(n_neurons=[3, 4, 2], mp_input_routing=GAIN,
                                     ml_params=dict()), verbose=False)
        self.assertIn('needs DeepMultiPlasticNet', str(raised.exception))

    def test_rows_exist_only_under_the_routing(self):
        net = build()
        self.assertEqual(list(net._row_pref_params()), ['row_pref', 'row_pref1'])
        self.assertFalse(any(name.startswith('row_pref') for name in net._trainable_params()))
        self.assertEqual(mpn.mp_input_routing_k(GAIN), None)
        for routing in ('dense', 'fixed_random_top1', 'row_top1_abs', 'top1_abs'):
            other = build(routing=routing)
            with self.subTest(routing=routing):
                self.assertEqual(other._row_pref_params(), {})
                self.assertIsNone(other.row_pref_step())
                self.assertIsNone(other.row_pref_stats())
                self.assertFalse(any('row_pref' in name for name in other.state_dict()))
        restored = build(seed=12)
        restored.load_state_dict(soft_rows(net).state_dict())
        data = batch()
        self.assertTrue(torch.equal(restored.bptt_gradients(*data)['outputs'],
                                    net.bptt_gradients(*data)['outputs']))


class TestTrainingScript(unittest.TestCase):
    command = ['--task', 'twohop_K3_d2', '--hidden', '6', '6', '--no-residual', '--runs', '1',
               '--seed', '3', '--batch-size', '6']
    rules = ('bptt', 'local_direct', 'local_diag_rflo')

    def config(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = training_config([*self.command, *extra])
        return cfg, cfg.task.init_params(*cfg.build_params())

    def record(self, cfg):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / 'config.json'
            tc.save_config(cfg, str(path))
            return json.loads(path.read_text())

    def plot_data(self, cfg):
        """What save_plot_data writes for one record of made-up curves."""
        runs = {rule: {'train': [[.1]], 'valid': [[.2]], 'row_concentration_L0': [[.3]]}
                for rule in cfg.rules_to_run}
        agg = {rule: {name: {'mean': series[0], 'std': [0.]} for name, series in runs[rule].items()}
               for rule in cfg.rules_to_run}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(directory) / 'data.npz')
            tc.save_plot_data(cfg, [0], runs, agg, path=path)
            with np.load(path, allow_pickle=True) as saved:
                return {name: saved[name] for name in saved.files}

    def refused(self, *arguments):
        message = io.StringIO()
        with patch.object(sys, 'argv', ['train_mpn.py', *self.command, *arguments]):
            with contextlib.redirect_stderr(message), self.assertRaises(SystemExit):
                train_mpn._parse_args()
        return message.getvalue()

    def test_options_are_recorded(self):
        given = dict(row_gain_reg=.25, row_gain_balance=2.0, row_gain_lr=.004, row_gain_signal='none')
        with patch.dict(train_mpn.__dict__):
            cfg, (_, _, net_params) = self.config(
                '--mp-input-routing', GAIN, '--row-gain-reg', '0.25', '--row-gain-balance', '2',
                '--row-gain-lr', '0.004', '--row-gain-signal', 'none')
            with contextlib.redirect_stdout(io.StringIO()):
                net = cfg.net_factory(net_params, False)
            record, saved = self.record(cfg), self.plot_data(cfg)
            for name, value in given.items():
                with self.subTest(name=name):
                    self.assertEqual(getattr(cfg, name), value)
                    self.assertEqual(net_params[name], value)
                    self.assertEqual(getattr(net, name), value)
                    self.assertEqual(record[name], value)
                    self.assertEqual(record['net_params'][name], value)
                    self.assertEqual(saved[name].item(), value)
            for rule in cfg.rules_to_run:
                self.assertEqual(saved[f'runs__{rule}__row_concentration_L0'].tolist(), [[.3]])
                self.assertEqual(saved[f'mean__{rule}__row_concentration_L0'].tolist(), [.3])
            self.assertIn(f'_routing-{GAIN}_rows-b0.25-g2-lr0.004-notask', tc.param_tag(cfg))
            self.assertEqual(tc.row_gain_note(cfg), 'row penalty 0.25 (columns x2), row step 0.004, '
                                                    'no task gradient to the rows')
        with patch.dict(train_mpn.__dict__):       # flags left out: the module's values
            cfg, (_, _, net_params) = self.config('--mp-input-routing', GAIN)
            self.assertEqual({name: getattr(cfg, name) for name in tc.ROW_GAIN_FIELDS},
                             train_mpn.ROW_GAIN_DEFAULTS)
            self.assertEqual({name: net_params[name] for name in tc.ROW_GAIN_FIELDS},
                             train_mpn.ROW_GAIN_DEFAULTS)
            self.assertEqual(train_mpn.ROW_GAIN_DEFAULTS,
                             dict(row_gain_reg=0.0, row_gain_balance=1.0,
                                  row_gain_lr=mpn.ROW_GAIN_LR, row_gain_signal='task'))
            self.assertIn(f'_rows-b0-g1-lr{mpn.ROW_GAIN_LR:g}', tc.param_tag(cfg))
            self.assertNotIn('notask', tc.param_tag(cfg))
            self.assertEqual(tc.row_gain_note(cfg),
                             f'row penalty 0 (columns x1), row step {mpn.ROW_GAIN_LR:g}')

    def test_nothing_is_recorded_without_the_routing(self):
        for routing in ('dense', 'fixed_random_top1'):
            with self.subTest(routing=routing), patch.dict(train_mpn.__dict__):
                cfg, (_, _, net_params) = self.config('--mp-input-routing', routing)
                record, saved = self.record(cfg), self.plot_data(cfg)
                for name in tc.ROW_GAIN_FIELDS:
                    self.assertIsNone(getattr(cfg, name))
                    self.assertNotIn(name, net_params)
                    self.assertNotIn(name, record)
                    self.assertNotIn(name, record['net_params'])
                    self.assertNotIn(name, saved)
                self.assertNotIn('rows-', tc.param_tag(cfg))
                self.assertEqual(tc.row_gain_note(cfg), '')
                self.assertEqual(tc.row_gain_settings(cfg), {})

    def test_unsupported_options_are_refused_before_a_network_is_built(self):
        for extra, needed in ((('--net', 'mpn1'), '--net dmpn'),
                              (('--learning-signal', 'layerwise_fa'), '--learning-signal exact_spatial'),
                              (('--learning-signal', 'local_readout'), '--learning-signal exact_spatial'),
                              (('--learning-signal', 'mixed'), '--learning-signal exact_spatial'),
                              (('--dfa',), '--learning-signal exact_spatial')):
            with self.subTest(option=' '.join(extra)):
                message = self.refused('--mp-input-routing', GAIN, *extra)
                self.assertIn(f'--mp-input-routing {GAIN} requires', message)
                self.assertIn(needed, message)
        message = self.refused('--mp-input-routing', GAIN, '--mp-chains')
        self.assertIn('--mp-chains requires', message)
        self.assertIn('fixed_random_top1', message)
        message = self.refused('--mp-input-routing', GAIN, '--coactivation-reg', '0.1')
        self.assertIn('--coactivation-reg requires --mp-input-routing dense', message)
        # the options belong to the routing
        self.assertIn(f'--row-gain-reg needs --mp-input-routing {GAIN}', self.refused('--row-gain-reg', '0.1'))
        self.assertIn(f'--row-gain-lr, --row-gain-signal need --mp-input-routing {GAIN}',
                      self.refused('--mp-input-routing', 'fixed_random_top1', '--row-gain-lr', '0.1',
                                   '--row-gain-signal', 'none'))
        for flag in ('--row-gain-reg', '--row-gain-balance'):
            for value in ('-0.1', 'nan', 'inf'):
                with self.subTest(flag=flag, value=value):
                    self.assertIn(f'{flag} must be finite and nonnegative',
                                  self.refused('--mp-input-routing', GAIN, f'{flag}={value}'))
        for value in ('0', '-1', 'nan', 'inf'):
            with self.subTest(value=value):
                self.assertIn('--row-gain-lr must be finite and positive',
                              self.refused('--mp-input-routing', GAIN, f'--row-gain-lr={value}'))
        self.assertIn('invalid choice', self.refused('--mp-input-routing', GAIN, '--row-gain-signal', 'local'))
        # what it is offered with
        for extra in (('--residual',), ('--cross-layer-steps', '1'), ('--mp-input-norm', 'rms'),
                      ('--mp-type', 'add'), ('--input-mode', 'exact'), ('--input-mode', 'three_factor'),
                      ('--input-mode', 'diag_mtrace'), ('--input-mode', 'paired'),
                      ('--rflo-trace-rho', '0.5'), ('--hidden', '6', '4'), ('--row-gain-reg', '0')):
            with self.subTest(accepted=' '.join(extra)), \
                    patch.object(sys, 'argv', ['train_mpn.py', *self.command, '--mp-input-routing', GAIN, *extra]):
                self.assertEqual(train_mpn._parse_args().mp_input_routing, GAIN)

    def test_rows_stay_out_of_the_optimizer(self):
        for weight_decay in (0.0, 1e-3):
            net = build()
            trainable, optimizer, _ = tc.make_optim(net, 1e-3, weight_decay)
            held = {id(p) for group in optimizer.param_groups for p in group['params']}
            rows = {id(p) for p in net._row_pref_params().values()}
            with self.subTest(weight_decay=weight_decay):
                self.assertEqual(len(rows), 2)
                self.assertFalse(held & rows)
                self.assertFalse({id(p) for p in trainable} & rows)
                self.assertEqual(held | rows, {id(p) for p in net.parameters() if p.requires_grad})
        dense = build(routing='dense')
        trainable, optimizer, _ = tc.make_optim(dense, 1e-3)
        self.assertEqual([id(p) for p in trainable], [id(p) for p in dense.parameters() if p.requires_grad])

    def train(self, *extra, steps=6, directory=None):
        with patch.dict(train_mpn.__dict__):
            cfg, _ = self.config('--rules', *self.rules, '--lr-schedule', 'constant', *extra)
            run = dataclasses.replace(cfg, device=CPU, dtype=torch.float64, n_datasets=steps,
                                      metric='loss')        # the curves hold the task loss
            if directory is not None:
                run = dataclasses.replace(run, save_nets=True, ckpt_dir=directory, fig_dir=directory)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                curves, _ = tc.run_seed(run, cfg.seed, list(range(steps)))
        return run, curves, log.getvalue()

    def test_training_loop_updates_logs_and_saves_the_rows(self):
        steps = 6
        names = ('concentration', 'one_hot', 'channels', 'penalty_rows', 'penalty_columns',
                 'task_grad', 'penalty_grad')
        with tempfile.TemporaryDirectory() as directory:
            run, curves, log = self.train('--mp-input-routing', GAIN, '--row-gain-reg', '3',
                                          '--row-gain-lr', '0.05', steps=steps, directory=directory)
            self.assertEqual(log.count('row gains  L0: sum p^2='), steps * len(self.rules))
            self.assertEqual(tc.row_gain_note(run), 'row penalty 3 (columns x1), row step 0.05')
            self.assertIn('bptt: input_mode=match, resolved_input_mode=exact, mp_update=full BPTT '
                          '(feedback/bias/heads unused), row_pref=BPTT\n', log)
            self.assertEqual(log.count('row_pref=BPTT pass (hybrid)\n'), 2)       # the two local rules
            for rule in self.rules:
                for name in names:
                    for layer in (0, 1):
                        with self.subTest(rule=rule, name=name, layer=layer):
                            self.assertEqual(len(curves[rule][f'row_{name}_L{layer}']), steps)
                rising = np.array(curves[rule]['row_concentration_L0'])
                self.assertTrue(bool((np.diff(rising) > 0).all()), rule)
                self.assertGreater(rising[0], 1 / 6)
                self.assertTrue(bool((np.array(curves[rule]['row_task_grad_L0']) > 0).all()), rule)
                self.assertTrue(bool((np.array(curves[rule]['row_penalty_grad_L0']) > 0).all()), rule)
                self.assertEqual(len(curves[rule]['train']), steps)
                # the saved network holds the rows the loop left, on the simplex
                path = tc.ckpt_path(run, rule, run.seed)
                checkpoint = torch.load(path, weights_only=False)
                self.assertEqual({name: checkpoint['net_params'][name] for name in tc.ROW_GAIN_FIELDS},
                                 dict(row_gain_reg=3.0, row_gain_balance=1.0, row_gain_lr=.05,
                                      row_gain_signal='task'))
                self.assertIn('row_pref=BPTT' if rule == 'bptt' else 'row_pref=BPTT pass (hybrid)',
                              checkpoint['effective_config'])
                with contextlib.redirect_stdout(io.StringIO()):
                    loaded = train_mpn.load_net(path, device=CPU, dtype=torch.double)
                    fresh = run.net_factory(checkpoint['net_params'], False).double()
                stats = loaded.row_pref_stats()
                for n, (layer, start) in enumerate(zip(loaded.mp_layers, fresh.mp_layers)):
                    rows = layer.row_pref.detach()
                    self.assertTrue(bool((rows >= 0).all()))
                    torch.testing.assert_close(rows.sum(-1), torch.ones(rows.size(0), dtype=torch.double))
                    self.assertFalse(torch.equal(rows, start.row_pref))            # trained, not rebuilt
                    self.assertAlmostEqual(float(stats['concentration'][n]),
                                           curves[rule][f'row_concentration_L{n}'][-1], places=12)
            # every rule starts from the same weights and the same batch, and the rows'
            # task gradient is BPTT's under each of them
            for name in ('task_grad', 'penalty_grad', 'concentration'):
                self.assertAlmostEqual(curves['bptt'][f'row_{name}_L0'][0],
                                       curves['local_direct'][f'row_{name}_L0'][0], places=12)

    def test_training_loop_without_the_task_signal(self):
        steps = 6
        _, curves, log = self.train('--mp-input-routing', GAIN, '--row-gain-reg', '3', '--row-gain-lr',
                                    '0.05', '--row-gain-signal', 'none', steps=steps)
        self.assertEqual(log.count('row_pref=penalty only\n'), len(self.rules))
        self.assertNotIn('hybrid', log)
        for rule in self.rules:
            self.assertEqual(curves[rule]['row_task_grad_L0'], [0.0] * steps)
            # the penalty alone moves the rows, the same way under every rule
            for name in ('concentration', 'penalty_grad', 'penalty_columns'):
                for layer in (0, 1):
                    self.assertEqual(curves[rule][f'row_{name}_L{layer}'],
                                     curves['bptt'][f'row_{name}_L{layer}'], (rule, name, layer))

    def test_training_loop_is_untouched_without_the_routing(self):
        for routing in ('dense', 'fixed_random_top1'):
            _, curves, log = self.train('--mp-input-routing', routing, steps=3)
            with self.subTest(routing=routing):
                self.assertNotIn('row gains', log)
                self.assertNotIn('row_pref', log)
                self.assertNotIn('row penalty', log)
                self.assertFalse(any(name.startswith('row_') for rule in self.rules for name in curves[rule]))

    def test_saved_network_reloads(self):
        with patch.dict(train_mpn.__dict__), tempfile.TemporaryDirectory() as directory:
            cfg, (task_params, train_params, net_params) = self.config(
                '--mp-input-routing', GAIN, '--row-gain-reg', '0.5', '--row-gain-signal', 'none')
            with contextlib.redirect_stdout(io.StringIO()):
                net = soft_rows(cfg.net_factory(net_params, False).double())
            data = cfg.task.train_batch(task_params, train_params, cfg.batch, CPU, torch.double)
            loss = getattr(cfg.task, 'loss_and_grad', None)
            loss = {} if loss is None else {'loss_and_grad': loss}
            net.learning_rule = 'local_diag_rflo'
            expected = net.sequence_gradients(*data, **loss)
            path = Path(directory) / 'rows.pt'
            torch.save(dict(net_params=net_params, state_dict=net.state_dict(),
                            learning_rule=net.learning_rule), path)
            with contextlib.redirect_stdout(io.StringIO()):
                loaded = train_mpn.load_net(path, device=CPU, dtype=torch.double)
            self.assertEqual((loaded.row_gain_reg, loaded.row_gain_signal, loaded.learning_rule),
                             (.5, 'none', 'local_diag_rflo'))
            actual = loaded.sequence_gradients(*data, **loss)
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                self.assertTrue(torch.equal(actual[key], expected[key]), key)


class TestRowGainCheck(unittest.TestCase):
    """scripts/analysis/row_gain_check.py"""

    def test_compare_splits_the_difference(self):
        data = batch()
        net = soft_rows(build(widths=(5, 6)))
        with torch.no_grad():
            net.mp_layers[1].row_pref[:3] = torch.nn.functional.one_hot(torch.tensor([2, 2, 4]), 5).double()
        first, top = row_gain_check.compare(net, data)
        stats = net.row_pref_stats()
        for n, entry in enumerate((first, top)):
            self.assertAlmostEqual(entry['concentration'], float(stats['concentration'][n]), places=14)
            self.assertEqual(entry['channels'], int(stats['channels'][n]))
            # squared differences add over a split of the synapses
            gap, share = entry['rflo_rowlocal'], entry['kept_share']
            self.assertAlmostEqual(gap['all'] ** 2, gap['kept'] ** 2 * share + gap['other'] ** 2 * (1 - share),
                                   places=12)
            self.assertTrue(0 < share < 1)
        self.assertEqual((first['one_hot'], first['rows'], top['one_hot'], top['rows']), (0, 5, 3, 6))
        self.assertLess(top['rflo_rowlocal']['one_hot_rows'], 1e-13)       # exact where a row has one input
        self.assertGreater(top['rflo_rowlocal']['other_rows'], 1e-4)
        self.assertNotEqual(first['rflo_rowlocal']['one_hot_rows'], first['rflo_rowlocal']['one_hot_rows'])  # nan
        self.assertEqual(first['rflo_rowlocal']['other_rows'], first['rflo_rowlocal']['all'])
        self.assertLess(top['rowlocal_bptt'], 1e-11)                       # the top layer is exact
        self.assertGreater(first['rowlocal_bptt'], 1e-3)
        self.assertAlmostEqual(top['rflo_bptt'], top['rflo_rowlocal']['all'], places=9)
        exact, diagonal = net.local_gradients(*data)['W1'], net.local_diag_rflo_gradients(*data)['W1']
        self.assertAlmostEqual(top['rflo_rowlocal']['all'], float((diagonal - exact).norm() / exact.norm()),
                               places=14)

    def test_compare_at_the_two_ends(self):
        data = batch()
        for entry in row_gain_check.compare(build(routing='dense'), data):
            self.assertEqual(list(entry['rflo_rowlocal']), ['all'])
            self.assertGreater(entry['rflo_rowlocal']['all'], 1e-3)
            self.assertEqual([entry[name] for name in ('kept_share', 'concentration', 'one_hot', 'channels')],
                             [None] * 4)
        net, top1 = build(), build(routing='fixed_random_top1')
        with torch.no_grad():
            for layer, routed in zip(net.mp_layers, top1.mp_layers):
                layer.row_pref.copy_(torch.nn.functional.one_hot(routed.routing_index, layer.n_input).double())
        for entry in row_gain_check.compare(net, data):
            gap = entry['rflo_rowlocal']
            self.assertEqual((entry['one_hot'], entry['channels'], entry['concentration']), (5, 5, 1.0))
            self.assertLess(max(gap['all'], gap['kept'], gap['one_hot_rows']), 1e-13)
            self.assertAlmostEqual(entry['kept_share'], 1.0, places=12)
            # a dropped synapse has no gradient under any rule, and no row is left soft
            self.assertNotEqual(gap['other'], gap['other'])
            self.assertNotEqual(gap['other_rows'], gap['other_rows'])
            self.assertEqual(row_gain_check.figure(gap['other']), '—')

    def test_reads_a_saved_run(self):
        rules = ('bptt', 'local_diag_rflo')
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(train_mpn.__dict__):
                with contextlib.redirect_stdout(io.StringIO()):
                    cfg = training_config([*TestTrainingScript.command, '--rules', *rules,
                                           '--lr-schedule', 'constant', '--mp-input-routing', GAIN,
                                           '--row-gain-reg', '3', '--row-gain-lr', '0.05'])
                    run = dataclasses.replace(cfg, device=CPU, dtype=torch.float32, n_datasets=3,
                                              save_nets=True, ckpt_dir=directory, fig_dir=directory)
                    tc.run_seed(run, cfg.seed, [0, 2])
            run_dir = Path(tc.ckpt_path(run, 'bptt', cfg.seed)).parents[1]
            before = sorted(path.name for path in run_dir.rglob('*'))
            out, log = Path(directory) / 'check', io.StringIO()
            with contextlib.redirect_stdout(log):
                row_gain_check.main([str(run_dir), '--seed', str(cfg.seed), '--device', 'cpu',
                                     '--trials', '10', '--output-dir', str(out)])
            self.assertEqual(sorted(path.name for path in run_dir.rglob('*')), before)   # the run is only read
            stem = f'{run_dir.name}_seed{cfg.seed}'
            self.assertEqual(sorted(path.name for path in out.iterdir()), [f'{stem}.log', f'{stem}.npz'])
            text = (out / f'{stem}.log').read_text()
            self.assertIn(f'routing {GAIN} (row_gain_reg=3.0, row_gain_balance=1.0, row_gain_lr=0.05, '
                          'row_gain_signal=task)', text)
            self.assertIn('Trials: 10 of the 18 of the run\'s validation set', text)
            self.assertEqual(text.count('rows: sum p^2'), 2 * len(rules))
            self.assertIn('network trained by BPTT', text)
            saved = np.load(out / f'{stem}.npz')
            self.assertEqual(list(saved['rules']), list(rules))
            for rule in rules:
                for name in ('rowlocal_bptt', 'rflo_bptt', 'kept_share', 'concentration', 'one_hot',
                             'channels', 'rows', *(f'rflo_rowlocal_{part}' for part in row_gain_check.PARTS)):
                    self.assertEqual(saved[f'{rule}/{name}'].shape, (2,), (rule, name))
                # float32 weights, float64 gradients: the top layer's row-local is BPTT
                self.assertLess(saved[f'{rule}/rowlocal_bptt'][1], 1e-11)
                self.assertGreater(saved[f'{rule}/rflo_rowlocal_all'][1], 1e-4)
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stdout(io.StringIO()):
                row_gain_check.main([str(run_dir), '--seed', '99', '--output-dir', str(out)])
            self.assertIn('no checkpoint of', str(raised.exception))


if __name__ == '__main__':
    unittest.main()
