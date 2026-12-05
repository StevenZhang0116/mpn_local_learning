"""The co-activation penalty on what each MP layer reads (core/mpn.py coactivation,
DeepMultiPlasticNet coactivation_reg, train_mpn.py --coactivation-reg): the measure and its
closed-form gradient; which steps of a trial it covers; that BPTT differentiates the task
loss plus the penalty (finite differences); that the local rules receive it exactly where
they are exact for the task loss (no plasticity; row-local below a stack without
plasticity; the top layer; the one-step correction at two steps); that leaving it off, or
at zero, changes no gradient; that it lowers what it measures; and what the option
selects, records, logs and refuses."""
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
import mpn_chains  # noqa: E402
import train_common as tc  # noqa: E402
import train_mpn  # noqa: E402
from embedding_credit_paths import training_config  # noqa: E402


LOCAL_RULES = ('local_exact_rowlocal', 'local_diag_rflo', 'local_direct')
CPU = torch.device('cpu')


def build(reg=0.7, widths=(4, 4), residual=False, input_mode='match', cross=0, norm='none',
          eta=(0.6, 0.4), seed=11, net_class=mpn.DeepMultiPlasticNet, **overrides):
    """A small deep net in float64: 3 inputs, an embedding of the first width, 2 outputs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = dict(net_type='dmpn', n_neurons=[3, *widths, 2], dt=1, activation='tanh',
               output_matrix='', output_bias=True, input_layer_add=True,
               input_layer_add_trainable=True, input_layer_bias=True, linear_embed=widths[0],
               input_init_type='xavier', learning_rule='bptt', feedback_mode='exact_spatial',
               input_mode=input_mode, cross_layer_steps=cross, mp_residual=residual,
               mp_input_norm=norm,
               ml_params=dict(bias=True, mp_type='mult', m_update_type='hebb_assoc',
                              m_activation='linear', modulation_bounds=False,
                              eta_type='scalar', eta_train=False, lam_type='scalar',
                              lam_train=False, m_time_scale=10, local_bias_mode='exact'))
    if reg is not None:
        cfg['coactivation_reg'] = reg
    cfg.update(overrides)
    with contextlib.redirect_stdout(io.StringIO()):
        net = net_class(cfg, verbose=False).double()
    with torch.no_grad():
        for layer, rate in zip(net.mp_layers, eta):
            layer.eta.fill_(rate)
            layer.lam.fill_(.8)
            layer.M_init.uniform_(-.1, .1)
    return net


def batch(B=4, T=5, scored=(2, 4), seed=5):
    """(inputs, labels, mask) with the mask on the `scored` steps of every trial."""
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(B, T, 3, generator=generator, dtype=torch.double)
    labels = torch.randn(B, T, 2, generator=generator, dtype=torch.double)
    mask = torch.zeros(B, T, 2, dtype=torch.double)
    mask[:, list(scored)] = 1
    return inputs, labels, mask


def local(net, rule, data, **loss):
    net.learning_rule = rule
    with contextlib.redirect_stdout(io.StringIO()):
        return net._grads_for_rule(rule, *data, **loss)


def gap(first, second, names):
    """Largest difference over the named gradients, relative to the larger of the two."""
    return max(float((first[name] - second[name]).abs().max()
                     / torch.maximum(first[name].abs().max(), second[name].abs().max()).clamp_min(1e-300))
               for name in names)


class TestMeasure(unittest.TestCase):
    def test_values(self):
        d = 5
        self.assertEqual(float(mpn.coactivation(torch.zeros(d, dtype=torch.double))), 0.0)
        one = torch.zeros(d, dtype=torch.double)
        one[2] = -3.0
        self.assertEqual(float(mpn.coactivation(one)), 0.0)
        equal = torch.ones(d, dtype=torch.double)
        self.assertAlmostEqual(float(mpn.coactivation(equal)), 1 - 1 / d, places=6)
        # not a matter of scale, down to activities far above sqrt(eps)
        self.assertAlmostEqual(float(mpn.coactivation(100 * equal)), 1 - 1 / d, places=9)
        self.assertAlmostEqual(float(mpn.coactivation(.1 * equal)), 1 - 1 / d, places=4)

    def test_one_minus_r_is_at_most_the_largest_share(self):
        torch.manual_seed(0)
        x = torch.randn(200, 7, dtype=torch.double) * torch.rand(200, 7, dtype=torch.double) ** 4
        share = (x * x).amax(-1) / (x * x).sum(-1)
        self.assertTrue(bool((1 - mpn.coactivation(x, eps=0.0) <= share + 1e-12).all()))

    def test_closed_form_gradient(self):
        torch.manual_seed(1)
        scales = torch.tensor([1e-5, 1e-3, 1e-1, 1.0, 30.0], dtype=torch.double)
        x = (torch.randn(5, 6, 8, dtype=torch.double) * scales[:, None, None]).requires_grad_()
        value, grad = mpn.coactivation_and_grad(x.detach())
        reference = mpn.coactivation(x)
        torch.testing.assert_close(value, reference.detach(), rtol=1e-12, atol=1e-15)
        torch.testing.assert_close(grad, torch.autograd.grad(reference.sum(), x)[0],
                                   rtol=1e-10, atol=1e-12)

    def test_gradient_stays_bounded_as_the_activity_vanishes(self):
        torch.manual_seed(2)
        direction = torch.randn(6, dtype=torch.double)
        norms = [float(mpn.coactivation_and_grad(scale * direction)[1].norm())
                 for scale in (1e-12, 1e-9, 1e-6, 1e-3, 1.0)]
        self.assertTrue(all(np.isfinite(norms)))
        self.assertLess(max(norms), 4 / mpn.COACTIVATION_EPS ** .5)
        self.assertLess(norms[0], 1e-6)       # and it vanishes at zero activity
        value, grad = mpn.coactivation_and_grad(torch.zeros(6, dtype=torch.double))
        self.assertEqual((float(value), float(grad.abs().max())), (0.0, 0.0))


class TestSteps(unittest.TestCase):
    def test_steps_before_the_last_scored_one(self):
        net = build()
        mask = torch.zeros(4, 6, 2, dtype=torch.double)
        mask[0, 5] = 1                # scored at the last step: steps 0..4
        mask[1, 2, 0] = .25           # one channel, a fractional weight
        mask[1, 4, 1] = 1             # the later of two scored steps: steps 0..3
        mask[3, 0] = 1                # scored at the first step: nothing before it
        weights, count = net._coactivation_steps(mask)      # trial 2 is never scored
        self.assertEqual(weights.tolist(), [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0],
                                            [0] * 6, [0] * 6])
        self.assertEqual(float(count), 9.0)

    def test_nothing_to_cover(self):
        data = batch(scored=(0,))
        for rule in ('bptt', *LOCAL_RULES):
            with self.subTest(rule=rule):
                with_penalty = local(build(reg=3.0), rule, data)
                without = local(build(reg=None), rule, data)
                self.assertEqual(with_penalty['coactivation'].tolist(), [0.0, 0.0])
                for name in without:
                    self.assertTrue(torch.equal(with_penalty[name], without[name]), name)


@torch.no_grad()
def objective(net, data, reg):
    """Task loss + reg * mean R, written out trial by trial. Returns (objective, task loss,
    per-layer mean R)."""
    inputs, labels, mask = data
    B, T, _ = inputs.shape
    L = len(net.mp_layers)
    net.reset_state(B=B)
    outputs, sums, terms = [], [0.0] * L, 0
    for t in range(T):
        output, streams, _ = net.network_step(inputs[:, t], seq_idx=t)
        outputs.append(output)
        for b in range(B):
            scored = [s for s in range(T) if float(mask[b, s].abs().sum()) > 0]
            if scored and t < scored[-1]:
                terms += 1
                for n in range(L):
                    q = streams[n][b] ** 2
                    sums[n] += float((q.sum() ** 2 - (q * q).sum()) / (q.sum() + mpn.COACTIVATION_EPS) ** 2)
    outputs = torch.stack(outputs, dim=1)
    task = float(((mask * outputs - mask * labels) ** 2).sum() / outputs.numel())
    means = [value / max(terms, 1) for value in sums]
    return task + reg * sum(means) / L, task, means


class TestGradients(unittest.TestCase):
    def test_bptt_differentiates_the_task_loss_plus_the_penalty(self):
        reg, step = 0.7, 1e-6
        for residual in (False, True):
            net, data = build(reg=reg, residual=residual), batch()
            result = net.bptt_gradients(*data)
            total, task, means = objective(net, data, reg)
            self.assertAlmostEqual(float(result['loss']), task, places=12)
            torch.testing.assert_close(result['coactivation'],
                                       torch.tensor(means, dtype=torch.double), rtol=1e-10, atol=0)
            self.assertGreater(min(means), .2)        # a dense input, far from one component
            generator = torch.Generator().manual_seed(3)
            for name, parameter in net._trainable_params().items():
                flat = parameter.data.view(-1)
                for index in torch.randint(flat.numel(), (3,), generator=generator).tolist():
                    kept = float(flat[index])
                    flat[index] = kept + step
                    above = objective(net, data, reg)[0]
                    flat[index] = kept - step
                    below = objective(net, data, reg)[0]
                    flat[index] = kept
                    with self.subTest(residual=residual, name=name, index=index):
                        self.assertAlmostEqual((above - below) / (2 * step),
                                               float(result[name].view(-1)[index]), delta=2e-8)
            plain = build(reg=None, residual=residual).bptt_gradients(*data)
            self.assertGreater(gap(result, plain, ('W_in', 'W')), 1e-3)     # the penalty is not negligible

    def test_off_and_zero_leave_every_gradient_as_it_was(self):
        data = batch()
        for input_mode in ('match', 'diag_mtrace'):
            for rule in ('bptt', *LOCAL_RULES):
                with self.subTest(rule=rule, input_mode=input_mode):
                    off = local(build(reg=None, input_mode=input_mode), rule, data)
                    zero = local(build(reg=0.0, input_mode=input_mode), rule, data)
                    self.assertNotIn('coactivation', off)
                    self.assertEqual(set(zero) - set(off), {'coactivation'})
                    for name in off:
                        self.assertTrue(torch.equal(off[name], zero[name]), name)
                    torch.testing.assert_close(zero['coactivation'],
                                               torch.tensor(objective(build(), data, 0.0)[2], dtype=torch.double),
                                               rtol=1e-10, atol=0)

    def test_local_rules_are_exact_without_plasticity(self):
        # With eta = 0 the memories do not depend on the weights, every credit path is
        # same-time, and each local rule gives the BPTT gradient of the task loss. The
        # penalty has to keep that: it enters at every boundary and descends from there.
        cases = [dict(residual=residual, input_mode=input_mode, norm=norm, widths=widths)
                 for residual in (False, True) for input_mode in ('match', 'diag_mtrace')
                 for norm in ('none', 'rms') for widths in ((4, 4), (4, 4, 4))
                 if not (norm == 'rms' and input_mode == 'diag_mtrace')]
        losses = ({}, {'loss_and_grad': mpn.masked_cross_entropy_loss_and_grad})
        for case in cases:
            for loss in losses:
                data = batch(scored=(4,)) if loss else batch()
                if loss:      # the cross-entropy takes one-hot labels
                    data = (data[0], torch.nn.functional.one_hot(data[1].argmax(-1), 2).double(), data[2])
                net = build(reg=0.9, eta=(0.0,) * len(case['widths']), **case)
                reference = net.bptt_gradients(*data, **loss)
                names = list(net._trainable_params())
                for rule in LOCAL_RULES:
                    with self.subTest(rule=rule, loss=bool(loss), **case):
                        result = local(net, rule, data, **loss)
                        self.assertLess(gap(result, reference, names), 1e-9)
                        torch.testing.assert_close(result['coactivation'], reference['coactivation'],
                                                   rtol=1e-10, atol=0)
                plain = build(reg=None, eta=(0.0,) * len(case['widths']), **case)
                self.assertGreater(gap(reference, plain.bptt_gradients(*data, **loss), ('W_in',)), 1e-3)

    def test_row_local_is_exact_below_layers_without_plasticity(self):
        # Plasticity in the first MP layer alone: its own history is the only temporal
        # path, which the row-local trace keeps, for the task loss and for the penalty on
        # the stream this layer produces. The diagonal trace drops part of that history.
        for residual in (False, True):
            net, data = build(reg=0.9, widths=(4, 4, 4), eta=(0.6, 0.0, 0.0), residual=residual), batch()
            reference = net.bptt_gradients(*data)
            names = ('W', 'b', 'W1', 'b1', 'W2', 'b2', 'W_output', 'b_output')
            with self.subTest(residual=residual):
                self.assertLess(gap(local(net, 'local_exact_rowlocal', data), reference, names), 1e-9)
                self.assertGreater(gap(local(net, 'local_diag_rflo', data), reference, ('W',)), 1e-4)

    def test_top_layer_stays_exact(self):
        net, data = build(reg=0.9, widths=(4, 4, 4), eta=(0.6, 0.5, 0.4)), batch()
        reference = net.bptt_gradients(*data)
        result = local(net, 'local_exact_rowlocal', data)
        self.assertLess(gap(result, reference, ('W2', 'b2', 'W_output', 'b_output')), 1e-9)
        self.assertGreater(gap(result, reference, ('W',)), 1e-4)       # a lower layer is a surrogate

    def test_one_step_correction_stays_exact_at_two_steps(self):
        data = batch(T=2, scored=(1,))        # step 0 carries the penalty, step 1 the loss
        names = ('W', 'b', 'W1', 'b1', 'W2', 'b2')
        for residual in (False, True):
            with self.subTest(residual=residual):
                kwargs = dict(reg=0.9, widths=(4, 4, 4), eta=(0.6, 0.5, 0.4), residual=residual)
                corrected = build(cross=1, **kwargs)
                reference = corrected.bptt_gradients(*data)
                self.assertGreater(float(reference['coactivation'].min()), .2)
                self.assertLess(gap(local(corrected, 'local_exact_rowlocal', data), reference, names), 1e-9)
                same_time = build(cross=0, **kwargs)
                self.assertGreater(gap(local(same_time, 'local_exact_rowlocal', data), reference, ('W',)), 1e-4)

    def test_input_mode_exact_takes_the_embedding_from_the_penalized_bptt_pass(self):
        net, data = build(reg=0.9, input_mode='exact'), batch()
        reference = net.bptt_gradients(*data)
        net.learning_rule = 'local_diag_rflo'
        result = net.sequence_gradients(*data)
        for name in ('W_in', 'b_in'):
            self.assertTrue(torch.equal(result[name], reference[name]), name)

    def test_the_penalty_lowers_what_it_measures(self):
        data = batch(B=8)
        for rule in ('bptt', *LOCAL_RULES):
            net = build(reg=5.0)
            net.learning_rule = rule
            optimizer = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=.2)
            measured = []
            for _ in range(60):
                optimizer.zero_grad()
                measured.append(float(net.sequence_gradients(*data)['coactivation'].mean()))
                optimizer.step()
            with self.subTest(rule=rule):
                self.assertLess(measured[-1], measured[0] - .1)


class TestConfiguration(unittest.TestCase):
    def test_what_the_model_refuses(self):
        cases = (dict(reg=-0.1), dict(reg=float('nan')), dict(reg=float('inf')),
                 dict(mp_input_routing='top1_abs'), dict(mp_input_routing='fixed_random_top1'),
                 dict(feedback_mode='layerwise_fa'), dict(feedback_mode='direct_fa'),
                 dict(learning_signal='local_readout'), dict(learning_signal='mixed'),
                 dict(mp_input_routing='fixed_random_top1', net_class=mpn_chains.ChainMultiPlasticNet))
        for case in cases:
            with self.subTest(**{key: str(value) for key, value in case.items()}):
                with self.assertRaisesRegex(ValueError, 'coactivation_reg'):
                    build(**{'reg': 0.5, **case})
                if 'reg' not in case:          # each is a valid network without the penalty
                    build(**{'reg': None, **case})

    def record(self, cfg):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / 'config.json'
            tc.save_config(cfg, str(path))
            return json.loads(path.read_text())

    def config(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = training_config(['--task', 'twohop_K3_d2', '--hidden', '6', '6', '--no-residual',
                                   '--runs', '1', '--seed', '3', '--batch-size', '6', *extra])
        return cfg, cfg.task.init_params(*cfg.build_params())[2]

    def test_option_is_recorded(self):
        with patch.dict(train_mpn.__dict__):
            cfg, net_params = self.config('--coactivation-reg', '0.25')
            self.assertEqual(cfg.coactivation_reg, 0.25)
            self.assertEqual(net_params['coactivation_reg'], 0.25)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cfg.net_factory(net_params, False).coactivation_reg, 0.25)
            self.assertIn('_coact0.25', tc.param_tag(cfg))
            record = self.record(cfg)
            self.assertEqual(record['coactivation_reg'], 0.25)
            self.assertEqual(record['net_params']['coactivation_reg'], 0.25)
            # zero is a setting of its own: measured, not penalized
            cfg, net_params = self.config('--coactivation-reg', '0')
            self.assertEqual((cfg.coactivation_reg, net_params['coactivation_reg']), (0.0, 0.0))
            self.assertIn('_coact0', tc.param_tag(cfg))

    def test_nothing_changes_without_the_option(self):
        with patch.dict(train_mpn.__dict__):
            cfg, net_params = self.config()
            self.assertIsNone(cfg.coactivation_reg)
            self.assertNotIn('coactivation_reg', net_params)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(cfg.net_factory(net_params, False).coactivation_reg)
            self.assertNotIn('coact', tc.param_tag(cfg))
            record = self.record(cfg)
            self.assertNotIn('coactivation_reg', record)
            self.assertNotIn('coactivation_reg', record['net_params'])

    def test_unsupported_options_are_refused_before_a_network_is_built(self):
        cases = ((('--net', 'mpn1'), '--net dmpn'),
                 (('--mp-input-routing', 'top1_abs'), '--mp-input-routing dense'),
                 (('--mp-input-routing', 'fixed_random_top1'), '--mp-input-routing dense'),
                 (('--learning-signal', 'layerwise_fa'), '--learning-signal exact_spatial'),
                 (('--learning-signal', 'local_readout'), '--learning-signal exact_spatial'),
                 (('--dfa',), '--learning-signal exact_spatial'))
        command = ['train_mpn.py', '--task', 'twohop_K3_d2', '--hidden', '6', '6']
        for extra, needed in cases:
            message = io.StringIO()
            with self.subTest(option=' '.join(extra)), \
                    patch.object(sys, 'argv', [*command, '--coactivation-reg', '0.1', *extra]):
                with contextlib.redirect_stderr(message), self.assertRaises(SystemExit):
                    train_mpn._parse_args()
                self.assertIn('--coactivation-reg requires', message.getvalue())
                self.assertIn(needed, message.getvalue())
            with patch.object(sys, 'argv', [*command, *extra]):       # accepted without the option
                self.assertIsNone(train_mpn._parse_args().coactivation_reg)
        for value in ('-0.1', 'nan', 'inf'):
            message = io.StringIO()
            with self.subTest(value=value), \
                    patch.object(sys, 'argv', [*command, f'--coactivation-reg={value}']):
                with contextlib.redirect_stderr(message), self.assertRaises(SystemExit):
                    train_mpn._parse_args()
                self.assertIn('finite and nonnegative', message.getvalue())
        with patch.object(sys, 'argv', [*command, '--coactivation-reg', '0.1', '--mp-input-norm', 'rms',
                                        '--cross-layer-steps', '1']):
            self.assertEqual(train_mpn._parse_args().coactivation_reg, 0.1)

    def train(self, *extra, steps=6):
        rules = ('bptt', 'local_direct', 'local_diag_rflo')
        with patch.dict(train_mpn.__dict__):
            cfg, _ = self.config('--rules', *rules, '--lr-schedule', 'constant', *extra)
            run = dataclasses.replace(cfg, device=CPU, dtype=torch.float64, n_datasets=steps,
                                      metric='loss')        # the curves hold the task loss
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                curves, _ = tc.run_seed(run, cfg.seed, list(range(steps)))
        return rules, curves, log.getvalue()

    def test_training_loop_logs_and_keeps_the_measure(self):
        steps = 6
        rules, curves, log = self.train('--coactivation-reg', '2', steps=steps)
        self.assertEqual(log.count('coactivation  L0='), steps * len(rules))
        for rule in rules:
            for name in ('coactivation_L0', 'coactivation_L1'):
                with self.subTest(rule=rule, name=name):
                    series = np.array(curves[rule][name])
                    self.assertEqual(len(series), steps)
                    self.assertTrue(bool(((series > 0) & (series < 1)).all()))
            self.assertEqual(len(curves[rule]['train']), steps)
        # every rule starts from the same weights and the same batch
        self.assertAlmostEqual(curves['bptt']['coactivation_L0'][0],
                               curves['local_direct']['coactivation_L0'][0], places=12)
        _, plain, plain_log = self.train(steps=steps)
        self.assertNotIn('coactivation', plain_log)
        self.assertFalse(any(name.startswith('coactivation') for rule in rules for name in plain[rule]))
        # measured only: the same training as without the option
        _, measured, _ = self.train('--coactivation-reg', '0', steps=steps)
        for rule in rules:
            for split in ('train', 'valid'):
                self.assertEqual(measured[rule][split], plain[rule][split], (rule, split))
        self.assertNotEqual(curves['bptt']['valid'], plain['bptt']['valid'])       # 2 is not 0


if __name__ == '__main__':
    unittest.main()
