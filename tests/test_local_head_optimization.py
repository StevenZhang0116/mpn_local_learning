"""Head-only optimizer rates, schedule ablations, the optimizer choice (Adam or AdamW),
and their CLI/logging surface.

CPU float64 tests include the pre-feature Adam/plateau implementation as an
independent compatibility reference. Run: python -m unittest test_local_head_optimization -v
"""
import contextlib
import copy
import io
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import _bootstrap  # noqa: F401
import mpn
import train_common as tc
import train_mpn
from test_local_readouts import data, make_cfg, make_net


def legacy_optimizer(net, lr, decay):
    """Original runner's optimizer, independent of the production group builder."""
    parameters = [p for p in net.parameters() if p.requires_grad]
    if decay:
        weights = {id(p) for name, p in net._trainable_params().items()
                   if name.startswith('W')}
        weights.update(id(p) for name, p in net._aux_params().items()
                       if name.startswith('head_W'))
        groups = [dict(params=[p for p in parameters if id(p) in weights], weight_decay=decay),
                  dict(params=[p for p in parameters if id(p) not in weights], weight_decay=0.)]
    else:
        groups = parameters
    opt = torch.optim.Adam(groups, lr=lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=.95, patience=30, min_lr=1e-8)
    return opt, sch


class TestHeadOptimizer(unittest.TestCase):
    def test_default_matches_legacy_updates_and_plateau(self):
        x, y, mask, _ = data(B=2, T=3)
        for rule in ('local_direct', 'local_diag_rflo', 'local_exact_rowlocal', 'bptt'):
            for decay in (0., .02):
                with self.subTest(rule=rule, decay=decay):
                    old = make_net(make_cfg(widths=(3, 3), signal='local_readout', rule=rule))
                    new = copy.deepcopy(old)
                    opt_old, sch_old = legacy_optimizer(old, .001, decay)
                    _, opt_new, sch_new = tc.make_optim(new, .001, weight_decay=decay)
                    # Force a plateau reduction while exercising real gradients,
                    # Adam moments, auxiliary heads, and weight/bias decay.
                    for step in range(34):
                        for net, opt, sch in ((old, opt_old, sch_old), (new, opt_new, sch_new)):
                            opt.zero_grad()
                            net.sequence_gradients(x, y, mask)
                            opt.step()
                            sch.step(1. + step)
                    self.assertLess(opt_new.param_groups[0]['lr'], .001)
                    self.assertEqual([g['lr'] for g in opt_old.param_groups],
                                     [g['lr'] for g in opt_new.param_groups])
                    for a, b in zip(old.parameters(), new.parameters()):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_multiplier_changes_only_head_step_including_bias_and_decay(self):
        x, y, mask, _ = data(B=2, T=3)
        for rule in ('local_direct', 'local_diag_rflo', 'local_exact_rowlocal'):
            for signal in ('local_readout', 'mixed'):
                for decay in (0., .02):
                    with self.subTest(rule=rule, signal=signal, decay=decay):
                        normal = make_net(make_cfg(widths=(3, 3), signal=signal, rule=rule))
                        faster = copy.deepcopy(normal)
                        initial = {name: p.detach().clone() for name, p in normal.named_parameters()}
                        optimizers = []
                        for net, multiplier in ((normal, 1.), (faster, 3.)):
                            trainable, opt, sch = tc.make_optim(
                                net, .001, weight_decay=decay, head_lr_mult=multiplier,
                                lr_schedule='constant')
                            self.assertIsNone(sch)
                            ids = [id(p) for g in opt.param_groups for p in g['params']]
                            self.assertEqual(len(ids), len(set(ids)))
                            self.assertEqual(set(ids), {id(p) for p in trainable})
                            expected_weights = {id(p) for name, p in net._trainable_params().items()
                                                if name.startswith('W')}
                            expected_weights.update(id(p) for name, p in net._aux_params().items()
                                                    if name.startswith('head_W'))
                            for group in opt.param_groups:
                                for p in group['params']:
                                    self.assertEqual(group['weight_decay'],
                                                     decay if id(p) in expected_weights else 0.)
                            opt.zero_grad()
                            net.sequence_gradients(x, y, mask)
                            optimizers.append(opt)
                        # A learning-rate option must NOT scale any loss/signal/gradient.
                        for a, b in zip(normal.parameters(), faster.parameters()):
                            if a.grad is not None:
                                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
                        for opt in optimizers:
                            opt.step()
                        for (name, a), (_, b) in zip(normal.named_parameters(), faster.named_parameters()):
                            if name.startswith('head_'):
                                torch.testing.assert_close(
                                    b - initial[name], 3 * (a - initial[name]), rtol=1e-10, atol=1e-15)
                            else:
                                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_bptt_ignores_head_multiplier_over_multiple_updates(self):
        baseline = make_net(make_cfg(signal='local_readout', rule='bptt'))
        changed = copy.deepcopy(baseline)
        opts = [tc.make_optim(n, .001, weight_decay=.02, head_lr_mult=m)[1]
                for n, m in ((baseline, 1.), (changed, 3.))]
        initial_heads = {k: p.detach().clone() for k, p in changed._aux_params().items()}
        for step in range(4):
            x, y, mask, _ = data(B=2, T=4, seed=step)
            for net, opt in zip((baseline, changed), opts):
                opt.zero_grad()
                net.sequence_gradients(x, y, mask)
                opt.step()
        for a, b in zip(baseline.parameters(), changed.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for name, p in changed._aux_params().items():
            torch.testing.assert_close(p, initial_heads[name], rtol=0, atol=0)
            self.assertIsNone(p.grad)
            self.assertNotIn(p, opts[1].state)
        rates = tc.learning_rate_snapshot(changed, opts[1])
        self.assertFalse(any(k.startswith('head_') for k in rates))
        self.assertEqual(set(rates.values()), {.001})

    def test_no_head_models_ignore_multiplier(self):
        for signal, widths in (('global', (3, 3)), ('local_readout', (3,))):
            with self.subTest(signal=signal, widths=widths):
                net = make_net(make_cfg(widths=widths, signal=signal))
                _, opt, _ = tc.make_optim(net, .001, head_lr_mult=3.)
                self.assertEqual(len(opt.param_groups), 1)
                self.assertEqual(set(tc.learning_rate_snapshot(net, opt).values()), {.001})

    def test_schedule_is_explicit_and_plateau_schedules_both_roles(self):
        for schedule in ('plateau', 'constant'):
            net = make_net(make_cfg(signal='local_readout'))
            _, opt, sch = tc.make_optim(net, .001, head_lr_mult=3., lr_schedule=schedule)
            for step in range(34):
                opt.zero_grad()
                for p in net.parameters():
                    if p.requires_grad:
                        p.grad = torch.ones_like(p)
                opt.step()
                if sch is not None:
                    sch.step(1. + step)
            factor = .95 if schedule == 'plateau' else 1.
            rates = tc.learning_rate_snapshot(net, opt)
            for name, rate in rates.items():
                self.assertAlmostEqual(rate, .001 * factor * (3 if name.startswith('head_') else 1))
            if sch is not None:
                np.testing.assert_allclose(sch.min_lrs, [1e-8, 3e-8], rtol=1e-15, atol=0)


class TestOptimizationSurface(unittest.TestCase):
    def test_defaults_validation_and_run_id(self):
        args = train_mpn._parse_args([])
        self.assertEqual(args.lr, train_mpn.LR)
        self.assertEqual(args.head_lr_mult, 1.)
        self.assertEqual(args.lr_schedule, 'plateau')
        for flag in ('--lr', '--head-lr-mult'):
            for value in ('0', '-1', 'nan', 'inf'):
                with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        train_mpn._parse_args([f'{flag}={value}'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            train_mpn._parse_args(['--lr-schedule', 'invalid'])
        with self.assertRaises(ValueError):
            tc.validate_optim_options(.001, float('nan'), 'plateau')
        with self.assertRaises(ValueError):
            tc.validate_optim_options(1e308, 10., 'constant')
        with patch.dict(train_mpn.__dict__):
            base = train_mpn._cfg().run_id
            train_mpn.HEAD_LR_MULT = 3.
            head = train_mpn._cfg().run_id
            train_mpn.LR_SCHEDULE = 'constant'
            schedule = train_mpn._cfg().run_id
            self.assertEqual(len({base, head, schedule}), 3)
            self.assertEqual(train_mpn._cfg().run_id, schedule)

    def test_cli_wiring_and_config_npz_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            def inspect(cfg):
                self.assertEqual((cfg.lr, cfg.head_lr_mult, cfg.lr_schedule), (.002, 3., 'constant'))
                self.assertEqual(cfg.build_params()[1]['lr_schedule'], 'constant')
                cfg.fig_dir = cfg.ckpt_dir = directory
                cfg.n_runs = 1
                path = tc.save_config(cfg, str(Path(directory) / 'config.json'))
                record = json.loads(Path(path).read_text())
                self.assertEqual(record['head_lr_mult'], 3.)
                self.assertEqual(record['lr_schedule'], 'constant')
                self.assertEqual(record['train_params']['lr_schedule'], 'constant')
                cfg.rules_to_run = ['local_direct']
                runs = {'local_direct': {'train': [[.1]], 'valid': [[.2]]}}
                agg = {'local_direct': {split: {'mean': [.1], 'std': [0.]}
                                       for split in ('train', 'valid')}}
                path = str(Path(directory) / 'data.npz')
                tc.save_plot_data(cfg, [0], runs, agg, path=path)
                with np.load(path, allow_pickle=True) as saved:
                    self.assertEqual(float(saved['head_lr_mult']), 3.)
                    self.assertEqual(str(saved['lr_schedule']), 'constant')

            command = ['train_mpn.py', '--hidden', '3', '3', '--learning-signal', 'local_readout',
                       '--lr', '.002', '--head-lr-mult', '3', '--lr-schedule', 'constant']
            with patch.dict(train_mpn.__dict__), patch.object(sys, 'argv', command), \
                    patch.object(tc, 'run_experiment', side_effect=inspect) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                train_mpn.main()
                run.assert_called_once()

    def test_runner_logs_rates_and_heads_and_saves_reloadable_checkpoint(self):
        x, y, mask, _ = data(B=2, T=3)
        params = make_cfg(widths=(3, 3, 3), signal='local_readout', rule='bptt', bias='match')
        cfg = train_mpn._cfg()
        cfg.rules_to_run = ['local_direct', 'local_diag_rflo', 'local_exact_rowlocal', 'bptt']
        cfg.learning_signal, cfg.input_mode, cfg.cross_layer_steps = 'local_readout', 'match', 0
        cfg.lr, cfg.head_lr_mult, cfg.lr_schedule = .001, 3., 'constant'
        cfg.input_normalize, cfg.log_grad_align, cfg.save_nets = False, False, True
        cfg.n_datasets, cfg.batch = 2, 2
        cfg.device, cfg.dtype = torch.device('cpu'), torch.double
        cfg.build_params = lambda: ({}, {}, copy.deepcopy(params))
        cfg.net_factory = lambda p, verbose: mpn.DeepMultiPlasticNet(p, verbose=False)
        cfg.task = SimpleNamespace(
            init_params=lambda *p: p, valid_batch=lambda *args: (x, y, mask),
            train_batch=lambda *args: (x, y, mask), loss_and_grad=None,
            accuracy=lambda net, out, labels, m, inputs, isvalid=False:
                float(-((out - labels) * m).pow(2).mean()))
        with tempfile.TemporaryDirectory() as directory:
            cfg.ckpt_dir = cfg.fig_dir = directory
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                tc.run_seed(cfg, 13, [0, 1])
            lines = log.getvalue().splitlines()
            # One lr(next) line per rule per recorded step; the three local rules
            # report their head group at 3x the base rate, bptt has no active head.
            rate_lines = [line for line in lines if 'lr(next)' in line]
            self.assertEqual(len(rate_lines), 8)
            for line in rate_lines:
                self.assertIn('W_in=1.00e-03', line)
                self.assertIn('W_output=1.00e-03', line)
            self.assertEqual(sum('head_W0=3.00e-03' in line for line in rate_lines), 6)
            self.assertEqual(sum('head_W0=' in line for line in rate_lines), 6)
            self.assertEqual(sum('head0: acc' in line for line in lines), 6)
            for rule in cfg.rules_to_run:
                path = tc.ckpt_path(cfg, rule, 13)
                checkpoint = torch.load(path, weights_only=False)
                self.assertEqual(checkpoint['head_lr_mult'], 3.)
                self.assertEqual(checkpoint['lr_schedule'], 'constant')
                rates = checkpoint['learning_rates']
                self.assertEqual(rates['W_in'], .001)
                self.assertEqual(rates['W_output'], .001)
                self.assertEqual('head_W0' in rates, rule != 'bptt')
                if rule != 'bptt':
                    self.assertEqual(rates['head_W0'], .003)
                with contextlib.redirect_stdout(io.StringIO()):
                    loaded = train_mpn.load_net(path, device=torch.device('cpu'), dtype=torch.double)
                self.assertEqual(loaded.learning_rule, rule)
                self.assertEqual(len(loaded._head_names), 2)


def named_parameters(net):
    """Every trainable tensor under the name the optimizer groups it by."""
    return {**net._trainable_params(), **net._aux_params()}


def toy_runner_cfg(params, batch):
    """The script's config around a tiny CPU net and one fixed batch."""
    cfg = train_mpn._cfg()
    cfg.learning_signal, cfg.input_mode, cfg.cross_layer_steps = 'global', 'match', 0
    cfg.input_normalize, cfg.log_grad_align, cfg.save_nets = False, False, True
    cfg.n_datasets, cfg.batch = 2, 2
    cfg.device, cfg.dtype = torch.device('cpu'), torch.double
    cfg.net_factory = lambda p, verbose: mpn.DeepMultiPlasticNet(p, verbose=False)
    cfg.build_params = lambda: ({}, {'weight_reg': 'L2', 'reg_lambda': .05}, copy.deepcopy(params))
    cfg.task = SimpleNamespace(
        init_params=lambda *p: p, valid_batch=lambda *args: batch,
        train_batch=lambda *args: batch, loss_and_grad=None,
        accuracy=lambda net, out, labels, m, inputs, isvalid=False:
            float(-((out - labels) * m).pow(2).mean()))
    return cfg


class TestValidationAtRecordSteps(unittest.TestCase):
    """The held-out set is scored at the record steps only, under either schedule, and
    the plateau scheduler sees the validation loss once per record."""

    def run_loop(self, schedule, record_steps, steps=7, never_better=False):
        x, y, mask, _ = data(B=2, T=3)
        cfg = toy_runner_cfg(make_cfg(widths=(3, 3), rule='bptt'), (x, y, mask))
        cfg.rules_to_run = ['local_diag_rflo', 'bptt']
        cfg.lr, cfg.lr_schedule, cfg.lr_patience, cfg.lr_factor = .001, schedule, 1, .5
        cfg.n_datasets, cfg.save_nets = steps, False
        built, inner = [], tc.make_optim

        def make_optim(*args, **kwargs):
            trainable, opt, sch = inner(*args, **kwargs)
            if sch is not None:
                if never_better:
                    sch.best = -float('inf')      # no validation loss is a new best
                sch.step = Mock(wraps=sch.step)
            built.append((opt, sch))
            return trainable, opt, sch

        with patch.object(tc, 'eval_outputs_chunked', wraps=tc.eval_outputs_chunked) as forward, \
                patch.object(tc, 'make_optim', make_optim), \
                contextlib.redirect_stdout(io.StringIO()):
            curves, _ = tc.run_seed(cfg, 13, record_steps)
        return forward.call_count, built, curves

    def test_held_out_forward_runs_once_per_rule_per_record(self):
        for schedule in ('plateau', 'constant'):
            with self.subTest(schedule=schedule):
                forwards, built, curves = self.run_loop(schedule, [0, 3, 6])
                self.assertEqual(forwards, 3 * 2)                  # 3 records, 2 rules
                for rule in ('local_diag_rflo', 'bptt'):
                    self.assertEqual(len(curves[rule]['valid']), 3)
                for _, sch in built:
                    if schedule == 'plateau':
                        self.assertEqual(sch.step.call_count, 3)
                    else:
                        self.assertIsNone(sch)
                # No record, no held-out forward: the seven updates still run.
                forwards, built, curves = self.run_loop(schedule, [])
                self.assertEqual(forwards, 0)
                self.assertEqual(curves['bptt']['valid'], [])

    def test_plateau_patience_counts_records(self):
        # Patience 1, factor 0.5, and a scheduler that never sees a new best: the rate
        # halves at every second call. Three records in seven steps give one halving;
        # a call after each of the seven steps would give three.
        _, built, _ = self.run_loop('plateau', [0, 3, 6], never_better=True)
        self.assertEqual(len(built), 2)
        for opt, sch in built:
            self.assertEqual(sch.step.call_count, 3)
            self.assertAlmostEqual(opt.param_groups[0]['lr'], .001 * .5, places=15)
        _, built, _ = self.run_loop('plateau', list(range(7)), never_better=True)
        for opt, _ in built:
            self.assertAlmostEqual(opt.param_groups[0]['lr'], .001 * .5 ** 3, places=15)


class TestOptimizerChoice(unittest.TestCase):
    def make(self, rule='local_diag_rflo'):
        return make_net(make_cfg(widths=(3, 3), signal='local_readout', rule=rule))

    def test_adam_is_the_default_and_bad_options_are_rejected(self):
        net = self.make()
        self.assertEqual(tc.OPTIMIZERS, ('adam', 'adamw'))
        self.assertIs(type(tc.make_optim(net, .001)[1]), torch.optim.Adam)
        self.assertIs(type(tc.make_optim(net, .001, optimizer='adam')[1]), torch.optim.Adam)
        self.assertIs(type(tc.make_optim(net, .001, optimizer='adamw')[1]), torch.optim.AdamW)
        # No coefficient means no decay on any group, PyTorch's AdamW default included.
        for optimizer in tc.OPTIMIZERS:
            _, opt, _ = tc.make_optim(net, .001, head_lr_mult=3., optimizer=optimizer)
            self.assertTrue(all(group['weight_decay'] == 0 for group in opt.param_groups))
        for bad in ({'optimizer': 'sgd'}, {'optimizer': 'AdamW'}, {'weight_decay': -1e-3},
                    {'weight_decay': float('nan')}, {'weight_decay': float('inf')}):
            with self.subTest(**bad), self.assertRaises(ValueError):
                tc.make_optim(net, .001, **bad)

    def test_adamw_without_decay_makes_adam_updates(self):
        x, y, mask, _ = data(B=2, T=3)
        for rule in ('local_diag_rflo', 'bptt'):
            with self.subTest(rule=rule):
                nets = [self.make(rule), self.make(rule)]
                optimizers = [tc.make_optim(net, .001, lr_schedule='constant', optimizer=name)[1]
                              for net, name in zip(nets, tc.OPTIMIZERS)]
                for _ in range(5):
                    for net, opt in zip(nets, optimizers):
                        opt.zero_grad()
                        net.sequence_gradients(x, y, mask)
                        opt.step()
                for adam, adamw in zip(nets[0].parameters(), nets[1].parameters()):
                    torch.testing.assert_close(adam, adamw, rtol=1e-12, atol=0)

    def test_decay_is_decoupled_under_adamw_coupled_under_adam_and_spares_biases(self):
        # Zero gradients isolate the decay: Adam's step on the task gradient is then zero.
        lr, decay = .01, .1
        for optimizer, multiplier in product(tc.OPTIMIZERS, (1., 3.)):
            with self.subTest(optimizer=optimizer, multiplier=multiplier):
                net = self.make()
                start = {name: parameter.detach().clone()
                         for name, parameter in named_parameters(net).items()}
                trainable, opt, _ = tc.make_optim(
                    net, lr, weight_decay=decay, head_lr_mult=multiplier,
                    lr_schedule='constant', optimizer=optimizer)
                self.assertEqual({id(parameter) for parameter in trainable},
                                 {id(parameter) for parameter in named_parameters(net).values()})
                for parameter in trainable:
                    parameter.grad = torch.zeros_like(parameter)
                opt.step()
                self.assertTrue(any(name.startswith('head_W') for name in start))
                for name, parameter in named_parameters(net).items():
                    rate = lr * (multiplier if name.startswith('head_') else 1.)
                    if not name.startswith(('W', 'head_W')):
                        expected = start[name]                           # a bias
                    elif optimizer == 'adamw':
                        expected = start[name] * (1 - rate * decay)      # W <- W - lr*decay*W
                    else:
                        # Coupled: the decay is a gradient, and Adam's first step on a
                        # gradient g is lr * g / (|g| + eps), about lr whatever the weight.
                        gradient = decay * start[name]
                        expected = start[name] - rate * gradient / (gradient.abs() + 1e-8)
                    torch.testing.assert_close(parameter.detach(), expected, rtol=1e-9, atol=1e-12)

    def test_cli_default_decay_follows_the_optimizer(self):
        cases = (([], 'adam', 0.),
                 (['--weight-decay', '1e-4'], 'adam', 1e-4),
                 (['--optimizer', 'adamw'], 'adamw', tc.ADAMW_WEIGHT_DECAY),
                 (['--optimizer', 'adamw', '--weight-decay', '0'], 'adamw', 0.),
                 (['--optimizer', 'adamw', '--weight-decay', '.05'], 'adamw', .05))
        self.assertEqual(tc.ADAMW_WEIGHT_DECAY, torch.optim.AdamW([torch.zeros(1)]).defaults['weight_decay'])
        for flags, optimizer, decay in cases:
            with self.subTest(flags=flags):
                args = train_mpn._parse_args(flags)
                self.assertEqual((args.optimizer, args.weight_decay), (optimizer, decay))
        for flags in (['--optimizer', 'sgd'], ['--weight-decay', '-1'], ['--weight-decay', 'nan']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    train_mpn._parse_args(flags)
        with patch.dict(train_mpn.__dict__):
            adam = train_mpn._cfg()
            train_mpn.OPTIMIZER = 'adamw'
            adamw = train_mpn._cfg()
            self.assertEqual((adam.optimizer, adamw.optimizer), ('adam', 'adamw'))
            self.assertNotEqual(adam.run_id, adamw.run_id)

    def test_cli_reaches_the_config_and_the_saved_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            def inspect(cfg):
                self.assertEqual(cfg.optimizer, 'adamw')
                train_params = cfg.build_params()[1]
                self.assertEqual((train_params['optimizer'], train_params['weight_reg'],
                                  train_params['reg_lambda']), ('adamw', 'L2', .05))
                self.assertIn('_opt-adamw', tc.param_tag(cfg))
                cfg.fig_dir = cfg.ckpt_dir = directory
                cfg.n_runs = 1
                path = tc.save_config(cfg, str(Path(directory) / 'config.json'))
                record = json.loads(Path(path).read_text())
                self.assertEqual(record['optimizer'], 'adamw')
                self.assertEqual(record['train_params']['optimizer'], 'adamw')
                self.assertEqual(record['train_params']['reg_lambda'], .05)
                cfg.rules_to_run = ['local_direct']
                runs = {'local_direct': {'train': [[.1]], 'valid': [[.2]]}}
                agg = {'local_direct': {split: {'mean': [.1], 'std': [0.]}
                                       for split in ('train', 'valid')}}
                path = str(Path(directory) / 'data.npz')
                tc.save_plot_data(cfg, [0], runs, agg, path=path)
                with np.load(path, allow_pickle=True) as saved:
                    self.assertEqual(str(saved['optimizer']), 'adamw')

            command = ['train_mpn.py', '--hidden', '3', '3', '--optimizer', 'adamw',
                       '--weight-decay', '.05']
            with patch.dict(train_mpn.__dict__), patch.object(sys, 'argv', command), \
                    patch.object(tc, 'run_experiment', side_effect=inspect) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                train_mpn.main()
                run.assert_called_once()
        self.assertNotIn('_opt-', tc.param_tag(train_mpn._cfg()))

    def test_runner_builds_the_chosen_optimizer_and_records_it(self):
        x, y, mask, _ = data(B=2, T=3)
        for optimizer, note in (('adamw', 'AdamW decoupled decay'), ('adam', 'Adam coupled decay')):
            with self.subTest(optimizer=optimizer), tempfile.TemporaryDirectory() as directory:
                cfg = toy_runner_cfg(make_cfg(widths=(3, 3), rule='bptt'), (x, y, mask))
                cfg.rules_to_run = ['local_diag_rflo', 'bptt']
                cfg.lr, cfg.lr_schedule, cfg.optimizer = .001, 'constant', optimizer
                cfg.ckpt_dir = cfg.fig_dir = directory
                log = io.StringIO()
                with patch.object(tc, 'make_optim', wraps=tc.make_optim) as factory, \
                        contextlib.redirect_stdout(log):
                    tc.run_seed(cfg, 13, [0, 1])
                self.assertEqual(factory.call_count, 2)
                for call in factory.call_args_list:
                    self.assertEqual((call.kwargs['optimizer'], call.kwargs['weight_decay']),
                                     (optimizer, .05))
                self.assertIn(note, log.getvalue())
                for rule in cfg.rules_to_run:
                    checkpoint = torch.load(tc.ckpt_path(cfg, rule, 13), weights_only=False)
                    self.assertEqual(checkpoint['optimizer'], optimizer)


if __name__ == '__main__':
    unittest.main()
