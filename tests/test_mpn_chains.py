"""core/mpn_chains.py and train_mpn.py --mp-chains: ChainMultiPlasticNet against
DeepMultiPlasticNet built from the same train_mpn.py options and seed. The same parameters;
the same outputs; the same gradients for every rule and input mode with the loss at the
last step, at every step (MSE) and at every step but the first (cross-entropy), with one
to three MP layers and with memories at their bound; every other option the chain
computation accepts; the same training curves through train_common's loop; what the flag
selects and records, and that a run without it is untouched; checkpoints loaded as either
class; and a clear refusal of what the chain computation does not cover."""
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
import tasks  # noqa: E402
import top1_chains  # noqa: E402
import train_common as tc  # noqa: E402
import train_mpn  # noqa: E402
from embedding_credit_paths import training_config  # noqa: E402


BASE = ('--net', 'dmpn', '--no-residual', '--mp-input-routing', 'fixed_random_top1',
        '--mp-weight-init-scale', 'active_fanin', '--eta', '0.3', '--lam', '0.99', '--runs', '1')
RULES = ('bptt', 'local_exact_rowlocal', 'local_diag_rflo', 'local_direct')
INPUT_MODES = ('match', 'exact', 'three_factor', 'diag_mtrace', 'paired')
TASKS = ('twohop_K3_d2', 'wh_mid_T12', 'repalt_sym_T12')     # where the loss sits: see the module docstring
CPU = torch.device('cpu')


def config(task_name, widths, extra=(), seed=3):
    """The RunConfig of one train_mpn.py command and what it builds its networks from."""
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = training_config(['--task', task_name, '--hidden', *map(str, widths), *BASE, *extra,
                               '--seed', str(seed)])
    task = cfg.task if cfg.task is not None else tasks.make_task(cfg.ruleset)
    return cfg, task, task.init_params(*cfg.build_params())


def pair(task_name, widths, extra=(), seed=3, batch=5, scale=3.0):
    """(standard network, chain network, a training batch, the task's loss). The embedding is
    scaled up so that memories reach their bound within the trial."""
    with patch.dict(train_mpn.__dict__):
        cfg, task, (task_params, train_params, net_params) = config(task_name, widths, extra, seed)
        nets = []
        for build in (mpn.DeepMultiPlasticNet, mpn_chains.ChainMultiPlasticNet):
            np.random.seed(seed)
            torch.manual_seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                nets.append(build(net_params, verbose=False).double())
            with torch.no_grad():
                nets[-1].W_initial_linear.weight.mul_(scale)
        data = task.train_batch(task_params, train_params, batch, CPU, torch.float64)
    loss = getattr(task, 'loss_and_grad', None)
    return (*nets, data, {} if loss is None else {'loss_and_grad': loss})


def gradients(net, rule, input_mode, data, loss):
    net.learning_rule, net.input_mode = rule, input_mode
    with contextlib.redirect_stdout(io.StringIO()):
        return net.sequence_gradients(*data, **loss)


def largest_gap(first, second):
    """The largest difference over every gradient, the loss and the outputs."""
    assert first.keys() == second.keys(), (sorted(first), sorted(second))
    return max(float((first[name] - second[name]).abs().max()) for name in first)


def compare_rules(case, standard, chain, data, loss, input_modes=INPUT_MODES, **labels):
    for input_mode in input_modes:
        for rule in RULES:
            with case.subTest(rule=rule, input_mode=input_mode, **labels):
                if input_mode == 'paired' and rule == 'local_exact_rowlocal':
                    for net in (standard, chain):       # no pairing is defined for this rule
                        with case.assertRaises(ValueError):
                            gradients(net, rule, input_mode, data, loss)
                    continue
                reference = gradients(standard, rule, input_mode, data, loss)
                case.assertLess(largest_gap(reference, gradients(chain, rule, input_mode, data, loss)), 1e-9)
                # the two classes fill .grad alike, and only on the entries the routing uses
                for (name, p), q in zip(standard.named_parameters(), chain.parameters()):
                    case.assertLess(float((p.grad - q.grad).abs().max()), 1e-9, name)


class TestChainNetwork(unittest.TestCase):
    def test_parameters_are_the_standard_ones(self):
        standard, chain, _, _ = pair('twohop_K3_d2', (10, 10))
        self.assertIsInstance(chain, mpn.DeepMultiPlasticNet)
        first, second = standard.state_dict(), chain.state_dict()
        self.assertEqual(list(first), list(second))
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)
        self.assertEqual(list(standard._trainable_params()), list(chain._trainable_params()))
        standard.load_state_dict(chain.state_dict())
        chain.load_state_dict(standard.state_dict())

    def test_outputs(self):
        for widths in ((10,), (10, 10), (10, 10, 10), (8, 12, 6)):
            standard, chain, (inputs, _, _), _ = pair('wh_mid_T12', widths)
            reference = train_mpn.forward_outputs(standard, inputs)
            at_bound = max(float((layer.M.abs() == 1).float().mean() * layer.n_input)
                           for layer in standard.mp_layers)
            with self.subTest(widths=widths):
                self.assertGreater(at_bound, 0.01)          # the bound is part of what is compared
                self.assertLess(float((reference - train_mpn.forward_outputs(chain, inputs)).abs().max()), 1e-12)
                # the memories are (batch, units), one entry per unit
                self.assertEqual([tuple(m.shape) for m in chain._memories],
                                 [(len(inputs), layer.n_output) for layer in chain.mp_layers])

    def test_every_rule_and_input_mode(self):
        for task_name in TASKS:
            for layers in (1, 2, 3):
                standard, chain, data, loss = pair(task_name, (10,) * layers)
                compare_rules(self, standard, chain, data, loss, task=task_name, layers=layers)

    def test_unequal_widths(self):
        standard, chain, data, loss = pair('repalt_sym_T12', (8, 12, 6))
        routes = [layer.routing_index for layer in chain.mp_layers]
        self.assertEqual([len(route) for route in routes], [8, 12, 6])
        self.assertLess(len(routes[1].unique()), 12)        # some units share an input
        self.assertLess(len(routes[2].unique()), 12)        # and some units are read by nobody
        compare_rules(self, standard, chain, data, loss)

    def test_other_options(self):
        options = (('--activation', 'relu'), ('--activation', 'softplus'), ('--activation', 'sigmoid'),
                   ('--activation', 'linear'), ('--eta', '0.3', '0.6'),
                   ('--lam', '0.8'), ('--local-bias-mode', 'direct'), ('--local-bias-mode', 'match'),
                   ('--mp-type', 'add'), ('--modulation-mode', 'none'),
                   ('--modulation-mode', 'scaled_tanh'), ('--modulation-bound', '0.5'),
                   ('--modulation-mode', 'scaled_tanh', '--modulation-bound', '0.5'),
                   ('--mp-weight-init-scale', 'legacy'))
        for extra in options:
            for task_name in ('twohop_K3_d2', 'wh_mid_T12'):
                standard, chain, data, loss = pair(task_name, (10, 10), extra)
                compare_rules(self, standard, chain, data, loss, ('match', 'diag_mtrace'),
                              option=' '.join(extra), task=task_name)

    def test_input_normalization(self):
        standard, chain, data, loss = pair('wh_mid_T12', (10, 10), ('--input-normalize',))
        for net in (standard, chain):
            net.set_input_norm_stats(data[0] * 3.0 + 1.0)   # statistics that are not the batch's own
        self.assertLess(float((train_mpn.forward_outputs(standard, data[0])
                               - train_mpn.forward_outputs(chain, data[0])).abs().max()), 1e-12)
        compare_rules(self, standard, chain, data, loss, ('match', 'diag_mtrace'))

    def test_frozen_embedding_weight(self):
        standard, chain, data, loss = pair('twohop_K3_d2', (10, 10))
        for net in (standard, chain):
            net.W_initial_linear.weight.requires_grad_(False)
        self.assertNotIn('W_in', chain._trainable_params())
        for rule in RULES:
            reference = gradients(standard, rule, 'match', data, loss)
            self.assertLess(largest_gap(reference, gradients(chain, rule, 'match', data, loss)), 1e-9)

    def test_gradient_methods_called_directly(self):
        standard, chain, data, loss = pair('wh_mid_T12', (10, 10))
        for method in ('bptt_gradients', 'local_gradients', 'local_diag_rflo_gradients',
                       'local_direct_gradients'):
            with self.subTest(method=method):
                self.assertLess(largest_gap(getattr(standard, method)(*data, **loss),
                                            getattr(chain, method)(*data, **loss)), 1e-9)
        without = chain.local_direct_gradients(*data, return_outputs=False, **loss)
        self.assertIsNone(without['outputs'])

    def test_exact_embedding_needs_no_second_pass(self):
        standard, chain, data, loss = pair('wh_mid_T12', (10, 10))
        for net, passes in ((standard, 1), (chain, 0)):
            with patch.object(type(net), 'bptt_gradients', side_effect=net.bptt_gradients) as bptt:
                gradients(net, 'local_diag_rflo', 'exact', data, loss)
            self.assertEqual(bptt.call_count, passes)
        # called directly, a local pass gives the embedding its own local rule in both classes
        for net in (standard, chain):
            net.learning_rule, net.input_mode = 'local_direct', 'exact'
        self.assertLess(largest_gap(standard.local_direct_gradients(*data, **loss),
                                    chain.local_direct_gradients(*data, **loss)), 1e-9)

    def test_hard_bound_has_the_standard_slope_at_its_endpoints(self):
        standard, _, _, _ = pair('twohop_K3_d2', (10, 10))
        layer = standard.mp_layers[0]
        slopes = []
        for write in (mpn_chains.hard_bound(-1.0, 1.0), layer._apply_modulation_bounds):
            raw = torch.full_like(layer.W, 0.3)
            raw.view(-1)[:4] = torch.tensor([-1.0, 1.0, -1.5, 1.5], dtype=raw.dtype)
            raw.requires_grad_(True)
            slopes.append(torch.autograd.grad(write(raw).sum(), raw)[0].view(-1)[:5].tolist())
        self.assertEqual(slopes[0], [1.0, 1.0, 0.0, 0.0, 1.0])
        self.assertEqual(slopes[0], slopes[1])

    def test_training_follows_the_standard_network(self):
        steps = 25
        with patch.dict(train_mpn.__dict__):
            cfg, _, _ = config('twohop_K3_d2', (10, 10), ('--rules', *RULES, '--batch-size', '8',
                                                         '--lr-schedule', 'constant'))
            curves = []
            for build in (mpn.DeepMultiPlasticNet, mpn_chains.ChainMultiPlasticNet):
                run = dataclasses.replace(
                    cfg, device=CPU, dtype=torch.float64, n_datasets=steps, metric='loss',
                    net_factory=lambda net_params, verbose, build=build: build(net_params, verbose=False))
                with contextlib.redirect_stdout(io.StringIO()):
                    curves.append(tc.run_seed(run, cfg.seed, list(range(steps)))[0])
        for rule in RULES:
            for split in ('train', 'valid'):
                first, second = (np.array(curve[rule][split]) for curve in curves)
                with self.subTest(rule=rule, split=split):
                    self.assertEqual(len(first), steps)
                    self.assertLess(float(np.abs(first - second).max()), 1e-8)
                    self.assertGreater(float(np.abs(first - first[0]).max()), 1e-4)   # it did train
        self.assertGreater(float(np.abs(np.array(curves[0]['bptt']['train'])
                                        - np.array(curves[0]['local_direct']['train'])).max()), 1e-6)


class TestCommandLine(unittest.TestCase):
    def record(self, cfg):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / 'config.json'
            tc.save_config(cfg, str(path))
            return json.loads(path.read_text())

    def test_flag_selects_the_chain_class_and_is_recorded(self):
        with patch.dict(train_mpn.__dict__):
            cfg, _, (_, _, net_params) = config('twohop_K3_d2', (10, 10), ('--mp-chains',))
            self.assertTrue(cfg.mp_chains)
            self.assertIs(net_params['mp_chains'], True)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIs(type(cfg.net_factory(net_params, False)), mpn_chains.ChainMultiPlasticNet)
            self.assertIn('_chains', tc.param_tag(cfg))
            record = self.record(cfg)
            self.assertIs(record['mp_chains'], True)
            self.assertIs(record['net_params']['mp_chains'], True)

    def test_nothing_changes_without_the_flag(self):
        with patch.dict(train_mpn.__dict__):
            cfg, _, (_, _, net_params) = config('twohop_K3_d2', (10, 10))
            self.assertFalse(cfg.mp_chains)
            self.assertNotIn('mp_chains', net_params)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIs(type(cfg.net_factory(net_params, False)), mpn.DeepMultiPlasticNet)
            self.assertNotIn('chains', tc.param_tag(cfg))
            record = self.record(cfg)
            self.assertNotIn('mp_chains', record)
            self.assertNotIn('mp_chains', record['net_params'])

    def test_flag_can_be_switched_off_again_in_one_process(self):
        # train_mpn.py's options default to its module globals, which main() sets, so in one
        # process an earlier command's choice stays until a later command says otherwise
        with patch.dict(train_mpn.__dict__):
            self.assertTrue(config('twohop_K3_d2', (10, 10), ('--mp-chains',))[0].mp_chains)
            cfg, _, (_, _, net_params) = config('twohop_K3_d2', (10, 10), ('--no-mp-chains',))
            self.assertFalse(cfg.mp_chains)
            self.assertNotIn('mp_chains', net_params)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIs(type(cfg.net_factory(net_params, False)), mpn.DeepMultiPlasticNet)
            # the simulator's reference network is the standard class whatever came before
            train_mpn.MP_CHAINS = True
            with contextlib.redirect_stdout(io.StringIO()):
                net, _, _ = top1_chains.reference_network(3, 10, 2)
            self.assertIs(type(net), mpn.DeepMultiPlasticNet)

    def test_unsupported_options_are_refused_before_a_network_is_built(self):
        cases = ((('--residual',), '--no-residual'),
                 (('--mp-input-routing', 'top1_abs'), '--mp-input-routing fixed_random_top1'),
                 (('--mp-input-norm', 'rms'), '--mp-input-norm none'),
                 (('--learning-signal', 'layerwise_fa'), '--learning-signal exact_spatial'),
                 (('--dfa',), '--learning-signal exact_spatial'),
                 (('--learning-signal', 'local_readout'), '--learning-signal exact_spatial'),
                 (('--cross-layer-steps', '1'), '--cross-layer-steps 0'),
                 (('--rflo-trace-rho', '0.5'), 'no --rflo-trace-rho'),
                 (('--net', 'mpn1'), '--net dmpn'),
                 (('--residual', '--mp-input-norm', 'rms'), '--no-residual, --mp-input-norm none'))
        command = ['train_mpn.py', '--task', 'twohop_K3_d2', '--hidden', '10', '10', *BASE]
        for extra, needed in cases:
            message = io.StringIO()
            with self.subTest(option=' '.join(extra)), patch.object(sys, 'argv', [*command, '--mp-chains', *extra]):
                with contextlib.redirect_stderr(message), self.assertRaises(SystemExit):
                    train_mpn._parse_args()
                self.assertIn('--mp-chains requires', message.getvalue())
                self.assertIn(needed, message.getvalue())
            with patch.object(sys, 'argv', [*command, *extra]):      # accepted without --mp-chains
                self.assertFalse(train_mpn._parse_args().mp_chains)
        with patch.object(sys, 'argv', [*command, '--mp-chains']):
            self.assertTrue(train_mpn._parse_args().mp_chains)

    def test_checkpoints_load_as_either_class(self):
        for flag in (('--mp-chains',), ()):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(train_mpn.__dict__):
                cfg, task, (task_params, train_params, _) = config(
                    'twohop_K3_d2', (10, 10), ('--rules', 'local_diag_rflo', '--batch-size', '8', *flag))
                run = dataclasses.replace(cfg, device=CPU, n_datasets=3, save_nets=True, ckpt_dir=directory)
                with contextlib.redirect_stdout(io.StringIO()):
                    tc.run_seed(run, cfg.seed, [2])
                path = tc.ckpt_path(run, 'local_diag_rflo', cfg.seed)
                saved = torch.load(path, map_location=CPU, weights_only=False)
                self.assertEqual(saved['net_params'].get('mp_chains', False), bool(flag))
                with contextlib.redirect_stdout(io.StringIO()):
                    as_saved, standard, chain = (train_mpn.load_net(path, device=CPU, chains=choice)
                                                 for choice in (None, False, True))
                self.assertIs(type(as_saved), mpn_chains.ChainMultiPlasticNet if flag
                              else mpn.DeepMultiPlasticNet)
                self.assertIs(type(standard), mpn.DeepMultiPlasticNet)
                self.assertIs(type(chain), mpn_chains.ChainMultiPlasticNet)
                self.assertEqual(chain.learning_rule, 'local_diag_rflo')
                inputs = task.train_batch(task_params, train_params, 6, CPU, torch.float32)[0]
                outputs = [train_mpn.forward_outputs(net, inputs) for net in (as_saved, standard, chain)]
                self.assertGreater(float(outputs[0].abs().max()), 1e-3)
                for other in outputs[1:]:
                    self.assertLess(float((outputs[0] - other).abs().max()), 1e-5)


class TestRefusals(unittest.TestCase):
    def test_configurations_outside_the_chain_computation(self):
        cases = ((('--residual',), '--no-residual'),
                 (('--mp-input-routing', 'dense'), 'fixed_random_top1'),
                 (('--mp-input-routing', 'top1_abs'), 'fixed_random_top1'),
                 (('--mp-input-routing', 'row_top1_abs'), 'fixed_random_top1'),
                 (('--mp-input-norm', 'rms'), '--mp-input-norm none'),
                 (('--learning-signal', 'layerwise_fa'), '--learning-signal exact_spatial'),
                 (('--dfa',), '--learning-signal exact_spatial'),
                 (('--learning-signal', 'local_readout'), '--learning-signal exact_spatial'),
                 (('--cross-layer-steps', '1'), '--cross-layer-steps 0'),
                 (('--rflo-trace-rho', '0.5'), 'no --rflo-trace-rho'))
        for extra, needed in cases:
            with self.subTest(option=' '.join(extra)), patch.dict(train_mpn.__dict__):
                _, _, (_, _, net_params) = config('twohop_K3_d2', (10, 10), extra)
                with contextlib.redirect_stdout(io.StringIO()):
                    mpn.DeepMultiPlasticNet(net_params, verbose=False)      # the standard class takes it
                    with self.assertRaises(ValueError) as refused:
                        mpn_chains.ChainMultiPlasticNet(net_params, verbose=False)
                self.assertIn(needed, str(refused.exception))

    def test_several_reasons_are_reported_together(self):
        self.assertEqual(mpn_chains.blockers(
            routing='fixed_random_top1', residual=False, input_norm='none', feedback='exact_spatial',
            learning_signal='global', cross_layer_steps=0, rflo_trace_rho=None), [])
        self.assertEqual(mpn_chains.blockers(
            net='mpn1', routing='dense', residual=True, input_norm='rms', feedback='direct_fa',
            learning_signal='global', cross_layer_steps=1, rflo_trace_rho=0.5),
            ['--net dmpn', '--mp-input-routing fixed_random_top1', '--no-residual',
             '--mp-input-norm none', '--learning-signal exact_spatial', '--cross-layer-steps 0',
             'no --rflo-trace-rho'])

    def test_what_a_chain_network_does_not_do(self):
        _, chain, (inputs, labels, mask), loss = pair('twohop_K3_d2', (10, 10))
        with self.assertRaises(NotImplementedError):
            chain(inputs[:, 0])
        chain.reset_state(B=len(inputs))
        with self.assertRaises(NotImplementedError):
            chain.network_step(inputs[:, 0], run_mode='track_states')
        with self.assertRaises(NotImplementedError):
            chain.local_direct_gradients(inputs, labels, mask, update_masks=mask[:, :, 0] > 0, **loss)


if __name__ == '__main__':
    unittest.main()
