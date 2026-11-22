import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import _bootstrap
import mpn
import train_common as tc
import train_mpn
from test_grouped_top1 import make_net
from test_mp_input_norm import _ml_params, make_data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from compare_mp_eligibility import compare


def pairwise(x, widths):
    """Independent definition: explicitly sum every ordered pair of different inputs."""
    values = []
    for group in x.split(widths, dim=-1):
        e = group.square()
        pairs = e.unsqueeze(-2) * e.unsqueeze(-1)
        off = ~torch.eye(group.shape[-1], device=x.device, dtype=torch.bool)
        values.append(pairs[..., off].sum(-1) / e.sum(-1).clamp_min(1e-8).square())
    return torch.stack(values).mean()


class TestMPCoactivation(unittest.TestCase):
    def test_value_and_local_derivative_match_explicit_pairs(self):
        groups = mpn._MPGroups(2, 5, 5)
        x = torch.tensor([[1., -.2, 0., -.6, .6], [0., 0., 0., 0., 0.],
                          [2e-5, -1e-5, 0., .2, 0.]], dtype=torch.float64, requires_grad=True)
        for partition, widths in [(groups, [3, 2]), (None, [5])]:
            v, dx = mpn.group_coactivation(x, partition, with_gradient=True)
            ref = pairwise(x, widths)
            torch.testing.assert_close(v, ref)
            torch.testing.assert_close(dx, torch.autograd.grad(ref, x)[0])

    def test_dense_groups_and_unequal_fanin(self):
        args = train_mpn._parse_args(['--mp-input-routing', 'group2_dense',
                                      '--mp-coactivation-beta', '.2'])
        self.assertEqual(args.mp_coactivation_beta, .2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            train_mpn._parse_args(['--mp-coactivation-beta', 'nan'])
        net = make_net([5, 5, 2], 'group2_dense', single=True)
        x = torch.tensor([[1., -.2, .1, -.4, .3]], dtype=torch.float64)
        xx, _ = net._prepare_mp_input(x, 0)
        torch.testing.assert_close(xx, x)
        net.reset_state(1)
        layer = net.mp_layer
        z, _ = layer(x)
        torch.testing.assert_close(z, x @ layer.W.T + layer.b)
        self.assertFalse(layer.W[~layer.input_groups.connections].any())
        gain = mpn.mp_weight_init_gain(5, 'group2_dense', 'active_fanin')
        np.testing.assert_allclose(gain, np.sqrt([5/3, 5/2]))
        # Check how the two group gains actually map onto postsynaptic rows.
        ml = dict(n_input=5, n_output=4, dt=40)
        ml.update(_ml_params())
        np.random.seed(3)
        base = mpn.MultiPlasticLayer(ml, '', False, input_groups=2)
        np.random.seed(3)
        scaled = mpn.MultiPlasticLayer(ml, '', False, input_groups=2, weight_init_gain=gain)
        torch.testing.assert_close(scaled.W, base.W * base.W.new_tensor(gain).repeat_interleave(2)[:, None])

    def test_producer_signal_vs_independent_autograd(self):
        # T=1 isolates the auxiliary learning signal. Only MP1 and the embedding
        # produce a penalized input. Every task error is zero.
        x, y, mask = make_data(3, 1, 5, 2)
        mask.zero_()
        for rule, cross, input_mode, norm in [
            ('local_diag_rflo', 0, 'match', 'rms'), ('local_direct', 1, 'match', 'none'),
            ('local_exact_rowlocal', 1, 'match', 'rms'), ('local_diag_rflo', 0, 'diag_mtrace', 'none'),
        ]:
            net = make_net([5, 5, 5, 2], 'group2_dense', embed=True, residual=True,
                           cross=cross, input_mode=input_mode, norm=norm)
            net.mp_coactivation_beta = .37
            net.learning_rule = rule
            net.reset_state(3)
            _, _, _, _, xs = net._forward_stack(x[:, 0])
            first, second = [pairwise(a, [3, 2]) * (.37 / 2) for a in xs]
            params = net._trainable_params()
            embed_local = torch.autograd.grad(first, params['W_in'], retain_graph=True)[0]
            lower = torch.autograd.grad(second, params['W'], retain_graph=True)[0]
            embed_full = torch.autograd.grad(first + second, params['W_in'])[0]
            for method, embed_ref in [(net.bptt_gradients, embed_full), (net.sequence_gradients, embed_local)]:
                grads = method(x, y, mask, return_outputs=False)
                torch.testing.assert_close(grads['W_in'], embed_ref)
                torch.testing.assert_close(grads['W'], lower)
                torch.testing.assert_close(grads['loss'], first + second)
                for name in ('W1', 'W_output'):
                    self.assertEqual(grads[name].abs().max(), 0.)

    def test_all_steps_and_rowlocal_at_fixed_external_input(self):
        net = make_net([5, 5, 4, 2], 'group2_dense', embed=False)
        x, y, mask = make_data(2, 5, 5, 2)
        net.mp_coactivation_beta = .4
        net.reset_state(2)
        penalties = []
        for step in x.unbind(1):
            _, h, _ = net.network_step(step)
            penalties.append(pairwise(h[1], [3, 2]))
        expected = torch.stack(penalties).mean()
        ref = torch.autograd.grad(expected * .4, net.mp_layers[0].W)[0]
        for method in (net.bptt_gradients, net.local_gradients):
            g = method(x, y, torch.zeros_like(mask))
            torch.testing.assert_close(g['W'], ref)
            torch.testing.assert_close(g['coactivation'], expected)

    def test_pooled_eligibility_on_soft_and_hard_routes(self):
        x, _, _ = make_data(4, 6, 5, 2)
        for routing in ('group2_dense', 'group2_top1_abs'):
            net = make_net([5, 5, 4, 2], routing)
            chunked = compare(deepcopy(net), x, chunk_size=1)
            batched = compare(net, x, chunk_size=len(x))
            for a, b in zip(chunked, batched):
                np.testing.assert_allclose(list(a.values()), list(b.values()), atol=1e-12)
                if routing == 'group2_top1_abs':
                    self.assertLess(b['relative_eligibility_error'], 1e-12)
                    self.assertEqual(b['input_coactivation'], 0.)
                else:
                    self.assertGreater(b['relative_eligibility_error'], 0.)
                    self.assertGreater(b['input_coactivation'], 0.)

    def test_twohop_training_records_cost_and_reloads_beta(self):
        rules = ['bptt', 'local_diag_rflo']
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            train_mpn, NET_TYPE='dmpn', RULESET='twohop_K3_d1', N_HIDDEN=[5, 6],
            MP_INPUT_ROUTING='group2_dense', MP_COACTIVATION_BETA=.25,
            MP_WEIGHT_INIT_SCALE='active_fanin', N_DATASETS=2, N_RUNS=1, SEED=3,
            BATCH=2, LOG_EVERY=1, RULES_TO_RUN=rules, FIG_DIR=tmp, CKPT_DIR=tmp,
            SAVE_NETS=True, DEVICE=torch.device('cpu'),
        ), contextlib.redirect_stdout(io.StringIO()):
            cfg = train_mpn._cfg()
            tc.run_experiment(cfg)
            config = json.loads(Path(tc.config_path(cfg)).read_text())
            self.assertEqual(config['mp_coactivation_beta'], .25)
            np.testing.assert_allclose(config['mp_weight_init_gains'], [np.sqrt([5/3, 5/2])] * 2)
            with np.load(tc.data_path(cfg)) as data:
                for rule in rules:
                    values = data[f'runs__{rule}__train_coactivation']
                    self.assertEqual(values.shape, (1, 2))
                    self.assertTrue(((values > 0) & (values < 1)).all())
                    self.assertIn(f'runs__{rule}__valid_two_hop', data)
                    model = train_mpn.load_net(tc.ckpt_path(cfg, rule, 3), cfg.device, cfg.dtype)
                    self.assertEqual(model.mp_coactivation_beta, .25)
