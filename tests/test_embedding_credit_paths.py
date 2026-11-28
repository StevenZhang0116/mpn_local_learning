"""scripts/analysis/embedding_credit_paths.py: condition names, and the embedding gradient
with all or none of the Hebbian writes kept against BPTT and the local pass."""
import contextlib
import io
import sys
import unittest

import numpy as np
import torch

import _bootstrap

sys.path.insert(0, str(_bootstrap.ROOT / 'scripts' / 'analysis'))
import embedding_credit_paths as paths  # noqa: E402


def make_net(rule='local_direct'):
    np.random.seed(13)
    torch.manual_seed(13)
    cfg = dict(net_type='dmpn', n_neurons=[2, 3, 2, 2], dt=1,
               activation='tanh', output_matrix='', output_bias=True,
               input_layer_add=True, input_layer_add_trainable=True,
               input_layer_bias=True, linear_embed=3, input_init_type='xavier',
               learning_rule=rule, feedback_mode='exact_spatial', input_mode='match',
               cross_layer_steps=0, mp_residual=False,
               ml_params=dict(bias=True, mp_type='mult', m_update_type='hebb_assoc',
                              m_activation='linear', modulation_bounds=False,
                              eta_type='scalar', eta_train=False,
                              lam_type='scalar', lam_train=False, m_time_scale=10,
                              local_bias_mode='direct'))
    with contextlib.redirect_stdout(io.StringIO()):
        net = paths.EmbeddingPathNet(cfg, verbose=False).double()
    with torch.no_grad():
        for layer in net.mp_layers:
            layer.eta.fill_(.7)
            layer.lam.fill_(.8)
    return net


def data():
    torch.manual_seed(29)
    inputs = torch.randn(4, 6, 2, dtype=torch.double) * .8
    labels = torch.randn(4, 6, 2, dtype=torch.double) * .4
    return inputs, labels, torch.rand_like(labels)


class TestEmbeddingCreditPaths(unittest.TestCase):
    def test_condition_names(self):
        every = {(layer, factor) for layer in (0, 1) for factor in ('pre', 'post')}
        self.assertEqual(paths.parse_paths('none', 2), frozenset())
        self.assertEqual(paths.parse_paths('all', 2), every)
        self.assertEqual(paths.parse_paths('m1', 2), {(0, 'pre'), (0, 'post')})
        self.assertEqual(paths.parse_paths('m2_post', 2), {(1, 'post')})
        self.assertEqual(paths.parse_paths('m1+m2_pre', 2), every - {(1, 'post')})
        for name in ('', 'm0', 'm3', 'm1_both', 'm1,m2', 'M1'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                paths.parse_paths(name, 2)

    def test_ends_reproduce_bptt_and_the_local_pass(self):
        net, batch = make_net(), data()
        ends = {'all': net.bptt_gradients(*batch), 'none': net.local_direct_gradients(*batch)}
        for name, reference in ends.items():
            grads = net.keep(name).embedding_gradients(*batch)
            self.assertEqual(set(grads), {'W_in', 'b_in'})
            for key, grad in grads.items():
                with self.subTest(condition=name, key=key):
                    torch.testing.assert_close(grad, reference[key], rtol=1e-9, atol=1e-12)
        self.assertFalse(torch.allclose(ends['all']['W_in'], ends['none']['W_in'], rtol=1e-3))

    def test_only_the_embedding_gradient_of_a_local_rule_is_replaced(self):
        batch = data()
        for rule in ('local_direct', 'local_diag_rflo'):
            with self.subTest(rule=rule):
                net = make_net(rule).keep('m1')
                local = net._grads_for_rule(rule, *batch)
                grads = net.sequence_gradients(*batch)
                for key in ('W', 'W1', 'W_output'):
                    torch.testing.assert_close(grads[key], local[key], rtol=0, atol=0)
                torch.testing.assert_close(grads['W_in'], net.embedding_gradients(*batch)['W_in'],
                                           rtol=0, atol=0)
                for name in ('none', 'all'):   # one layer's write is neither end
                    end = net.keep(name).embedding_gradients(*batch)['W_in']
                    self.assertFalse(torch.allclose(grads['W_in'], end, rtol=1e-3))
                torch.testing.assert_close(net.W_initial_linear.weight.grad, grads['W_in'],
                                           rtol=0, atol=0)

    def test_bptt_is_left_untouched(self):
        net, batch = make_net('bptt').keep('none'), data()
        grads = net.sequence_gradients(*batch)
        reference = net.bptt_gradients(*batch)
        for key in ('W_in', 'b_in', 'W', 'W1', 'W_output'):
            torch.testing.assert_close(grads[key], reference[key], rtol=0, atol=0)
        self.assertEqual(net.resolved_input_mode, 'exact')


if __name__ == '__main__':
    unittest.main()
