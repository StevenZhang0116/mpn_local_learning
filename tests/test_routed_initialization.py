"""Routed MP weight initialization and the validation curves used to compare it."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import _bootstrap
import mpn
import train_common as tc
import train_mpn
from test_mp_input_norm import _ml_params


class TestRoutedInitialization(unittest.TestCase):
    def test_only_mp_weights_scale_for_the_actual_row_fanin(self):
        for single in (True, False):
            # Single MP reads 7 raw inputs. Deep MP layers read 5 embedding
            # outputs and then 4 first-layer outputs.
            widths = [7] if single else [5, 4]
            cls = mpn.MultiPlasticNet if single else mpn.DeepMultiPlasticNet
            for routing, k in [('dense', None), ('top20_abs', 20), ('top3_abs', 3),
                               ('top1_abs', 1), ('cyclic_top1', 1), ('row_top1_abs', 1),
                               ('fixed_random_top1', 1)]:
                with self.subTest(single=single, routing=routing):
                    params = dict(n_neurons=[7, 4, 2] if single else [7, 4, 3, 2],
                                  output_matrix='', ml_params=_ml_params(), dt=40,
                                  input_layer_add=not single, linear_embed=5,
                                  mp_input_routing=routing, activation='tanh', loss_type='MSE')
                    nets = []
                    for mode in (None, 'legacy', 'active_fanin'):
                        np.random.seed(13)
                        torch.manual_seed(13)
                        if mode is not None:
                            params['mp_weight_init_scale'] = mode
                        nets.append(cls(params, verbose=False))
                    original, legacy, scaled = nets
                    state = original.state_dict()
                    gains = {id(layer.W): math.sqrt(w / min(k, w)) if k else 1.
                             for layer, w in zip(scaled.mp_layers, widths)}
                    for key, value in scaled.state_dict(keep_vars=True).items():
                        torch.testing.assert_close(legacy.state_dict()[key], state[key], rtol=0, atol=0)
                        gain = gains.get(id(value), 1.)
                        torch.testing.assert_close(value, state[key] * gain if gain != 1 else state[key],
                                                   rtol=0, atol=0)

    def test_twohop_curves_match_paired_validation_and_saved_checkpoints(self):
        rules = ['bptt', 'local_diag_rflo']
        with tempfile.TemporaryDirectory() as temp, patch.multiple(
            train_mpn, NET_TYPE='dmpn', RULESET='twohop_K3_d1', N_HIDDEN=[4, 6, 4],
            BATCH=2, N_DATASETS=2, N_RUNS=2, SEED=1, LOG_EVERY=1, LOG_GRAD_ALIGN=False,
            MP_INPUT_ROUTING='top1_abs', MP_WEIGHT_INIT_SCALE='active_fanin',
            FIG_DIR=temp, CKPT_DIR=temp, SAVE_NETS=True, RULES_TO_RUN=rules,
            DEVICE=torch.device('cpu'),
        ):
            cfg = train_mpn._cfg()
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                tc.run_experiment(cfg)
            self.assertIn('one_hop=', log.getvalue())
            self.assertIn('two_hop=', log.getvalue())
            record = json.loads(Path(tc.config_path(cfg)).read_text())
            self.assertEqual(record['mp_weight_init_scale'], 'active_fanin')
            np.testing.assert_allclose(record['mp_weight_init_gains'], np.sqrt([4, 4, 6]))
            task_params, train_params, _ = cfg.task.init_params(*cfg.build_params())
            x, y, _ = cfg.task.valid_batch(task_params, train_params, cfg.device, cfg.dtype)
            with np.load(tc.data_path(cfg)) as data:
                for rule in rules:
                    one = data[f'runs__{rule}__valid_one_hop']
                    two = data[f'runs__{rule}__valid_two_hop']
                    self.assertEqual(one.shape, (2, 2))
                    np.testing.assert_allclose((one + two) / 2, data[f'runs__{rule}__valid'])
                    for kind, results in [('one_hop', one), ('two_hop', two)]:
                        np.testing.assert_allclose(results.mean(0), data[f'mean__{rule}__valid_{kind}'])
                        np.testing.assert_allclose(results.std(0), data[f'std__{rule}__valid_{kind}'])
                    for idx, seed in enumerate(data['seeds']):
                        net = train_mpn.load_net(tc.ckpt_path(cfg, rule, seed), cfg.device, cfg.dtype)
                        output = tc.eval_outputs_chunked(cfg, net, x, cfg.batch)
                        scores = cfg.task.query_accuracy(output, y, x)
                        self.assertEqual(scores['one_hop'], one[idx, -1])
                        self.assertEqual(scores['two_hop'], two[idx, -1])
