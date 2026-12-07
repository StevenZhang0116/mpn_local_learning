"""--save-every N (train_common.RunConfig.save_every): the networks and the curves are also
written after steps N, 2N, ..., to the files the end of a run writes, so that a run stopped
early keeps them. Tiny deep MPNs on the CPU, written to temporary folders.

Checked here: training is the same with and without the option; a stopped run leaves the
networks of its last save, which are those of a run that ends at that step, and curves that
stop at its last record; a second seed leaves the first one whole; the option without
checkpoints; the flag, its refusal and config.json."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import _bootstrap  # noqa: F401
import train_common as tc  # noqa: E402
import train_mpn  # noqa: E402

RULES = ['bptt', 'local_diag_rflo']
# A record every 4 steps; the constant rate keeps the steps of a run independent of how
# many steps follow them.
SETTINGS = dict(NET_TYPE='dmpn', RULESET='delaygo', N_HIDDEN=[4, 4], BATCH=4, N_RUNS=1, SEED=1,
                LOG_EVERY=4, LOG_GRAD_ALIGN=True, LR_SCHEDULE='constant', INPUT_NORMALIZE=False,
                SAVE_NETS=True, RULES_TO_RUN=RULES, DEVICE=torch.device('cpu'))


class Stopped(Exception):
    """Stands for the run being killed."""


class StopAt:
    """The task, raising Stopped when the loop asks for training batch number `batches`
    (counted from 0 over the whole experiment, one batch per training step)."""

    def __init__(self, task, batches):
        self._task, self._left = task, batches

    def __getattr__(self, name):
        return getattr(self._task, name)

    def train_batch(self, *args, **kwargs):
        if self._left == 0:
            raise Stopped
        self._left -= 1
        return self._task.train_batch(*args, **kwargs)


def experiment(directory, stop_at=None, **settings):
    """Run one experiment under `directory`. Returns what it left there: (cfg, console
    text, the .npz as a dict, {(rule, seed): checkpoint}). stop_at: the training batch
    at which the run is killed (see StopAt)."""
    with patch.multiple(train_mpn, **{**SETTINGS, **settings}, FIG_DIR=directory,
                        CKPT_DIR=directory, _RUN_IDS={}):
        cfg = train_mpn._cfg()
        if stop_at is not None:
            cfg.task = StopAt(cfg.task, stop_at)
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            try:
                tc.run_experiment(cfg)
            except Stopped:
                pass
            else:
                assert stop_at is None, 'the run was to be stopped'
        import matplotlib.pyplot as plt
        plt.close('all')
        curves = {}
        if Path(tc.data_path(cfg)).exists():
            with np.load(tc.data_path(cfg), allow_pickle=True) as saved:
                curves = {name: saved[name] for name in saved.files}
        nets = {}
        for rule in cfg.rules_to_run:
            for seed in range(cfg.seed, cfg.seed + cfg.n_runs):
                path = Path(tc.ckpt_path(cfg, rule, seed))
                if path.exists():
                    nets[rule, seed] = torch.load(path, weights_only=False)
    return cfg, console.getvalue(), curves, nets


def curve_names(curves):
    return sorted(name for name in curves
                  if name.split('__')[0] in ('runs', 'mean', 'std', 'align_runs', 'align_mean', 'align_std'))


def same_weights(test, a, b):
    test.assertEqual(list(a['state_dict']), list(b['state_dict']))
    for name, value in a['state_dict'].items():
        test.assertTrue(torch.equal(value, b['state_dict'][name]), name)


class TestSaveEvery(unittest.TestCase):
    def test_training_is_the_same_with_and_without(self):
        with tempfile.TemporaryDirectory() as plain_dir, tempfile.TemporaryDirectory() as saved_dir:
            cfg, console, curves, nets = experiment(plain_dir, N_DATASETS=13)
            cfg_s, console_s, curves_s, nets_s = experiment(saved_dir, N_DATASETS=13, SAVE_EVERY=4)
            self.assertEqual((cfg.save_every, cfg_s.save_every), (0, 4))
            self.assertEqual(sorted(curves), sorted(curves_s))
            names = curve_names(curves)
            self.assertIn('align_runs__local_diag_rflo__W', names)
            for name in names:
                self.assertEqual(curves[name].shape, curves_s[name].shape, name)
                self.assertTrue(np.array_equal(curves[name], curves_s[name], equal_nan=True), name)
            for run, run_nets in ((curves, nets), (curves_s, nets_s)):
                self.assertTrue(bool(run['complete']))
                self.assertEqual(run['steps_done'].tolist(), [13])
                self.assertEqual(run['record_steps'].tolist(), [0, 4, 8, 12])
                self.assertEqual(sorted(run_nets), [(rule, 1) for rule in RULES])
                self.assertEqual({net['steps_done'] for net in run_nets.values()}, {13})
            for key in nets:
                same_weights(self, nets[key], nets_s[key])
            # Steps 4 and 8 are saved; step 12 ends the run and is left to the saves there.
            self.assertNotIn('saved at step', console)
            self.assertNotIn('Saved every', console)
            self.assertEqual([line.strip() for line in console_s.splitlines() if 'saved at step' in line],
                             ['saved at step 4: networks and curves', 'saved at step 8: networks and curves'])
            self.assertIn(f'Saved every 4 steps and at the end: networks in '
                          f'{Path(saved_dir) / cfg_s.run_id}, curves in {tc.data_path(cfg_s)}', console_s)
            for directory in (plain_dir, saved_dir):
                self.assertEqual([p.name for p in Path(directory).rglob('*.tmp')], [])

    def test_a_stopped_run_keeps_its_last_save(self):
        with tempfile.TemporaryDirectory() as short_dir, tempfile.TemporaryDirectory() as directory:
            # Without the option a stopped run leaves neither networks nor curves.
            _, _, curves, nets = experiment(directory, N_DATASETS=13, stop_at=10)
            self.assertEqual((curves, nets), ({}, {}))
            # With it: saved at step 8, killed at step 10. The reference ends at step 8.
            cfg, console, curves, nets = experiment(directory, N_DATASETS=13, SAVE_EVERY=8, stop_at=10)
            _, _, short, short_nets = experiment(short_dir, N_DATASETS=9)
            self.assertEqual(console.count('saved at step'), 1)
            self.assertFalse(bool(curves['complete']))
            self.assertEqual(curves['steps_done'].tolist(), [9])
            self.assertEqual(curves['record_steps'].tolist(), [0, 4, 8, 12])
            self.assertEqual(short['record_steps'].tolist(), [0, 4, 8])
            self.assertEqual(curve_names(curves), curve_names(short))
            for name in curve_names(curves):
                values = curves[name]
                self.assertEqual(values.shape[-1], 4, name)
                self.assertTrue(np.isnan(values[..., 3]).all(), name)
                self.assertTrue(np.array_equal(values[..., :3], short[name], equal_nan=True), name)
            for rule in RULES:
                self.assertTrue(np.isfinite(curves[f'runs__{rule}__valid'][0, :3]).all())
                self.assertEqual(nets[rule, 1]['steps_done'], 9)
                self.assertEqual(short_nets[rule, 1]['steps_done'], 9)
                same_weights(self, nets[rule, 1], short_nets[rule, 1])
                net = train_mpn.load_net(tc.ckpt_path(cfg, rule, 1), device='cpu')
                self.assertEqual(net.learning_rule, rule)
            self.assertEqual([p.name for p in Path(directory).rglob('*.tmp')], [])
            # The unfinished file replots, and the figure's title says how far the run got.
            with patch.object(tc, 'plot') as plot:
                tc.replot_from_npz(cfg, tc.data_path(cfg), save_to=str(Path(directory) / 'again.png'))
            self.assertIn('unfinished: 9 of 13 steps', plot.call_args.args[4])
            self.assertTrue(np.isnan(plot.call_args.args[2]['bptt']['valid']['mean'][3]))

    def test_a_second_seed_leaves_the_first_whole(self):
        with tempfile.TemporaryDirectory() as one_dir:
            _, _, one, one_nets = experiment(one_dir, N_DATASETS=9)
        # Seed 1 takes batches 0 to 8, seed 2 starts at batch 9. Saves are at step 4.
        for stop_at, second, records in ((11, 0, 0), (15, 5, 2)):
            with self.subTest(stop_at=stop_at), tempfile.TemporaryDirectory() as directory:
                _, _, curves, nets = experiment(directory, N_DATASETS=9, N_RUNS=2, SAVE_EVERY=4,
                                                stop_at=stop_at)
                self.assertFalse(bool(curves['complete']))
                self.assertEqual(curves['steps_done'].tolist(), [9, second])
                self.assertEqual(curves['seeds'].tolist(), [1, 2])
                for rule in RULES:
                    for split in ('train', 'valid'):
                        rows = curves[f'runs__{rule}__{split}']
                        self.assertEqual(rows.shape, (2, 3))
                        self.assertTrue(np.array_equal(rows[:1], one[f'runs__{rule}__{split}']))
                        self.assertTrue(np.isfinite(rows[1, :records]).all())
                        self.assertTrue(np.isnan(rows[1, records:]).all())
                        # Where only the first seed has a record, the mean is its value.
                        mean = curves[f'mean__{rule}__{split}']
                        self.assertTrue(np.array_equal(mean[records:], rows[0, records:]))
                        self.assertTrue((curves[f'std__{rule}__{split}'][records:] == 0).all())
                    self.assertEqual(nets[rule, 1]['steps_done'], 9)
                    same_weights(self, nets[rule, 1], one_nets[rule, 1])
                    if second:
                        self.assertEqual(nets[rule, 2]['steps_done'], second)
                    else:
                        self.assertNotIn((rule, 2), nets)

    def test_without_checkpoints_only_the_curves_are_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            _, console, curves, nets = experiment(directory, N_DATASETS=13, SAVE_EVERY=4,
                                                  SAVE_NETS=False, stop_at=10)
            self.assertEqual([line.strip() for line in console.splitlines() if 'saved at step' in line],
                             ['saved at step 4: curves', 'saved at step 8: curves'])
            self.assertIn('Saved every 4 steps and at the end: curves in ', console)
            self.assertEqual(nets, {})
            self.assertEqual(list(Path(directory).rglob('*.pt')), [])
            self.assertEqual(curves['steps_done'].tolist(), [9])
            self.assertTrue(np.isfinite(curves['runs__bptt__valid'][0, :3]).all())

    def test_run_seed_alone_saves_the_networks(self):
        """tc.run_seed without run_experiment's hook: the networks, no curves."""
        with tempfile.TemporaryDirectory() as directory, patch.multiple(
                train_mpn, **{**SETTINGS, 'N_DATASETS': 13, 'SAVE_EVERY': 8}, FIG_DIR=directory,
                CKPT_DIR=directory, _RUN_IDS={}):
            cfg = train_mpn._cfg()
            cfg.task = StopAt(cfg.task, 10)
            console = io.StringIO()
            with contextlib.redirect_stdout(console), self.assertRaises(Stopped):
                tc.run_seed(cfg, 1, [0, 4, 8, 12])
            self.assertIn('saved at step 8: networks\n', console.getvalue())
            self.assertFalse(Path(tc.data_path(cfg)).exists())
            for rule in RULES:
                self.assertEqual(torch.load(tc.ckpt_path(cfg, rule, 1), weights_only=False)['steps_done'], 9)

    def test_flag_refusal_and_config(self):
        self.assertEqual(train_mpn._parse_args([]).save_every, 0)
        self.assertEqual(train_mpn._parse_args(['--save-every', '5000']).save_every, 5000)
        with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            train_mpn._parse_args(['--save-every', '-1'])
        self.assertIn('--save-every must be a nonnegative integer', errors.getvalue())
        # The flag reaches the run's configuration and config.json; the tag does not change.
        captured = []
        with tempfile.TemporaryDirectory() as directory, patch.dict(train_mpn.__dict__), \
                patch.object(tc, 'run_experiment', captured.append), \
                patch.object(sys, 'argv', ['train_mpn.py', '--save-every', '5000', '--seed', '3']):
            train_mpn.main()
            cfg = captured[0]
            self.assertEqual((train_mpn.SAVE_EVERY, cfg.save_every), (5000, 5000))
            cfg.ckpt_dir = cfg.fig_dir = directory
            with contextlib.redirect_stdout(io.StringIO()):
                record = json.loads(Path(tc.save_config(cfg)).read_text())
            self.assertEqual(record['save_every'], 5000)
            tag = tc.param_tag(cfg)
            cfg.save_every = 0
            self.assertEqual(tc.param_tag(cfg), tag)
        self.assertEqual(train_mpn.SAVE_EVERY, 0)


if __name__ == '__main__':
    unittest.main()
