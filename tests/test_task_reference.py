"""A task's reference predictors in the training loop (train_common.held_out_reference):
the repeat/alternate tasks' two reference scores reach the console, config.json, the
figure's .npz and the figure itself, and a task that defines none leaves all four as
they were. The successor tasks' reference scores are recorded the same way, next to
their validation accuracy on new and on seen symbols."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import _bootstrap  # noqa: E402,F401
import train_common as tc  # noqa: E402
import train_mpn  # noqa: E402

RULES = ['bptt', 'local_diag_rflo']


@contextlib.contextmanager
def tiny_run(ruleset):
    """Two training steps of a tiny deep MPN on the CPU, written to a temporary folder.
    Yields (cfg, the console text) while the run's settings are still in place, so
    cfg.build_params() gives the parameters the run itself used."""
    with tempfile.TemporaryDirectory() as directory, patch.multiple(
            train_mpn, NET_TYPE='dmpn', RULESET=ruleset, N_HIDDEN=[4, 4], BATCH=4, N_DATASETS=2,
            N_RUNS=1, SEED=1, LOG_EVERY=1, LOG_GRAD_ALIGN=False, FIG_DIR=directory,
            CKPT_DIR=directory, SAVE_NETS=True, RULES_TO_RUN=RULES, DEVICE=torch.device('cpu')):
        cfg = train_mpn._cfg()
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            tc.run_experiment(cfg)
        plt.close('all')
        yield cfg, console.getvalue()


def reference_lines(figure):
    """Per panel: [(label, level)] of the dashed reference lines, in drawing order."""
    panels = []
    for ax in figure.axes:
        levels = [float(line.get_ydata()[0]) for line in ax.lines if line.get_linestyle() == '--']
        panels.append(list(zip([text.get_text() for text in ax.texts], levels)))
    return panels


class TestTaskReference(unittest.TestCase):
    def test_repalt_scores_reach_console_config_plot_data_and_figure(self):
        with tiny_run('repalt_sym_T8') as (cfg, console):
            reference = tc.held_out_reference(cfg)
            self.assertEqual(list(reference), ['latest transition', 'optimal filter'])
            task_params, train_params, _ = cfg.task.init_params(*cfg.build_params())
            self.assertEqual(reference, cfg.task.reference(task_params, train_params))
            self.assertEqual(reference, task_params['reference'])

            # Console: one line per predictor, before the first seed starts.
            header = console.split('── Run 1/1')[0]
            self.assertIn('Reference predictors on the held-out set:', header)
            for name, scores in reference.items():
                self.assertIn(f"  {name:<18} accuracy {scores['accuracy']:.3f}   "
                              f"loss {scores['loss']:.3e}", header)

            record = json.loads(Path(tc.config_path(cfg)).read_text())
            self.assertEqual(record['task_params']['reference'], reference)
            self.assertEqual((record['metric'], record['acc_label']), ('loss', 'cross-entropy (nats)'))

            with np.load(tc.data_path(cfg)) as data:
                self.assertEqual([str(name) for name in data['reference_names']], list(reference))
                for field in ('accuracy', 'loss'):
                    np.testing.assert_allclose(data[f'reference_{field}'],
                                               [scores[field] for scores in reference.values()])
                # The stored validation curve is the cross-entropy the references are in.
                for rule in RULES:
                    self.assertEqual(data[f'runs__{rule}__valid'].shape, (1, 2))
                    self.assertTrue((data[f'runs__{rule}__valid'] > 0.3).all())

            self.assertGreater(Path(tc.fig_path(cfg)).stat().st_size, 10_000)
            with contextlib.redirect_stdout(io.StringIO()):
                replotted = tc.replot_from_npz(cfg, tc.data_path(cfg))
            self.assertGreater(Path(replotted).stat().st_size, 10_000)
            expected = [(name, scores['loss']) for name, scores in reference.items()]
            for panel in reference_lines(plt.gcf()):
                self.assertEqual([name for name, _ in panel], [name for name, _ in expected])
                np.testing.assert_allclose([level for _, level in panel],
                                           [level for _, level in expected])
            plt.close('all')

    def test_succ_scores_are_recorded_with_the_accuracy_on_new_and_seen_symbols(self):
        with tiny_run('succ_sym_T8') as (cfg, console):
            reference = tc.held_out_reference(cfg)
            self.assertEqual(list(reference), ['last follower', 'optimal filter'])
            header = console.split('── Run 1/1')[0]
            for name, scores in reference.items():
                self.assertIn(f"  {name:<18} accuracy {scores['accuracy']:.3f}   "
                              f"loss {scores['loss']:.3e}", header)
            # Every validation record also reports the accuracy on new and on seen symbols.
            self.assertRegex(console, r'validation  new=\d\.\d{3}  seen=\d\.\d{3}')

            record = json.loads(Path(tc.config_path(cfg)).read_text())
            self.assertEqual(record['task_params']['reference'], reference)
            self.assertEqual((record['task_params']['variant'], record['task_params']['n_symbols'],
                              record['task_params']['p_follow'], record['task_params']['seq_len']),
                             ('sym', 4, 0.8, 8))
            self.assertEqual((record['metric'], record['acc_label']), ('loss', 'cross-entropy (nats)'))

            with np.load(tc.data_path(cfg)) as data:
                self.assertEqual([str(name) for name in data['reference_names']], list(reference))
                np.testing.assert_allclose(data['reference_loss'],
                                           [scores['loss'] for scores in reference.values()])
                for rule in RULES:
                    for kind in ('new', 'seen'):
                        curve = data[f'runs__{rule}__valid_{kind}']
                        self.assertEqual(curve.shape, (1, 2))
                        self.assertTrue(((curve >= 0) & (curve <= 1)).all())
            self.assertGreater(Path(tc.fig_path(cfg)).stat().st_size, 10_000)

    def test_a_task_without_reference_predictors_is_left_as_it_was(self):
        with tiny_run('wh_mid_T8') as (cfg, console):
            self.assertEqual(tc.held_out_reference(cfg), {})
            self.assertNotIn('Reference predictors', console)
            record = json.loads(Path(tc.config_path(cfg)).read_text())
            self.assertNotIn('reference', record['task_params'])
            with np.load(tc.data_path(cfg)) as data:
                self.assertEqual([key for key in data.files if key.startswith('reference')], [])
            with contextlib.redirect_stdout(io.StringIO()):
                tc.replot_from_npz(cfg, tc.data_path(cfg))
            self.assertEqual(reference_lines(plt.gcf()), [[], []])
            plt.close('all')

    def test_plot_puts_each_line_at_the_score_of_the_plotted_metric(self):
        reference = {'first': {'accuracy': 0.75, 'loss': 0.5}, 'second': {'accuracy': 0.9, 'loss': 0.25}}
        agg = {'bptt': {split: {'mean': [0.6, 0.4], 'std': [0.0, 0.0]} for split in ('train', 'valid')}}
        for metric, levels in (('loss', [0.5, 0.25]), ('accuracy', [75.0, 90.0])):
            with self.subTest(metric=metric), tempfile.TemporaryDirectory() as directory:
                cfg = SimpleNamespace(metric=metric, acc_label=metric, title='toy',
                                      rule_color={}, rule_label={})
                with contextlib.redirect_stdout(io.StringIO()):
                    tc.plot(cfg, [0, 1], agg, ['bptt'], '', str(Path(directory) / 'toy.png'),
                            reference=reference)
                self.assertEqual(reference_lines(plt.gcf()), [list(zip(reference, levels))] * 2)
                plt.close('all')
                with contextlib.redirect_stdout(io.StringIO()):
                    tc.plot(cfg, [0, 1], agg, ['bptt'], '', str(Path(directory) / 'plain.png'))
                self.assertEqual(reference_lines(plt.gcf()), [[], []])
                plt.close('all')


if __name__ == '__main__':
    unittest.main()
