"""Check the contextdelaydm error breakdown: the trial table against the generated arrays,
the recomputed angle accuracy against compute_acc, the per-trial measures on outputs
built by hand, the fit on planted effects, the spread over random sets of trials, the
validation set of a training seed drawn again from the seed of its trial generator, and
the script on a saved run, on new trials and on the run's validation set."""

import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import _bootstrap
import mpn
import tasks
import train_mpn

sys.path.insert(0, str(_bootstrap.ROOT / 'scripts' / 'analysis'))
import contextdelaydm_errors as errors

SCRIPT = _bootstrap.ROOT / 'scripts' / 'analysis' / 'contextdelaydm_errors.py'


def setup(ruleset):
    """Task and network settings as train_mpn builds them, for a small network."""
    with patch.multiple(train_mpn, N_HIDDEN=[6, 6], NET_TYPE='dmpn', RULESET=ruleset,
                        MP_RESIDUAL=False, INPUT_MODE='match'):
        task_params, train_params, net_params = train_mpn.build_params()
    task_params, _, net_params = tasks.make_task(ruleset).init_params(task_params, train_params, net_params)
    return task_params, net_params


def new_net(net_params, seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        return mpn.DeepMultiPlasticNet(net_params, verbose=False)


class TestContextDelayDmErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task_params, cls.net_params = setup('contextdelaydm1')
        (cls.inputs, cls.labels, cls.mask), cls.table, cls.prefs = errors.make_trials(
            cls.task_params, 1, 96, 5, 'cpu', torch.float32)
        cls.dt = cls.task_params['hp']['dt']
        cls.u1 = errors.unit(cls.table['direction1'], cls.prefs)
        cls.u2 = errors.unit(cls.table['direction2'], cls.prefs)
        cls.other = np.where(cls.table['target_first'], cls.table['direction2'], cls.table['direction1'])

    def held(self, weight1, weight2):
        """Outputs that hold weight1 * direction1 + weight2 * direction2 at every step."""
        size, steps = self.inputs.shape[:2]
        vector = np.broadcast_to(weight1, (size,))[:, None] * self.u1 + \
            np.broadcast_to(weight2, (size,))[:, None] * self.u2
        outputs = np.zeros((size, steps, 3))
        outputs[..., 1:] = vector[:, None, :]
        return errors.analyse(outputs, self.table, self.prefs, self.dt)

    def check_table(self, inputs, labels, table, prefs, attend):
        """The trial table against the input and target arrays of the same trials."""
        x, y = inputs.numpy().astype(float), labels.numpy().astype(float)
        attended, unattended = (slice(1, 3), slice(3, 5)) if attend == 1 else (slice(3, 5), slice(1, 3))
        for b in range(len(x)):
            shown = np.abs(x[b, :, 1:5]).sum(-1) > 0
            starts = np.flatnonzero(shown & ~np.r_[False, shown[:-1]])
            stops = np.flatnonzero(shown & ~np.r_[shown[1:], False]) + 1
            self.assertEqual(len(starts), 2)
            self.assertEqual(stops[0] - starts[0], table['duration1'][b])
            self.assertEqual(stops[1] - starts[1], table['duration2'][b])
            self.assertEqual(starts[1] - stops[0], table['delay'][b])
            self.assertEqual(np.flatnonzero(x[b, :, 0] == 0)[0], table['go'][b])
            strength = {}
            for stimulus, start in ((1, starts[0]), (2, starts[1])):
                direction = table[f'direction{stimulus}'][b]
                for name, channels in (('attended', attended), ('unattended', unattended)):
                    strength[stimulus, name] = np.linalg.norm(x[b, start, channels])
                    np.testing.assert_allclose(x[b, start, channels] / strength[stimulus, name],
                                               errors.unit(direction, prefs), atol=1e-5)
            for name in ('attended', 'unattended'):
                self.assertAlmostEqual(strength[1, name] - strength[2, name], table[f'diff_{name}'][b], places=5)
                self.assertAlmostEqual((strength[1, name] + strength[2, name]) / 2, table[f'mean_{name}'][b],
                                       places=5)
            first = strength[1, 'attended'] > strength[2, 'attended']
            self.assertEqual(first, table['target_first'][b])
            self.assertEqual(table['target'][b], table['direction1' if first else 'direction2'][b])
            np.testing.assert_allclose(y[b, -1, 1:], errors.unit(table['target'][b], prefs), atol=1e-5)
            turn = abs(prefs[table['direction1'][b]] - prefs[table['direction2'][b]])
            self.assertAlmostEqual(np.degrees(min(turn, 2 * np.pi - turn)), table['separation'][b], places=6)

    def test_trial_table_matches_the_generated_arrays(self):
        self.check_table(self.inputs, self.labels, self.table, self.prefs, attend=1)
        self.assertEqual(sorted(set(self.table['separation'])), [90, 135, 180])
        self.assertEqual(sorted(set(np.round(np.abs(self.table['diff_attended']), 2))), [0.16, 0.32, 0.64])

    def test_trial_table_follows_the_attended_modality(self):
        task_params, _ = setup('contextdelaydm2')
        (inputs, labels, _), table, prefs = errors.make_trials(task_params, 2, 48, 3, 'cpu', torch.float32)
        self.check_table(inputs, labels, table, prefs, attend=2)
        # some trials have the other stimulus stronger in the unattended modality
        self.assertTrue((np.sign(table['diff_attended']) != np.sign(table['diff_unattended'])).any())

    def test_trials_repeat_with_the_seed_and_leave_the_saved_generator_alone(self):
        state = self.task_params['hp']['rng'].get_state()[1].copy()
        (inputs, _, _), table, _ = errors.make_trials(self.task_params, 1, 96, 5, 'cpu', torch.float32)
        self.assertTrue(torch.equal(inputs, self.inputs))
        np.testing.assert_array_equal(table['target'], self.table['target'])
        (other, _, _), _, _ = errors.make_trials(self.task_params, 1, 96, 6, 'cpu', torch.float32)
        self.assertFalse(other.shape == inputs.shape and torch.equal(other, inputs))
        np.testing.assert_array_equal(self.task_params['hp']['rng'].get_state()[1], state)

    def test_the_seed_of_the_generator_rebuilds_the_validation_set(self):
        """A training seed draws its validation set first, from a generator seeded with
        hp['seed'] (train_common.run_seed). --validation-set draws from that seed."""
        task_params, _ = setup('contextdelaydm1')       # as run_seed has them: generator unused
        seed = task_params['hp']['seed']
        drawn = tasks.make_task('contextdelaydm1').valid_batch(
            task_params, {'valid_n_batch': 60}, torch.device('cpu'), torch.float32)
        rebuilt, _, _ = errors.make_trials(task_params, 1, 60, seed, 'cpu', torch.float32)
        for ours, theirs in zip(rebuilt, drawn):
            self.assertEqual(ours.shape, theirs.shape)
            self.assertTrue(torch.equal(ours, theirs))
        other, _, _ = errors.make_trials(task_params, 1, 60, seed + 1, 'cpu', torch.float32)
        self.assertFalse(other[0].shape == drawn[0].shape and torch.equal(other[0], drawn[0]))

    def test_subset_spread(self):
        first = self.table['target_first'].astype(float)
        self.assertEqual(errors.subset_spread(self.held(first, 1 - first), 30), (0.0, 1.0, 1.0))
        # trials wholly right or wholly wrong, with equal numbers of scored steps: binomial
        wrong = np.random.RandomState(0).rand(4000) < 0.2
        result = {'scored_count': np.full(4000, 10), 'wrong_count': np.where(wrong, 10, 0)}
        spread, low, high = errors.subset_spread(result, 100, draws=4000)
        share = 1 - wrong.mean()
        self.assertAlmostEqual(spread, np.sqrt(share * (1 - share) / 100), delta=0.004)
        self.assertTrue(low < share - 0.04 and high > share + 0.04, (low, high))
        self.assertEqual(errors.subset_spread(result, 100, draws=4000), (spread, low, high))
        self.assertLess(errors.subset_spread(result, 400, draws=4000)[0], 0.6 * spread)

    def test_scored_steps_leave_out_the_first_quarter_of_the_response(self):
        scored = errors.scored_steps(np.array([10, 20]), 30, 40)
        # the response starts 2 steps (100 ms) after fixation off: 18 and 8 steps, less a quarter
        self.assertEqual(scored.sum(1).tolist(), [14, 6])
        self.assertTrue(scored[0, 16:].all() and not scored[0, :16].any())
        self.assertTrue(scored[1, 24:].all() and not scored[1, :24].any())

    def test_angle_accuracy_matches_compute_acc(self):
        net = new_net(self.net_params)
        generator = torch.Generator().manual_seed(1)
        outputs = self.labels + 0.6 * torch.randn(self.labels.shape, generator=generator)
        outputs[::3] *= 0.03          # direction outputs small enough to count as zero
        library = float(net.compute_acc(outputs, self.labels, self.mask, self.inputs,
                                        mode='angle', isvalid=False)[0])
        result = errors.analyse(outputs.numpy(), self.table, self.prefs, self.dt)
        own = result['step_correct'][result['scored']].mean()
        self.assertAlmostEqual(library, own, places=6)
        self.assertTrue(0.2 < own < 0.9, own)
        self.assertAlmostEqual(errors.scores(result, self.table)[1], own, places=12)
        # the wrong steps of the groups of a split add up to all of them
        levels = errors.level_groups(np.abs(self.table['diff_attended']))
        shares = [errors.scores(result, self.table, mask)[5] for _, mask in levels]
        self.assertAlmostEqual(sum(shares), 1.0, places=12)
        wrong = (result['scored'] & ~result['step_correct']).sum(1)
        self.assertAlmostEqual(shares[0], wrong[levels[0][1]].sum() / wrong.sum(), places=12)

    def test_weights_and_lean_of_a_held_output(self):
        rng = np.random.RandomState(0)
        weight1, weight2 = rng.uniform(-0.2, 1.3, (2, len(self.u1)))
        result = self.held(weight1, weight2)
        first, opposite = self.table['target_first'], self.table['separation'] == 180
        np.testing.assert_allclose(result['lean_first'], 0.5 + (weight1 - weight2) / 2, atol=1e-12)
        np.testing.assert_allclose(result['lean_target'], np.where(first, 1, -1) * (weight1 - weight2) / 2 + 0.5,
                                   atol=1e-12)
        np.testing.assert_allclose(result['weight_target'][~opposite], np.where(first, weight1, weight2)[~opposite],
                                   atol=1e-12)
        np.testing.assert_allclose(result['weight_other'][~opposite], np.where(first, weight2, weight1)[~opposite],
                                   atol=1e-12)
        # two opposite directions leave only the difference of the weights defined
        self.assertTrue(opposite.any() and np.isnan(result['weight_target'][opposite]).all())
        self.assertTrue(np.isnan(result['weight_other'][opposite]).all())

    def test_an_output_on_one_stimulus(self):
        first = self.table['target_first']
        on_target = self.held(first.astype(float), (~first).astype(float))
        np.testing.assert_allclose(on_target['lean_target'], 1.0, atol=1e-12)
        np.testing.assert_allclose(on_target['angle_target'], 0.0, atol=1e-5)
        np.testing.assert_array_equal(on_target['rounds_to'], self.table['target'])
        self.assertTrue(on_target['step_correct'].all() and on_target['step_nearer'].all())
        np.testing.assert_allclose(errors.scores(on_target, self.table)[1:], (1.0, 1.0, 1.0, 1.0, 0.0), atol=1e-12)

        on_other = self.held((~first).astype(float), first.astype(float))
        np.testing.assert_allclose(on_other['lean_target'], 0.0, atol=1e-12)
        np.testing.assert_allclose(on_other['angle_target'], self.table['separation'], atol=1e-5)
        np.testing.assert_array_equal(on_other['rounds_to'], self.other)
        self.assertFalse(on_other['step_correct'].any() or on_other['step_nearer'].any())
        # with every step wrong, a group's share of the wrong steps is its share of the scored steps
        opposite = self.table['separation'] == 180
        scored = on_other['scored'].sum(1)
        np.testing.assert_allclose(errors.scores(on_other, self.table)[1:], (0.0, 0.0, 0.0, 0.0, 1.0), atol=1e-12)
        self.assertAlmostEqual(errors.scores(on_other, self.table, opposite)[5], scored[opposite].sum() / scored.sum(),
                               places=12)

    def test_an_output_between_the_stimuli(self):
        first, apart = self.table['target_first'], self.table['separation'] != 180
        limit = 180.0 / len(self.prefs)

        def mixed(share_of_other):
            """Weight 1 on the target's direction and this weight on the other's."""
            return self.held(np.where(first, 1.0, share_of_other), np.where(first, share_of_other, 1.0))

        # for 8 directions the output rounds to the target while the other's weight is below
        # tan(22.5 degrees) = 0.414 of the target's, whether the stimuli are 90 or 135 degrees apart
        self.assertAlmostEqual(np.tan(np.radians(limit)), 0.4142, places=4)
        for share, rounds in ((0.40, True), (0.43, False)):
            result = mixed(share)
            self.assertTrue(((result['rounds_to'] == self.table['target'])[apart] == rounds).all())
            self.assertTrue(((result['angle_target'] < limit)[apart] == rounds).all())
            self.assertTrue((result['lean_target'] > 0.5).all())
            np.testing.assert_allclose(result['weight_other'][apart], share, atol=1e-12)
        half = mixed(1.0)
        np.testing.assert_allclose(half['lean_target'], 0.5, atol=1e-12)
        self.assertFalse(((half['rounds_to'] == self.table['target']) | (half['rounds_to'] == self.other))[apart].any())

    def test_dprime(self):
        table = {'target_first': np.array([True, True, False, False])}
        result = {'lean_first': np.array([0.6, 0.8, 0.2, 0.4])}
        everything = np.ones(4, dtype=bool)
        self.assertAlmostEqual(errors.dprime(result, table, everything), 4.0)       # means 0.4 apart, sd 0.1
        self.assertAlmostEqual(errors.dprime({'lean_first': 1 - result['lean_first']}, table, everything), -4.0)
        self.assertTrue(np.isnan(errors.dprime(result, table, np.array([True, True, True, False]))))

    def test_groups_cover_every_trial_once(self):
        for groups in (errors.quantile_groups(self.table['mean_attended']),
                       errors.level_groups(np.abs(self.table['diff_attended'])),
                       errors.level_groups(self.table['separation'])):
            self.assertTrue((np.sum([mask for _, mask in groups], axis=0) == 1).all())
        fifths = errors.quantile_groups(self.table['mean_attended'])
        self.assertEqual(len(fifths), 5)
        self.assertLessEqual(max(mask.sum() for _, mask in fifths) - min(mask.sum() for _, mask in fifths), 1)
        self.assertEqual([name for name, _ in errors.level_groups(np.abs(self.table['diff_attended']))],
                         ['0.16', '0.32', '0.64'])

    def test_lean_fit_recovers_planted_effects(self):
        table, first = self.table, self.table['target_first']
        sign = np.where(first, 1, -1)
        lean = (0.6 + 0.5 * np.round(np.abs(table['diff_attended']), 2) + 0.04 * first
                + 0.003 * np.where(first, table['duration1'], table['duration2'])
                - 0.2 * sign * table['diff_unattended'])
        rows, explained = errors.lean_fit({'lean_target': lean}, table)
        found = {name: (coefficient, change) for name, coefficient, _, change, _ in rows}
        planted = {'target shown first': 0.04, 'duration of the target (steps)': 0.003,
                   'unattended difference toward the target': -0.2}
        self.assertEqual(len(found), 8)
        for name, (coefficient, change) in found.items():
            self.assertAlmostEqual(coefficient, planted.get(name, 0.0), places=8, msg=name)
        self.assertAlmostEqual(found['target shown first'][1], 0.04, places=8)       # 0 to 1
        low, high = np.quantile(sign * table['diff_unattended'], [0.05, 0.95])
        self.assertAlmostEqual(found['unattended difference toward the target'][1], -0.2 * (high - low), places=8)
        self.assertAlmostEqual(explained, 1.0, places=8)

        noisy = lean + 0.05 * np.random.RandomState(0).randn(len(lean))
        rows, explained = errors.lean_fit({'lean_target': noisy}, table)
        for name, coefficient, error, _, _ in rows:
            self.assertGreater(error, 0.0)
            self.assertLess(abs(coefficient - planted.get(name, 0.0)), 5 * error, name)
        self.assertLess(explained, 1.0)

    def test_since_go_counts_every_response_step(self):
        result = self.held(self.table['target_first'].astype(float), (~self.table['target_first']).astype(float))
        rows = errors.since_go(result, self.table)
        steps = self.inputs.shape[1]
        self.assertEqual(sum(row[1] for row in rows), int((steps - self.table['go']).sum()))
        self.assertEqual(rows[0][0], 0)
        self.assertTrue(all(row[2] == 1.0 and row[3] == 1.0 for row in rows))


class TestContextDelayDmErrorsScript(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.output = self.root / 'results'

    def save_run(self, name, ruleset, rules, train_params=None, **net_settings):
        task_params, net_params = setup(ruleset)
        folder = self.root / name / 'seed0'
        folder.mkdir(parents=True)
        for index, rule in enumerate(rules):
            saved = {'net_params': dict(net_params, **net_settings), 'task_params': task_params,
                     'state_dict': new_net(net_params, seed=index).state_dict(),
                     'learning_rule': rule, 'ruleset': ruleset}
            if train_params is not None:
                saved['train_params'] = train_params
            torch.save(saved, folder / f'{rule}.pt')
        return self.root / name

    def run_script(self, *arguments, expected_returncode=0):
        environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg')
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *map(str, arguments), '--output-dir', str(self.output)],
            cwd=self.root, env=environment, capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, expected_returncode, result.stdout + '\n' + result.stderr)
        return result

    def test_default_output_directory_is_next_to_the_script(self):
        class ParsedDefaults(Exception):
            pass

        def check_defaults(parser, *_):
            self.assertEqual(parser.get_default('output_dir'), SCRIPT.with_suffix(''))
            self.assertEqual(parser.get_default('rules'), ['bptt', 'local_diag_rflo', 'local_direct'])
            raise ParsedDefaults

        with patch.object(argparse.ArgumentParser, 'parse_args', check_defaults):
            with self.assertRaises(ParsedDefaults):
                errors.main(['some_run'])

    def test_script_writes_the_log_the_results_and_the_figure(self):
        run = self.save_run('dmpn_contextdelaydm1_small', 'contextdelaydm1', ['bptt', 'local_direct'])
        before = {path: path.read_bytes() for path in run.rglob('*.pt')}
        result = self.run_script(run, '--trials', 150, '--chunk', 64)
        stem = 'dmpn_contextdelaydm1_small_seed0'
        self.assertEqual(sorted(path.name for path in self.output.iterdir()),
                         [f'{stem}.log', f'{stem}.npz', f'{stem}.png'])
        log = (self.output / f'{stem}.log').read_text()
        self.assertIn('task contextdelaydm1 (attended modality 1)', log)
        self.assertIn('No checkpoint of local_diag_rflo', log)
        self.assertIn('══ BPTT ══', log)
        for line in ("rounds to the target's direction", 'nearer the target, does not round to it',
                     'nearer the other stimulus, does not round to the target'):
            self.assertEqual(log.count(line), 2, line)
        self.assertIn('══ direct ══', log)
        self.assertNotIn('══ diagonal RFLO ══', log)
        self.assertNotIn('Traceback', result.stderr)
        # the two angle accuracies of each rule are printed with their difference
        differences = [float(line.split('(difference ')[1].rstrip(')')) for line in log.splitlines()
                       if 'angle accuracy per scored step' in line]
        self.assertEqual(len(differences), 2)
        self.assertLess(max(differences), 1e-6)

        with np.load(self.output / f'{stem}.npz') as saved:
            self.assertEqual(saved['rules'].tolist(), ['bptt', 'local_direct'])
            self.assertEqual(str(saved['ruleset']), 'contextdelaydm1')
            self.assertEqual(saved['trial/target'].shape, (150,))
            for rule in ('bptt', 'local_direct'):
                for key in ('lean_target', 'lean_first', 'angle_target', 'weight_target', 'weight_other',
                            'rounds_to', 'step_accuracy'):
                    self.assertEqual(saved[f'{rule}/{key}'].shape, (150,), key)
                self.assertEqual(saved[f'{rule}/mean_output'].shape, (150, 2))
                first = saved['trial/target_first']
                np.testing.assert_allclose(saved[f'{rule}/lean_target'],
                                           np.where(first, saved[f'{rule}/lean_first'], 1 - saved[f'{rule}/lean_first']))
                library = float(saved[f'{rule}/library_angle_accuracy'])
                scored = saved['trial/scored_steps']
                np.testing.assert_array_equal(
                    scored, errors.scored_steps(saved['trial/go'], int(saved['n_steps']), 40).sum(1))
                self.assertAlmostEqual(library, (saved[f'{rule}/step_accuracy'] * scored).sum() / scored.sum(),
                                       places=6)
        self.assertGreater((self.output / f'{stem}.png').stat().st_size, 20000)
        self.assertEqual(before, {path: path.read_bytes() for path in run.rglob('*.pt')})

        # a second call for the same run and seed replaces the three files
        self.run_script(run, '--trials', 150, '--rules', 'bptt')
        self.assertEqual(sorted(path.name for path in self.output.iterdir()),
                         [f'{stem}.log', f'{stem}.npz', f'{stem}.png'])
        self.assertNotIn('══ direct ══', (self.output / f'{stem}.log').read_text())
        with np.load(self.output / f'{stem}.npz') as saved:
            self.assertEqual(saved['rules'].tolist(), ['bptt'])

    def test_validation_set_option(self):
        run = self.save_run('dmpn_contextdelaydm1_small', 'contextdelaydm1', ['bptt'],
                            train_params={'valid_n_batch': 60})
        stem = 'dmpn_contextdelaydm1_small_seed0'
        self.run_script(run, '--trials', 150)
        log = (self.output / f'{stem}.log').read_text()
        self.assertIn('Trials: 150 new trials of', log)
        self.assertIn("on random sets of 60 of these trials, the size of the run's validation set", log)
        kept = {path.name: path.read_bytes() for path in self.output.iterdir()}

        # the validation set goes to a log and results of its own, with no figure, whatever
        # --trials and --trial-seed say
        self.run_script(run, '--validation-set', '--trials', 150, '--trial-seed', 3)
        names = [f'{stem}.{kind}' for kind in ('log', 'npz', 'png')] + \
            [f'{stem}_validation.{kind}' for kind in ('log', 'npz')]
        self.assertEqual(sorted(path.name for path in self.output.iterdir()), sorted(names))
        self.assertEqual(kept, {name: (self.output / name).read_bytes() for name in kept})
        log = (self.output / f'{stem}_validation.log').read_text()
        self.assertIn("Trials: the 60 trials of the run's validation set of", log)
        self.assertNotIn('on random sets of', log)
        task_params = torch.load(run / 'seed0' / 'bptt.pt', map_location='cpu', weights_only=False)['task_params']
        seed = task_params['hp']['seed']
        _, table, _ = errors.make_trials(task_params, 1, 60, seed, 'cpu', torch.float32)
        with np.load(self.output / f'{stem}_validation.npz') as saved:
            self.assertEqual(int(saved['trial_seed']), seed)
            for key in ('target', 'go', 'diff_attended'):
                np.testing.assert_array_equal(saved[f'trial/{key}'], table[key])

    def test_validation_set_needs_what_the_run_stored(self):
        run = self.save_run('dmpn_contextdelaydm1_small', 'contextdelaydm1', ['bptt'])
        result = self.run_script(run, '--validation-set', expected_returncode=1)
        self.assertIn('--validation-set needs a checkpoint that stores the size of the validation set', result.stderr)
        run = self.save_run('dmpn_contextdelaydm1_normalized', 'contextdelaydm1', ['bptt'],
                            train_params={'valid_n_batch': 60}, input_normalize=True)
        result = self.run_script(run, '--validation-set', expected_returncode=1)
        self.assertIn('cannot rebuild the validation set of a run with --input-normalize', result.stderr)
        self.assertFalse(self.output.exists())

    def test_script_refuses_other_tasks_and_missing_checkpoints(self):
        other = self.save_run('dmpn_delaygo_small', 'delaygo', ['bptt'])
        result = self.run_script(other, '--trials', 20, expected_returncode=1)
        self.assertIn('this analysis reads one of contextdelaydm1, contextdelaydm2', result.stderr)
        run = self.save_run('dmpn_contextdelaydm1_small', 'contextdelaydm1', ['bptt'])
        result = self.run_script(run, '--seed', 3, expected_returncode=1)
        self.assertIn('no checkpoint of', result.stderr)
        result = self.run_script(self.root / 'absent', expected_returncode=1)
        self.assertIn('no run folder', result.stderr)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
