"""scripts/analysis/top1_chains.py: the chain model against the network train_mpn.py
builds with one to four MP layers (final-step logits, loss and every gradient of bptt,
local_direct and local_diag_rflo, also with the modulation bound active), its initial
scales, the independence of the blocks, the rules trained side by side, --resume and the
refusal to overwrite a tag, a run stored before --rules and --layers, the summary's
"stays" rule and the split of a chain's tuning into parts."""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import _bootstrap

sys.path.insert(0, str(_bootstrap.ROOT / 'scripts' / 'analysis'))
import top1_chains as chains  # noqa: E402
import train_mpn  # noqa: E402


NAMES = chains.names(2)       # the parameters of the default two MP layers


def reference(symbols, width, delay, seed, layers=2):
    """The network of the reference command; train_mpn.py's settings are put back after."""
    with patch.dict(train_mpn.__dict__), contextlib.redirect_stdout(io.StringIO()):
        return chains.reference_network(symbols, width, delay, seed, layers=layers)


def run(*arguments):
    """Run the script's command line and return what it printed."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        chains.main([str(argument) for argument in arguments])
    return printed.getvalue()


def last_snapshot(folder, tag, step):
    return torch.load(Path(folder) / f'{tag}_step{step:07d}.pt', weights_only=False)


SMALL = ('--symbols', 3, '--delay', 2, '--batch-size', 16, '--valid', 32, '--log-every', 3,
         '--device', 'cpu')


class TestChainModel(unittest.TestCase):
    def test_chains_reproduce_the_network(self):
        for layers in (1, 2, 3, 4):
            net, batch, loss = reference(3, 12, 2, seed=5, layers=layers)
            self.assertEqual(len(net.mp_layers), layers)
            self.assertTrue(chains.has_reference_rules(net))
            rule = net.learning_rule
            for scale in (1.0, 3.0):
                with torch.no_grad():
                    net.W_initial_linear.weight.mul_(scale)
                gaps = chains.check(net, batch, loss)
                # the share of (trial, chain) pairs whose modulation ends the trial at its bound
                at_bound = [float((layer.M.abs() == 1).sum() / len(batch[0]) / layer.n_output)
                            for layer in net.mp_layers]
                if scale > 1:
                    self.assertGreater(max(at_bound), 0.01)
                # per rule: every parameter's gradient, and one unrouted remainder per MP layer
                self.assertEqual(len(gaps), 2 + len(chains.RULES) * (len(chains.names(layers)) + layers))
                for name, gap in gaps.items():
                    with self.subTest(layers=layers, quantity=name, scale=scale):
                        self.assertLess(gap, 1e-12)
            if layers == 2:
                self.assertGreater(min(at_bound), 0.005)   # with the larger embedding, in both layers
            self.assertEqual(net.learning_rule, rule)

        # a network with other local rules is compared under BPTT alone
        net, batch, loss = reference(3, 12, 2, seed=5)
        net.input_mode = 'match'
        self.assertFalse(chains.has_reference_rules(net))
        gaps = chains.check(net, batch, loss)
        self.assertEqual(len(gaps), 2 + len(NAMES) + 2)
        self.assertLess(max(gaps.values()), 1e-12)

    def test_the_rules_differ_in_the_mp_parameters_only(self):
        net, (inputs, labels, mask), loss_and_grad = reference(3, 12, 2, seed=5, layers=3)
        P = {name: value.requires_grad_(True) for name, value in chains.chain_params(net).items()}
        self.assertEqual(tuple(P), chains.names(3))
        self.assertEqual(chains.depth_of(P), 3)
        rates = dict(eta=float(net.mp_layers[0].eta), lam=float(net.mp_layers[0].lam))

        def loss(a):
            return loss_and_grad((a @ P['V'].T)[:, None], labels[:, -1:], mask[:, -1:])[0]

        def apart(a, b):
            return float((a - b).norm() / b.norm())

        everyone = torch.ones(12, dtype=torch.bool)
        bptt = chains.chain_gradients(P, inputs, loss, **rates)
        direct = chains.chain_gradients(P, inputs, loss, direct=everyone, **rates)
        rflo = chains.chain_gradients(P, inputs, loss, rflo=everyone, **rates)
        for local in (direct, rflo):
            for name in ('e', 'beta', 'V'):            # the embedding and the readout: BPTT's in every rule
                torch.testing.assert_close(local[name], bptt[name], rtol=1e-12, atol=0)
            for name in ('w1', 'b1', 'w2', 'b2'):      # below the top layer: neither local rule is BPTT
                self.assertGreater(apart(local[name], bptt[name]), 1e-3, name)
        for name in ('w3', 'b3'):                      # the top layer: exact under diagonal RFLO only
            torch.testing.assert_close(rflo[name], bptt[name], rtol=1e-12, atol=0)
            self.assertGreater(apart(direct[name], bptt[name]), 1e-3, name)
        for name in ('w1', 'w2'):
            self.assertGreater(apart(direct[name], rflo[name]), 1e-3, name)

        # masks apply a rule chain by chain
        some = torch.arange(12) < 5
        mixed = chains.chain_gradients(P, inputs, loss, direct=some, rflo=~some, **rates)
        for name in chains.names(3):
            parts = (mixed[name], direct[name], rflo[name])
            ours, d, r = (part.T if name == 'V' else part for part in parts)
            torch.testing.assert_close(ours[:5], d[:5], rtol=1e-12, atol=0)
            torch.testing.assert_close(ours[5:], r[5:], rtol=1e-12, atol=0)

    def test_only_permutation_routing_is_a_set_of_chains(self):
        net, _, _ = reference(3, 12, 2, seed=5)
        net.mp_layers[1].routing_index[0] = net.mp_layers[1].routing_index[1]
        with self.assertRaises(ValueError):
            chains.chain_index(net)
        net, _, _ = reference(3, 12, 2, seed=5)
        net.mp_input_routing = 'top1_abs'                # another routing is refused by name
        with self.assertRaisesRegex(ValueError, 'fixed_random_top1'):
            chains.chain_index(net)

    def test_initial_scales_are_the_network_s(self):
        symbols, width, layers = 4, 1024, 3
        net, _, _ = reference(symbols, width, 2, seed=3, layers=layers)
        network = chains.chain_params(net)
        block = chains.init_block(symbols, width, np.random.RandomState(3), layers=layers)
        self.assertEqual(tuple(block), chains.names(layers))
        self.assertEqual(float(net.b_output.abs().max()), 0.0)
        for name in chains.names(layers):
            ours, theirs = np.asarray(block[name]), network[name].numpy()
            self.assertEqual(ours.shape, theirs.shape)
            with self.subTest(parameter=name):
                if name in ('beta', 'b1', 'b2', 'b3'):   # Gaussian: compare the spread
                    self.assertLess(abs(ours.std() / theirs.std() - 1), 0.15)
                    self.assertLess(abs(ours.std() * math.sqrt(width) - 1), 0.1)
                else:                                    # uniform: compare the bound
                    self.assertLess(abs(np.abs(ours).max() / np.abs(theirs).max() - 1), 0.05)
        for name in ('w1', 'w2', 'w3'):
            self.assertLess(abs(np.abs(block[name]).max() / math.sqrt(3) - 1), 0.02)
        # the default two layers draw the same numbers as before --layers
        two = chains.init_block(symbols, 16, np.random.RandomState(3))
        self.assertEqual(tuple(two), NAMES)
        rs = np.random.RandomState(3)
        bound = math.sqrt(6 / (3 * symbols + 16))
        np.testing.assert_array_equal(two['e'], rs.uniform(-bound, bound, (16, 3 * symbols)))
        np.testing.assert_array_equal(two['beta'], rs.normal(0, 0.25, 16))
        np.testing.assert_array_equal(two['w1'], rs.uniform(-math.sqrt(3), math.sqrt(3), 16))

        # <chains>c<width>: the per-chain scales of another width, the readout's own
        self.assertEqual(chains.parse_width('64c1024'), (64, 1024))
        self.assertEqual(chains.parse_width('64'), (64, 64))
        other = chains.init_block(symbols, 64, np.random.RandomState(3), 1024)
        self.assertEqual(other['e'].shape, (64, 3 * symbols))
        bound = math.sqrt(6 / (3 * symbols + 1024))
        self.assertLessEqual(np.abs(other['e']).max(), bound)
        self.assertGreater(np.abs(other['e']).max(), 0.95 * bound)
        self.assertGreater(np.abs(other['V']).max(), 0.9 * math.sqrt(6 / (64 + symbols)))
        self.assertLess(other['beta'].std(), 2 / math.sqrt(1024))


class TestTraining(unittest.TestCase):
    def test_blocks_do_not_interact(self):
        with tempfile.TemporaryDirectory() as folder:
            run('train', *SMALL, '--widths', 6, '10c6', '--steps', 6, '--tag', 'pair', '--output-dir', folder)
            run('train', *SMALL, '--widths', 6, '--steps', 6, '--tag', 'alone', '--output-dir', folder)
            pair, alone = (last_snapshot(folder, tag, 6) for tag in ('pair', 'alone'))
            first = chains.block_params(pair, 0)
            self.assertEqual(chains.block_params(pair, 1)['w1'].shape, (10,))
            start = chains.initial_blocks(pair['config'])[0]
            for name in NAMES:
                with self.subTest(parameter=name):
                    torch.testing.assert_close(first[name], alone['params'][name], rtol=1e-4, atol=1e-6)
                    self.assertGreater(float((first[name] - torch.as_tensor(start[name])).abs().max()), 1e-4)

    def test_resume_continues_the_same_run(self):
        with tempfile.TemporaryDirectory() as folder:
            setting = (*SMALL, '--widths', 6, '10c6', '--snap-every', 3, '--output-dir', folder)
            run('train', *setting, '--steps', 6, '--tag', 'straight')
            run('train', *setting, '--steps', 3, '--tag', 'halves')
            metrics = Path(folder) / 'halves_metrics.tsv'
            with open(metrics, 'a') as handle:           # a row an interrupted run left behind
                handle.write('5\t0.00\t0\tbptt\t6\t6' + '\t0.00000' * 7 + '\n')
            printed = run('train', *setting, '--steps', 6, '--tag', 'halves', '--resume')
            self.assertIn('steps 3..6', printed)
            straight, halves = (last_snapshot(folder, tag, 6) for tag in ('straight', 'halves'))
            self.assertEqual(straight['config'], halves['config'])
            for name in NAMES:
                with self.subTest(parameter=name):
                    torch.testing.assert_close(halves['params'][name], straight['params'][name],
                                               rtol=1e-6, atol=1e-8)

            def rows(tag):
                lines = (Path(folder) / f'{tag}_metrics.tsv').read_text().splitlines()
                return [line.split('\t') for line in lines[1:]]

            self.assertEqual([row[0] for row in rows('halves')], ['0', '0', '3', '3', '6', '6'])
            for mine, theirs in zip(rows('halves'), rows('straight')):
                self.assertEqual(len(mine), len(chains.COLUMNS))
                self.assertEqual(mine[:1] + mine[2:6], theirs[:1] + theirs[2:6])
                np.testing.assert_allclose([float(v) for v in mine[6:]], [float(v) for v in theirs[6:]], atol=2e-5)

            with self.assertRaises(SystemExit):          # another setting under the same tag
                run('train', *SMALL, '--widths', 6, 10, '--steps', 9, '--tag', 'halves', '--resume',
                    '--output-dir', folder)

            # without --resume a tag that has files is refused, and its files stay as they are
            before = {path.name: path.read_bytes() for path in Path(folder).iterdir()}
            with self.assertRaises(SystemExit):
                run('train', *setting, '--steps', 6, '--tag', 'straight')
            self.assertEqual({path.name: path.read_bytes() for path in Path(folder).iterdir()}, before)
            run('train', *setting, '--steps', 3, '--tag', 'str')      # a tag that is a prefix of another is free
            self.assertTrue((Path(folder) / 'str_step0000003.pt').is_file())

    def test_rules_train_side_by_side_on_three_layers(self):
        with tempfile.TemporaryDirectory() as folder:
            setting = (*SMALL, '--widths', 6, '10c6', '--layers', 3, '--steps', 6, '--output-dir', folder)
            run('train', *setting, '--tag', 'three', '--rules', *chains.RULES)
            run('train', *setting, '--tag', 'one')
            three, one = (last_snapshot(folder, tag, 6) for tag in ('three', 'one'))
            self.assertEqual((one['config']['rules'], one['config']['layers']), (['bptt'], 3))
            self.assertEqual(tuple(three['params']), chains.names(3))
            self.assertEqual(chains.block_layout(three['config']),
                             [(rule, width, 10 if width == '10c6' else 6)
                              for rule in chains.RULES for width in ('6', '10c6')])
            start = chains.initial_blocks(three['config'])
            for block in (0, 1):
                bptt = chains.block_params(three, block)
                for name in chains.names(3):
                    with self.subTest(block=block, parameter=name):
                        # the rules start from the same parameters ...
                        for copy in (block + 2, block + 4):
                            np.testing.assert_array_equal(start[copy][name], start[block][name])
                        # ... and the BPTT blocks train as they do without the other rules
                        torch.testing.assert_close(bptt[name], chains.block_params(one, block)[name],
                                                   rtol=1e-4, atol=1e-6)
                for copy in (block + 2, block + 4):      # the local rules take the MP weights elsewhere
                    moved = chains.block_params(three, copy)
                    self.assertGreater(float((moved['w1'] - bptt['w1']).abs().max()), 1e-5)
            self.assertGreater(float((chains.block_params(three, 2)['w2']
                                      - chains.block_params(three, 4)['w2']).abs().max()), 1e-5)

            lines = (Path(folder) / 'three_metrics.tsv').read_text().splitlines()
            self.assertEqual(lines[0].split('\t'), list(chains.COLUMNS))
            self.assertEqual([line.split('\t')[2:5] for line in lines[1:7]],
                             [[str(block), rule, width] for block, (rule, width, _)
                              in enumerate(chains.block_layout(three['config']))])
            self.assertEqual(len(lines), 1 + 3 * 6)
            printed = run('summary', 'three', '--curve', 2, '--output-dir', folder)
            for rule in chains.RULES:
                self.assertIn(f'two-hop accuracy over training, {rule}', printed)
            printed = run('tuning', 'three', '--blocks', 5, '--steps', 6, '--trials', 540, '--device', 'cpu',
                          '--output-dir', folder)
            self.assertIn('block 5: local_diag_rflo, width 10c6', printed)
            printed = run('readout', 'three', '--block', 3, '--step', 6, '--trials', 540, '--device', 'cpu',
                          '--output-dir', folder)
            self.assertIn('three block 3 (local_direct, width 10c6)', printed)
            self.assertIn('|w3|', printed)
            with self.assertRaises(SystemExit):          # resuming under other rules is another setting
                run('train', *setting[:-4], '--steps', 9, '--output-dir', folder, '--tag', 'one', '--resume',
                    '--rules', 'bptt', 'local_direct')
            with self.assertRaises(SystemExit):          # and so is another number of layers
                run('train', *SMALL, '--widths', 6, '10c6', '--steps', 9, '--output-dir', folder,
                    '--tag', 'one', '--resume')

    def test_a_run_stored_before_rules_and_layers_still_reads_and_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            setting = (*SMALL, '--widths', 6, 10, '--snap-every', 3, '--output-dir', folder)
            run('train', *setting, '--steps', 6, '--tag', 'straight')
            run('train', *setting, '--steps', 3, '--tag', 'old')
            # put the run into the layout written before --rules and --layers: no keys, no column
            config = json.loads((folder / 'old.json').read_text())
            del config['rules'], config['layers']
            (folder / 'old.json').write_text(json.dumps(config))
            for path in folder.glob('old_*.pt'):
                state = torch.load(path, weights_only=False)
                del state['config']['rules'], state['config']['layers']
                torch.save(state, path)
            table = [line.split('\t') for line in (folder / 'old_metrics.tsv').read_text().splitlines()]
            column = table[0].index('rule')
            (folder / 'old_metrics.tsv').write_text(
                ''.join('\t'.join(row[:column] + row[column + 1:]) + '\n' for row in table))

            self.assertIn('bptt ', run('summary', 'old', '--output-dir', folder))
            printed = run('tuning', 'old', '--trials', 540, '--device', 'cpu', '--output-dir', folder)
            self.assertIn('block 1: bptt, width 10', printed)
            run('readout', 'old', '--block', 1, '--step', 3, '--trials', 540, '--device', 'cpu',
                '--output-dir', folder)
            run('train', *setting, '--steps', 6, '--tag', 'old', '--resume')
            old, straight = (last_snapshot(folder, tag, 6) for tag in ('old', 'straight'))
            for name in NAMES:
                with self.subTest(parameter=name):
                    torch.testing.assert_close(old['params'][name], straight['params'][name],
                                               rtol=1e-6, atol=1e-8)
            table = [line.split('\t') for line in (folder / 'old_metrics.tsv').read_text().splitlines()]
            self.assertNotIn('rule', table[0])            # the file keeps its own columns
            self.assertEqual({len(row) for row in table}, {len(chains.COLUMNS) - 1})
            self.assertEqual([row[0] for row in table[1:]], ['0', '0', '3', '3', '6', '6'])

    def test_summary_tuning_and_readout_read_a_run(self):
        with tempfile.TemporaryDirectory() as folder:
            run('train', *SMALL, '--widths', 6, 10, '--steps', 6, '--snap-every', 3, '--tag', 'tiny',
                '--output-dir', folder)
            printed = run('summary', 'tiny', '--curve', 2, '--output-dir', folder)
            self.assertIn('symbols=3, layers=2, logged to step 6', printed)
            self.assertIn('(K-1)^3 = 8', printed)
            printed = run('tuning', 'tiny', '--trials', 540, '--device', 'cpu', '--output-dir', folder)
            for expected in ('block 0: bptt, width 6', 'block 1: bptt, width 10', ' of 10 '):
                self.assertIn(expected, printed)
            self.assertEqual(sum(line.split()[:1] in (['3'], ['6']) for line in printed.splitlines()), 4)
            printed = run('readout', 'tiny', '--block', 1, '--step', 6, '--trials', 540, '--device', 'cpu',
                          '--output-dir', folder)
            for expected in ('all 10 chains in the readout', 'out: random', '|w1|'):
                self.assertIn(expected, printed)
            self.assertEqual(len(list(Path(folder).glob('tiny_tuning_*.log'))), 1)
            self.assertEqual(len(list(Path(folder).glob('tiny_readout_*.log'))), 1)
            self.assertTrue((Path(folder) / 'tiny.log').is_file())

    def test_stays(self):
        steps = np.arange(0, 70, 10)
        self.assertEqual(chains.stays(steps, np.array([0, 1, 1, 0, 1, 1, 1], dtype=bool)), 40)
        self.assertEqual(chains.stays(steps, np.array([1, 1, 1, 0, 0, 0, 0], dtype=bool)), 0)
        self.assertIsNone(chains.stays(steps, np.array([0, 1, 1, 0, 1, 1, 0], dtype=bool)))
        self.assertIsNone(chains.stays(steps[:2], np.array([1, 1], dtype=bool)))


class TestTuning(unittest.TestCase):
    def test_parts_of_a_chain_s_tuning(self):
        K, per_cell = 4, 60
        generator = torch.Generator().manual_seed(2)
        cell = torch.arange(K ** 3).repeat_interleave(per_cell)
        a, b, c = cell // K ** 2, (cell // K) % K, cell % K
        answer = torch.tensor([0.4, -0.1, 0.3, -0.6], dtype=torch.double)
        query = torch.tensor([0.9, 0.2, -0.5, 0.6], dtype=torch.double)
        pairs = torch.randn(K, K, generator=generator, dtype=torch.double)
        pairs = pairs - pairs.mean(0, keepdim=True) - pairs.mean(1, keepdim=True) + pairs.mean()
        noise = 0.05 * torch.randn(len(cell), 3, generator=generator, dtype=torch.double)
        activity = noise + torch.stack([
            answer[c],                         # follows the answer
            query[a] * pairs[b, c],            # a query response times a memory of the (b, c) pairs
            torch.zeros(len(cell), dtype=torch.double)], dim=1)
        parts = chains.cv_tuning(activity, cell, K, torch.Generator().manual_seed(5))
        self.assertEqual(set(parts), set(chains.PARTS))

        def population(values):
            return float(values.var(unbiased=False))

        # chain 0: all of its tuning is the answer part
        self.assertAlmostEqual(float(parts['C'][0]), population(answer), delta=2e-3)
        self.assertAlmostEqual(float(parts['total'][0]), population(answer), delta=2e-3)
        self.assertLess(abs(float(parts['ABC'][0])), 1e-3)
        # chain 1: three-way and (b, c) tuning, and no answer part
        three_way = population(query) * float(pairs.square().mean())
        self.assertAlmostEqual(float(parts['ABC'][1]), three_way, delta=0.03 * three_way)
        self.assertAlmostEqual(float(parts['BC'][1]), float(query.mean() ** 2 * pairs.square().mean()),
                               delta=5e-3)
        self.assertLess(abs(float(parts['C'][1])), 1e-3)
        # chain 2: noise alone leaves nothing
        for key in chains.PARTS:
            self.assertLess(abs(float(parts[key][2])), 1e-4, key)
        # the parts add up to the total
        for chain in range(3):
            self.assertAlmostEqual(sum(float(parts[key][chain]) for key in chains.PARTS[:-1]),
                                   float(parts['total'][chain]), places=10)


if __name__ == '__main__':
    unittest.main()
