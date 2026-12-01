"""scripts/analysis/top1_chains.py: the chain model against the network train_mpn.py
builds (final-step logits, loss and every BPTT gradient, also with the modulation bound
active), its initial scales, the independence of the blocks, --resume and the refusal to
overwrite a tag, the summary's "stays" rule and the split of a chain's tuning into parts."""
import contextlib
import io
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


def reference(symbols, width, delay, seed):
    """The network of the reference command; train_mpn.py's settings are put back after."""
    with patch.dict(train_mpn.__dict__), contextlib.redirect_stdout(io.StringIO()):
        return chains.reference_network(symbols, width, delay, seed)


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
        net, batch, loss = reference(3, 12, 2, seed=5)
        for scale in (1.0, 3.0):
            with torch.no_grad():
                net.W_initial_linear.weight.mul_(scale)
            gaps = chains.check(net, batch, loss)
            # the share of (trial, chain) pairs whose modulation ends the trial at its bound
            at_bound = [float((layer.M.abs() == 1).sum() / len(batch[0]) / layer.n_output)
                        for layer in net.mp_layers]
            self.assertGreater(max(at_bound), 0.01)
            for name, gap in gaps.items():
                with self.subTest(quantity=name, scale=scale):
                    self.assertLess(gap, 1e-12)
        self.assertGreater(min(at_bound), 0.005)       # with the larger embedding, in both layers

    def test_only_permutation_routing_is_a_set_of_chains(self):
        net, _, _ = reference(3, 12, 2, seed=5)
        net.mp_layers[1].routing_index[0] = net.mp_layers[1].routing_index[1]
        with self.assertRaises(ValueError):
            chains.chain_index(net)

    def test_initial_scales_are_the_network_s(self):
        symbols, width = 4, 1024
        net, _, _ = reference(symbols, width, 2, seed=3)
        network = chains.chain_params(net)
        block = chains.init_block(symbols, width, np.random.RandomState(3))
        self.assertEqual(float(net.b_output.abs().max()), 0.0)
        for name in chains.NAMES:
            ours, theirs = np.asarray(block[name]), network[name].numpy()
            self.assertEqual(ours.shape, theirs.shape)
            with self.subTest(parameter=name):
                if name in ('beta', 'b1', 'b2'):         # Gaussian: compare the spread
                    self.assertLess(abs(ours.std() / theirs.std() - 1), 0.15)
                    self.assertLess(abs(ours.std() * math.sqrt(width) - 1), 0.1)
                else:                                    # uniform: compare the bound
                    self.assertLess(abs(np.abs(ours).max() / np.abs(theirs).max() - 1), 0.05)
        self.assertLess(abs(np.abs(block['w1']).max() / math.sqrt(3) - 1), 0.02)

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
            for name in chains.NAMES:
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
                handle.write('5\t0.00\t0\t6\t6' + '\t0.00000' * 7 + '\n')
            printed = run('train', *setting, '--steps', 6, '--tag', 'halves', '--resume')
            self.assertIn('steps 3..6', printed)
            straight, halves = (last_snapshot(folder, tag, 6) for tag in ('straight', 'halves'))
            self.assertEqual(straight['config'], halves['config'])
            for name in chains.NAMES:
                with self.subTest(parameter=name):
                    torch.testing.assert_close(halves['params'][name], straight['params'][name],
                                               rtol=1e-6, atol=1e-8)

            def rows(tag):
                lines = (Path(folder) / f'{tag}_metrics.tsv').read_text().splitlines()
                return [line.split('\t') for line in lines[1:]]

            self.assertEqual([row[0] for row in rows('halves')], ['0', '0', '3', '3', '6', '6'])
            for mine, theirs in zip(rows('halves'), rows('straight')):
                self.assertEqual(mine[:1] + mine[2:5], theirs[:1] + theirs[2:5])
                np.testing.assert_allclose([float(v) for v in mine[5:]], [float(v) for v in theirs[5:]], atol=2e-5)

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

    def test_summary_tuning_and_readout_read_a_run(self):
        with tempfile.TemporaryDirectory() as folder:
            run('train', *SMALL, '--widths', 6, 10, '--steps', 6, '--snap-every', 3, '--tag', 'tiny',
                '--output-dir', folder)
            printed = run('summary', 'tiny', '--curve', 2, '--output-dir', folder)
            self.assertIn('symbols=3, logged to step 6', printed)
            self.assertIn('(K-1)^3 = 8', printed)
            printed = run('tuning', 'tiny', '--trials', 540, '--device', 'cpu', '--output-dir', folder)
            for expected in ('block 0: width 6', 'block 1: width 10', ' of 10 '):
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
