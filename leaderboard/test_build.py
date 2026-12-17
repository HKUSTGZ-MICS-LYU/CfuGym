import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from leaderboard import build


class LeaderboardTest(unittest.TestCase):
    def setUp(self):
        self.preset = build.PRESETS['mini']
        self.entry = dict(model='test', agent='test', language='verilog', results={})
        self.entry['prices'] = dict(input=2, cached=1, output=10)
        for t in self.preset['tasks']:
            self.entry['results'][t] = dict(status='failed', usage=dict(
                input_tokens=1_000_000, cached_input_tokens=200_000, output_tokens=100_000))
        self.first = self.entry['results']['nettle-sha256']
        self.first.update(status='passed', reference_cycles=200, cfu_cycles=100, num_cells=10_000)

    def test_mini_weights_and_unweighted_costs(self):
        row = build.summarize(self.entry, self.preset)
        self.assertAlmostEqual(row['score'], 50 / 1.1 * 4 / 19)
        self.assertEqual((row['passed'], row['speed'], row['cells']), (1, 2, 10_000))
        self.assertAlmostEqual(row['cost'], 14)
        self.assertAlmostEqual(row['average'], 2.8)

    def test_no_survivors_or_partial_usage(self):
        self.first.update(status='timeout', usage=None)
        row = build.summarize(self.entry, self.preset)
        self.assertEqual(row['score'], 0)
        for key in ['speed', 'cells', 'cost', 'average']:
            self.assertIsNone(row[key])
        self.assertIsNone(build.cost(self.entry['results']['tarfind']['usage'], None))

    def test_reject_invalid_batches(self):
        self.first.update(reference_cycles=105, num_cells=100_000)
        build.summarize(self.entry, self.preset)
        for fields in [dict(num_cells=100_001), dict(reference_cycles=104), dict(status='infra_error')]:
            with patch.dict(self.first, fields), self.assertRaises(ValueError):
                build.summarize(self.entry, self.preset)
        del self.entry['results']['tarfind']
        with self.assertRaises(ValueError):
            build.summarize(self.entry, self.preset)

    def test_missing_results_leaves_both_suites_empty(self):
        with TemporaryDirectory() as d, patch.object(build, 'ROOT', Path(d)):
            (Path(d) / 'web').mkdir()
            build.build()
            js = (Path(d) / '_site/data.js').read_text()
            suites = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))['suites']
            for name in ('full', 'mini'):
                self.assertEqual(suites[name]['entries'], [])

    def test_build_does_not_mix_or_copy_private_fields(self):
        with TemporaryDirectory() as d, patch.object(build, 'ROOT', Path(d)):
            (Path(d) / 'web').mkdir()
            self.entry['private'] = 'sensitive'
            (Path(d) / 'results.json').write_text(json.dumps({'mini': [self.entry]}))
            build.build()
            js = (Path(d) / '_site/data.js').read_text()
            self.assertNotIn('sensitive', js)
            self.assertNotIn('input_tokens', js)
            output = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))
            self.assertEqual(output['suites']['full']['entries'], [])
            self.assertEqual(len(output['suites']['mini']['entries']), 1)
