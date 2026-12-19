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
        self.assertEqual((row['input_tokens'], row['output_tokens']), (5_000_000, 500_000))
        self.assertIsNone(row['provider'])
        self.assertAlmostEqual(row['cost'], 14)
        self.assertAlmostEqual(row['average'], 2.8)

    def test_no_survivors_or_partial_usage(self):
        self.first.update(status='timeout', usage=None)
        row = build.summarize(self.entry, self.preset)
        self.assertEqual(row['score'], 0)
        for key in ['speed', 'cells', 'input_tokens', 'output_tokens', 'cost', 'average']:
            self.assertIsNone(row[key])
        self.assertIsNone(build.cost(self.entry['results']['tarfind']['usage'], None))

    def test_token_totals_do_not_require_prices(self):
        row = build.summarize(dict(self.entry, prices=None), self.preset)
        self.assertEqual((row['input_tokens'], row['output_tokens']), (5_000_000, 500_000))
        self.assertIsNone(row['cost'])
        task = row['results']['nettle-sha256']
        self.assertEqual((task['input_tokens'], task['output_tokens']), (1_000_000, 100_000))
        base = dict(input_tokens=1_000_000, cached_input_tokens=200_000, output_tokens=100_000)
        for usage in [dict(base, cached_input_tokens=1_000_001),
                      dict(base, input_tokens=True),
                      dict(base, output_tokens=-1)]:
            self.first['usage'] = usage
            with self.assertRaises(ValueError):
                build.summarize(self.entry, self.preset)

    def test_budget_statuses_are_distinct_zero_score_outcomes(self):
        for status in ('timeout', 'budget_exhausted', 'no_submission'):
            self.first.update(status=status)
            row = build.summarize(self.entry, self.preset)
            self.assertEqual(row['score'], 0)
            self.assertEqual(row['results']['nettle-sha256']['status'], status)

    def test_reject_invalid_batches(self):
        self.first.update(reference_cycles=105, num_cells=100_000)
        build.summarize(self.entry, self.preset)
        for fields in [dict(num_cells=100_001), dict(reference_cycles=104), dict(status='infra_error')]:
            with patch.dict(self.first, fields), self.assertRaises(ValueError):
                build.summarize(self.entry, self.preset)
        del self.entry['results']['tarfind']
        with self.assertRaises(ValueError):
            build.summarize(self.entry, self.preset)

    def test_configuration_metadata(self):
        row = build.summarize(self.entry, self.preset)
        self.assertIsNone(row['reasoning_effort'])
        self.assertIsNone(row['plan_first'])
        for fields in [dict(plan_first='false'), dict(plan_first=0), dict(reasoning_effort=' '),
                       dict(reasoning_effort=True)]:
            with self.assertRaises(ValueError):
                build.summarize(dict(self.entry, **fields), self.preset)
        row = build.summarize(dict(self.entry, provider=' HKUST(GZ) '), self.preset)
        self.assertEqual(row['provider'], 'HKUST(GZ)')
        for provider in ('', ' ', True):
            with self.assertRaises(ValueError):
                build.summarize(dict(self.entry, provider=provider), self.preset)

    def test_effort_and_plan_distinguish_configurations(self):
        with TemporaryDirectory() as d, patch.object(build, 'ROOT', Path(d)):
            (Path(d) / 'web').mkdir()
            source = Path(d) / 'results.json'
            entries = [dict(self.entry, reasoning_effort=effort, plan_first=plan)
                       for effort, plan in [('high', False), ('high', True), ('low', True)]]
            source.write_text(json.dumps({'mini': entries}))
            build.build()
            js = (Path(d) / '_site/data.js').read_text()
            rows = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))['suites']['mini']['entries']
            self.assertEqual([(r['reasoning_effort'], r['plan_first']) for r in rows],
                             [('high', False), ('high', True), ('low', True)])
            self.assertEqual(len({r['score'] for r in rows}), 1)
            entries.append(dict(entries[0], reasoning_effort=' HIGH '))
            source.write_text(json.dumps({'mini': entries}))
            with self.assertRaisesRegex(ValueError, 'duplicate configuration'):
                build.build()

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
            self.assertNotIn('cached_input_tokens', js)
            output = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))
            self.assertEqual(output['suites']['full']['entries'], [])
            entries = output['suites']['mini']['entries']
            self.assertEqual(len(entries), 1)
            self.assertEqual((entries[0]['input_tokens'], entries[0]['output_tokens']), (5_000_000, 500_000))
            self.assertEqual(entries[0]['results']['nettle-sha256']['input_tokens'], 1_000_000)
