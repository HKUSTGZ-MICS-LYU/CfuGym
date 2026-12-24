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
            self.entry['results'][t] = dict(status='failed', reason='speedup_floor', usage=dict(
                input_tokens=1_000_000, cached_input_tokens=200_000, output_tokens=100_000))
        self.first = self.entry['results']['nettle-sha256']
        self.first.update(status='passed', reference_cycles=200, cfu_cycles=100, num_cells=10_000)
        self.first.pop('reason')

    def vivado_record(self, **overrides):
        record = dict(
            status='passed', reference_cycles=200, cfu_cycles=100,
            part=build.VIVADO_DEFAULT_PART, target_frequency_mhz=100.0,
            setup_slack_ns=2.0, hold_slack_ns=0.1,
            cfu_area=dict(lut=14_100, ff=28_200, bram_36k=30, dsp=120),
            usage=dict(input_tokens=1_000_000, cached_input_tokens=200_000,
                       output_tokens=100_000),
        )
        record.update(overrides)
        return record

    def vivado_entry(self, **overrides):
        entry = json.loads(json.dumps(self.entry))
        entry['results']['nettle-sha256'] = self.vivado_record(**overrides)
        return entry

    def test_mini_weights_and_unweighted_costs(self):
        row = build.summarize(self.entry, self.preset)
        self.assertAlmostEqual(row['score'], 50 / 1.1 * 4 / 19)
        self.assertEqual((row['passed'], row['speed'], row['cells']), (1, 2, 10_000))
        self.assertEqual((row['input_tokens'], row['output_tokens']), (5_000_000, 500_000))
        self.assertEqual((row['cached_input_tokens'], row['cache_ratio']), (1_000_000, 0.2))
        self.assertIsNone(row['provider'])
        self.assertAlmostEqual(row['cost'], 14)
        self.assertAlmostEqual(row['average'], 2.8)

    def test_no_survivors_or_partial_usage(self):
        self.first.update(status='timeout', usage=None)
        row = build.summarize(self.entry, self.preset)
        self.assertEqual(row['score'], 0)
        for key in ['speed', 'cells', 'input_tokens', 'cached_input_tokens',
                    'cache_ratio', 'output_tokens', 'cost', 'average']:
            self.assertIsNone(row[key])
        self.assertIsNone(build.cost(self.entry['results']['tarfind']['usage'], None))

    def test_token_totals_do_not_require_prices(self):
        row = build.summarize(dict(self.entry, prices=None), self.preset)
        self.assertEqual((row['input_tokens'], row['output_tokens']), (5_000_000, 500_000))
        self.assertIsNone(row['cost'])
        task = row['results']['nettle-sha256']
        self.assertEqual((task['input_tokens'], task['cached_input_tokens'],
                          task['cache_ratio'], task['output_tokens']),
                         (1_000_000, 200_000, 0.2, 100_000))
        base = dict(input_tokens=1_000_000, cached_input_tokens=200_000, output_tokens=100_000)
        self.first['usage'] = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0)
        row = build.summarize(self.entry, self.preset)
        self.assertIsNone(row['results']['nettle-sha256']['cache_ratio'])
        self.first['usage'] = base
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
            rows = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))['rules']['naive_yosys']['suites']['mini']['entries']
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
            output = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))
            self.assertEqual(output['rule_order'], ['naive_yosys', 'vivado'])
            for rule in build.RULE_ORDER:
                for name in ('full', 'mini'):
                    self.assertEqual(output['rules'][rule]['suites'][name]['entries'], [])

    def test_build_does_not_mix_or_copy_private_fields(self):
        with TemporaryDirectory() as d, patch.object(build, 'ROOT', Path(d)):
            (Path(d) / 'web').mkdir()
            self.entry['private'] = 'sensitive'
            (Path(d) / 'results.json').write_text(json.dumps({'mini': [self.entry]}))
            build.build()
            js = (Path(d) / '_site/data.js').read_text()
            self.assertNotIn('sensitive', js)
            output = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))
            self.assertEqual(output['rules']['naive_yosys']['suites']['full']['entries'], [])
            self.assertEqual(output['rules']['vivado']['suites']['mini']['entries'], [])
            entries = output['rules']['naive_yosys']['suites']['mini']['entries']
            self.assertEqual(len(entries), 1)
            self.assertEqual((entries[0]['input_tokens'], entries[0]['output_tokens']), (5_000_000, 500_000))
            self.assertEqual((entries[0]['cached_input_tokens'], entries[0]['cache_ratio']), (1_000_000, 0.2))
            self.assertEqual(entries[0]['results']['nettle-sha256']['input_tokens'], 1_000_000)
            self.assertEqual(entries[0]['results']['nettle-sha256']['cache_ratio'], 0.2)
            self.assertEqual(entries[0]['results']['tarfind']['reason'], 'speedup_floor')

    def test_failed_reason_is_required_and_validation_rejects_bad_codes(self):
        for rule in ('naive_yosys', 'vivado'):
            entry = self.entry if rule == 'naive_yosys' else self.vivado_entry()
            row = build.summarize(entry, self.preset, rule)
            self.assertEqual(row['results']['nettle-sha256']['reason'], None)
            self.assertEqual(row['results']['tarfind']['reason'], 'speedup_floor')
            missing = dict(status='failed', usage=dict(
                input_tokens=1, cached_input_tokens=0, output_tokens=1))
            with self.assertRaisesRegex(ValueError, 'failed result must include a reason'):
                build.task_result(missing, None, rule)
            for reason in ('Speedup_Floor', 'has space', '../x', '', 'x' * 65, 5, True):
                record = dict(missing, reason=reason)
                with self.subTest(rule=rule, reason=reason), self.assertRaises(ValueError):
                    build.task_result(record, None, rule)
        optional = build.task_result(dict(
            status='timeout', reason='grade_timeout', usage=dict(
                input_tokens=1, cached_input_tokens=0, output_tokens=1)),
            None, 'naive_yosys')
        self.assertEqual(optional['reason'], 'grade_timeout')
        with self.assertRaisesRegex(ValueError, 'passed result must not include a reason'):
            build.task_result(dict(self.vivado_record(), reason='speedup_floor'), None, 'vivado')

    def test_soft_landed_over_budget_annotations_keep_the_score(self):
        annotations = dict(
            budget_exhausted=True, forced_grade=True, grade_trigger='budget_exhausted',
        )
        entry = json.loads(json.dumps(self.entry))
        entry['results']['nettle-sha256'].update(annotations)
        naive = build.summarize(entry, self.preset, 'naive_yosys')
        result = naive['results']['nettle-sha256']
        self.assertEqual(result['status'], 'passed')
        self.assertAlmostEqual(result['score'], 50 / 1.1)
        self.assertEqual(result['budget_exhausted'], True)
        self.assertEqual(result['forced_grade'], True)
        self.assertEqual(result['grade_trigger'], 'budget_exhausted')
        vivado_entry = self.vivado_entry(**annotations)
        vivado = build.summarize(vivado_entry, self.preset, 'vivado')
        result = vivado['results']['nettle-sha256']
        self.assertEqual(result['status'], 'passed')
        self.assertGreater(result['score'], 0)
        self.assertEqual(result['budget_exhausted'], True)
        self.assertEqual(result['grade_trigger'], 'budget_exhausted')

        timeout_entry = json.loads(json.dumps(self.entry))
        timeout_entry['results']['nettle-sha256'].update(
            forced_grade=True, grade_trigger='timeout'
        )
        timeout = build.summarize(timeout_entry, self.preset, 'naive_yosys')
        self.assertEqual(timeout['results']['nettle-sha256']['grade_trigger'], 'timeout')
        for bad in (dict(budget_exhausted='yes'), dict(forced_grade=1),
                    dict(grade_trigger='unknown')):
            record = dict(self.first, **bad)
            with self.assertRaises(ValueError):
                build.task_result(record, None, 'naive_yosys')

    def test_vivado_rule_derives_fmax_effective_speedup_and_area_score(self):
        self.entry['results']['nettle-sha256'] = self.vivado_record()
        row = build.summarize(self.entry, self.preset, 'vivado')
        result = row['results']['nettle-sha256']
        self.assertAlmostEqual(result['raw_speed'], 2.0)
        self.assertAlmostEqual(result['fmax_mhz'], 125.0)
        self.assertAlmostEqual(result['freq_factor'], 1.1)
        self.assertAlmostEqual(result['speed'], 2.2)
        self.assertAlmostEqual(result['area_score'], 10.0)
        expected = 100 * (1 - 1 / 2.2) / (1 + 10 / 10)
        self.assertAlmostEqual(result['score'], expected)
        self.assertAlmostEqual(row['score'], expected * 4 / 19)
        self.assertAlmostEqual(row['speed'], 2.2)
        self.assertAlmostEqual(row['raw_speed'], 2.0)
        self.assertEqual((row['fmax_mhz'], row['area_score'], row['passed']), (125.0, 10.0, 1))
        self.assertEqual((row['lut'], row['ff'], row['bram_36k'], row['dsp']),
                         (14_100, 28_200, 30, 120))

    def test_vivado_fmax_cap_reference_and_monotonicity(self):
        records = [
            self.vivado_record(setup_slack_ns=0.0),
            self.vivado_record(setup_slack_ns=2.0),
            self.vivado_record(setup_slack_ns=5.0),
        ]
        speeds = [build.task_result(r, None, 'vivado')['speed'] for r in records]
        self.assertAlmostEqual(speeds[0], 2.0)
        self.assertAlmostEqual(speeds[1], 2.2)
        self.assertAlmostEqual(speeds[2], 2.2)
        compared = build.task_result(
            self.vivado_record(reference_fmax_mhz=125.0), None, 'vivado')
        self.assertAlmostEqual(compared['freq_factor'], 1.0)
        self.assertAlmostEqual(compared['speed'], 2.0)
        slower_ref = build.task_result(
            self.vivado_record(reference_fmax_mhz=200.0), None, 'vivado')
        self.assertAlmostEqual(slower_ref['freq_factor'], 0.625)
        self.assertAlmostEqual(slower_ref['speed'], 1.25)

    def test_vivado_passed_record_requires_complete_valid_evidence(self):
        for field in ('part', 'target_frequency_mhz', 'setup_slack_ns', 'hold_slack_ns', 'cfu_area'):
            record = self.vivado_record()
            del record[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                build.task_result(record, None, 'vivado')
        mutations = [
            dict(part='unknown-part'),
            dict(target_frequency_mhz=0),
            dict(target_frequency_mhz=float('nan')),
            dict(setup_slack_ns=-0.01),
            dict(setup_slack_ns=10.0),
            dict(hold_slack_ns=-0.01),
            dict(hold_slack_ns=None),
            dict(reference_fmax_mhz=0),
            dict(cfu_area=None),
            dict(cfu_area=dict(lut=1, ff=2, bram_36k=3)),
            dict(cfu_area=dict(lut=-1, ff=2, bram_36k=3, dsp=4)),
            dict(cfu_area=dict(lut=True, ff=2, bram_36k=3, dsp=4)),
            dict(cfu_area=dict(lut=1, ff=2, bram_36k=float('inf'), dsp=4)),
            dict(reference_cycles=104, cfu_cycles=100),
            dict(num_cells=100_001),
        ]
        for fields in mutations:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                build.task_result(self.vivado_record(**fields), None, 'vivado')
        zero_area = build.task_result(
            self.vivado_record(cfu_area=dict(lut=0, ff=0, bram_36k=0, dsp=0)),
            None, 'vivado')
        self.assertEqual(zero_area['area_score'], 0.0)
        self.assertGreater(zero_area['score'], 0)

    def test_vivado_failed_statuses_are_zero_and_have_no_ppa_fields(self):
        for status in ('timeout', 'budget_exhausted', 'no_submission', 'failed', 'invalid'):
            record = dict(status=status, usage=dict(
                input_tokens=1_000_000, cached_input_tokens=200_000, output_tokens=100_000))
            if status == 'failed':
                record['reason'] = 'speedup_floor'
            result = build.task_result(record, None, 'vivado')
            self.assertEqual(result['status'], status)
            self.assertEqual(result['score'], 0)
            if status == 'failed':
                self.assertEqual(result['reason'], 'speedup_floor')
            for key in ('speed', 'raw_speed', 'fmax_mhz', 'area_score', 'lut', 'ff',
                        'bram_36k', 'dsp', 'part', 'target_frequency_mhz'):
                self.assertIsNone(result[key])

    def test_vivado_reference_fmax_uses_recorded_baseline(self):
        baseline = {
            'key': 'unit-baseline', 'status': 'passed',
            'part': build.VIVADO_DEFAULT_PART, 'target_frequency_mhz': 100.0,
            'fmax_mhz': 125.0,
        }
        result = build.task_result(
            self.vivado_record(), None, 'vivado', {'unit-baseline': baseline},
        )
        self.assertAlmostEqual(result['fmax_mhz'], 125.0)
        self.assertAlmostEqual(result['reference_fmax_mhz'], 125.0)
        self.assertAlmostEqual(result['freq_factor'], 1.0)
        self.assertAlmostEqual(result['speed'], 2.0)
        explicit = build.task_result(
            self.vivado_record(reference_fmax_mhz=100.0), None, 'vivado',
            {'unit-baseline': baseline},
        )
        self.assertAlmostEqual(explicit['reference_fmax_mhz'], 100.0)
        self.assertAlmostEqual(explicit['freq_factor'], 1.1)
        mismatched = build.task_result(
            self.vivado_record(target_frequency_mhz=200.0), None, 'vivado',
            {'unit-baseline': baseline},
        )
        self.assertAlmostEqual(mismatched['reference_fmax_mhz'], 200.0)
        keyed = build.task_result(
            self.vivado_record(baseline_key='unit-baseline'), None, 'vivado',
            {'unit-baseline': baseline},
        )
        self.assertAlmostEqual(keyed['reference_fmax_mhz'], 125.0)
        with self.assertRaisesRegex(ValueError, 'baseline_key'):
            build.task_result(
                self.vivado_record(baseline_key='missing'), None, 'vivado',
                {'unit-baseline': baseline},
            )

    def test_build_reads_recorded_vivado_baseline(self):
        with TemporaryDirectory() as d, patch.object(build, 'ROOT', Path(d)):
            (Path(d) / 'web').mkdir()
            (Path(d) / 'vivado-baseline.json').write_text(json.dumps({
                'schema': build.BASELINE_SCHEMA,
                'baselines': {'unit-baseline': {
                    'key': 'unit-baseline', 'status': 'passed',
                    'part': build.VIVADO_DEFAULT_PART,
                    'target_frequency_mhz': 100.0, 'fmax_mhz': 125.0,
                }},
            }))
            (Path(d) / 'results.json').write_text(json.dumps({
                'vivado': {'mini': [self.vivado_entry()]},
            }))
            build.build()
            js = (Path(d) / '_site/data.js').read_text()
            output = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))
            entry = output['rules']['vivado']['suites']['mini']['entries'][0]
            self.assertEqual(entry['results']['nettle-sha256']['reference_fmax_mhz'], 125.0)
            self.assertAlmostEqual(entry['results']['nettle-sha256']['freq_factor'], 1.0)

    def test_build_supports_separate_rule_suites_and_metadata(self):
        with TemporaryDirectory() as d, patch.object(build, 'ROOT', Path(d)):
            (Path(d) / 'web').mkdir()
            (Path(d) / 'results.json').write_text(json.dumps({
                'naive_yosys': {'mini': [self.entry]},
                'vivado': {'mini': [self.vivado_entry()]},
            }))
            build.build()
            js = (Path(d) / '_site/data.js').read_text()
            output = json.loads(js.removeprefix('const board = ').strip().removesuffix(';'))
            self.assertEqual(output['rule_order'], ['naive_yosys', 'vivado'])
            naive = output['rules']['naive_yosys']
            vivado = output['rules']['vivado']
            self.assertEqual(naive['label'], 'Naive Yosys Flow')
            self.assertEqual(vivado['label'], 'Vivado-based FPGA Flow')
            self.assertEqual(vivado['part_capacities'][build.VIVADO_DEFAULT_PART],
                             dict(lut=141_000, ff=282_000, bram_36k=300, dsp=1_200))
            self.assertEqual(vivado['area_weights'],
                             dict(lut=0.4, ff=0.2, bram_36k=0.2, dsp=0.2))
            self.assertEqual(len(naive['suites']['mini']['entries']), 1)
            self.assertEqual(len(vivado['suites']['mini']['entries']), 1)
            self.assertEqual(naive['suites']['mini']['entries'][0]['cells'], 10_000)
            self.assertEqual(vivado['suites']['mini']['entries'][0]['area_score'], 10.0)
            self.assertEqual(naive['suites']['mini']['entries'][0]['score'],
                             50 / 1.1 * 4 / 19)
            # Same model configuration may appear under both independent rules.
            output = build._load_rule_input({'mini': [self.entry]})
            self.assertEqual(len(output['naive_yosys']['mini']), 1)
            self.assertEqual(output['vivado'], {})
