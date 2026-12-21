"""Fast contracts for cached whole-MiCoSoc Vivado baselines (no Vivado/sbt)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from cfubench import vivado_baseline as vb


def summary_fixture():
    return {
        'schema_version': 1, 'backend': 'vivado', 'vivado': {'version': '2025.2'},
        'part': vb.vivado.DEFAULT_PART, 'target_frequency_mhz': 100.0,
        'phase': 'post_route', 'status': 'passed',
        'soc': {
            'area': {'lut': 3059.0, 'ff': 2783.0, 'bram_36k': 128.0,
                     'dsp': 4.0, 'lutram': 98.0, 'ramb18': 0.0, 'ramb36': 128.0},
            'timing': {
                'setup': {'exists': True, 'slack_ns': 1.949, 'datapath_delay_ns': 7.612},
                'hold': {'exists': True, 'slack_ns': 0.017, 'datapath_delay_ns': 0.184},
            },
        },
        'cfu': {
            'area': {'lut': 383.0, 'ff': 547.0, 'bram_36k': 0.0,
                     'dsp': 0.0, 'lutram': 0.0, 'ramb18': 0.0, 'ramb36': 0.0},
            'timing': {},
        },
        'provenance': {'fileset_sha256': 'f' * 64},
    }


class VivadoBaselineTest(unittest.TestCase):
    def parameters(self, **kwargs):
        return vb.baseline_parameters(**kwargs)

    def record(self):
        parameters = self.parameters()
        key = vb.baseline_key(parameters)
        return vb.record_from_summary(
            summary_fixture(), parameters=parameters, key=key,
            rtl_files=[{'path': 'MiCoSoc.v', 'size': 1, 'sha256': 'a' * 64}],
            threads=4, summary_sha256='b' * 64,
        )

    def test_parameter_hash_is_canonical_and_parameter_sensitive(self):
        params = self.parameters()
        key = vb.baseline_key(params)
        self.assertEqual(key, vb.baseline_key(self.parameters()))
        self.assertRegex(key, r'^[0-9a-f]{64}$')
        self.assertIn('--mico-agent-cfu', params['gen_flags'])
        self.assertNotEqual(key, vb.baseline_key(self.parameters(target_frequency_mhz=200.0)))
        self.assertNotEqual(key, vb.baseline_key(self.parameters(fpga_part='xcau15p-ffvb676-2-e')))
        spec = {'datapath': {'vlen': 512}, 'memory': {'load': False, 'store': False}}
        self.assertNotEqual(key, vb.baseline_key(self.parameters(spec=spec)))
        for bad in ({'fpga_part': 'bad part'}, {'target_frequency_mhz': 0},
                    {'target_frequency_mhz': float('nan')}, {'target_frequency_mhz': float('inf')}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parameters(**bad)

    def test_record_derives_fmax_and_baseline_resources(self):
        record = self.record()
        self.assertAlmostEqual(record['fmax_mhz'], 1000.0 / (10.0 - 1.949))
        self.assertEqual(record['timing']['setup_slack_ns'], 1.949)
        self.assertEqual(record['timing']['hold_slack_ns'], 0.017)
        self.assertEqual(record['resources']['soc']['lut'], 3059.0)
        self.assertEqual(record['resources']['soc']['ff'], 2783.0)
        self.assertEqual(record['resources']['cfu']['lut'], 383.0)
        self.assertEqual(record['resources']['cfu']['ff'], 547.0)
        self.assertEqual(record['rtl']['fileset_sha256'], 'f' * 64)

    def test_record_rejects_failed_or_incomplete_evidence(self):
        parameters = self.parameters()
        key = vb.baseline_key(parameters)
        for mutate in (
            lambda s: s.update(status='failed'),
            lambda s: s.update(phase='post_synth'),
            lambda s: s['soc']['timing']['setup'].update(exists=False),
            lambda s: s['soc']['timing']['setup'].update(slack_ns=10.0),
            lambda s: s['cfu']['area'].pop('lut'),
            lambda s: s['cfu']['area'].update(ff=-1),
        ):
            summary = summary_fixture()
            mutate(summary)
            with self.subTest(), self.assertRaises(ValueError):
                vb.record_from_summary(
                    summary, parameters=parameters, key=key,
                    rtl_files=[{'path': 'MiCoSoc.v'}], threads=4,
                )
        with self.assertRaisesRegex(ValueError, 'key does not match'):
            vb.record_from_summary(
                summary_fixture(), parameters=parameters, key='0' * 64,
                rtl_files=[{'path': 'MiCoSoc.v'}], threads=4,
            )

    def test_cached_baseline_is_reused_without_generation_or_vivado(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parameters = self.parameters()
            key = vb.baseline_key(parameters)
            record = self.record()
            collection = {'schema': vb.COLLECTION_SCHEMA, 'baselines': {key: record}}
            vb._write_json(root / vb.RECORD_RELPATH, collection)
            with mock.patch.object(vb, '_generate_soc', side_effect=AssertionError('ran sbt')), \
                 mock.patch.object(vb, '_run_vivado', side_effect=AssertionError('ran vivado')):
                cached = vb.ensure_baseline(root=root)
            self.assertEqual(cached['key'], key)
            self.assertAlmostEqual(cached['fmax_mhz'], record['fmax_mhz'])

    def test_miss_generates_once_then_reuses_local_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parameters = self.parameters()
            key = vb.baseline_key(parameters)

            def generate(root_arg, work_rel, flags, log_path, timeout):
                self.assertEqual(Path(root_arg), root.resolve())
                self.assertIn('--mico-agent-cfu', flags)
                soc = Path(root_arg) / work_rel / 'workspace/soc'
                soc.mkdir(parents=True, exist_ok=True)
                (soc / 'MiCoSoc.v').write_text('module MiCoSoc(); endmodule\n')

            summary = summary_fixture()
            with mock.patch.object(vb, '_generate_soc', side_effect=generate), \
                 mock.patch.object(vb, '_run_vivado', return_value=(summary, 'b' * 64)) as runner:
                record = vb.ensure_baseline(root=root)
            self.assertEqual(runner.call_count, 1)
            self.assertEqual(record['key'], key)
            self.assertTrue((root / vb.RECORD_RELPATH).is_file())
            collection = json.loads((root / vb.RECORD_RELPATH).read_text())
            self.assertEqual(collection['schema'], vb.COLLECTION_SCHEMA)
            self.assertIn(key, collection['baselines'])
            with mock.patch.object(vb, '_generate_soc', side_effect=AssertionError('ran sbt')), \
                 mock.patch.object(vb, '_run_vivado', side_effect=AssertionError('ran vivado')):
                reused = vb.ensure_baseline(root=root)
            self.assertEqual(reused['key'], key)


if __name__ == '__main__':
    unittest.main()
