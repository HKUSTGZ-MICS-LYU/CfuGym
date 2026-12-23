"""Offline failure and selection contracts, without optional submodules or compilers."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cfubench import __main__ as cli, host_checks


class HostChecksTest(unittest.TestCase):
    def test_select_one(self):
        args = cli.parser().parse_args(['host-check', '--suite', 'pqclean'])
        with patch.object(host_checks, '_pqclean', return_value={}), \
                patch.object(host_checks, '_tflm') as other:
            self.assertEqual(cli.dispatch(args)['suites'], {'pqclean': {}})
            other.assert_not_called()

    def test_missing_submodule(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(host_checks, 'ROOT', Path(tmp)):
            with self.assertRaisesRegex(ValueError, 'git submodule update'):
                host_checks.run('tflm')

    def test_one_wrong_element_fails(self):
        with patch.object(host_checks, '_source', return_value=(Path('.'), 'pin')), \
                patch.object(host_checks, '_execute', side_effect=[b'', b'2 4 -128 5 0 126']):
            with self.assertRaisesRegex(ValueError, 'tflm-fc-int8'):
                host_checks.run('tflm')

    def test_wrong_transcript_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            kem = src / 'crypto_kem/ml-kem-768'
            kem.mkdir(parents=True)
            (kem / 'META.yml').write_text('nistkat-sha256: bad\n')
            with patch.object(host_checks, '_source', return_value=(src, 'pin')), \
                    patch.object(host_checks, '_execute', return_value=b'test'):
                with self.assertRaisesRegex(ValueError, 'KAT transcript mismatch'):
                    host_checks.run('pqclean')
