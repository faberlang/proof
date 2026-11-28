#!/usr/bin/env python3
"""Focused tests for profiler receipt parsing and sample attribution."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('qr-static-profile', Path(__file__).with_name('profile.py'))
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)


class Attribution(unittest.TestCase):
    def test_stages_are_distinguished_and_generation_subcosts_sum(self):
        rows = [
            ['_RNvNtC_qr_static2qr6encode', '_RNvNtC_qr_static5tiled6encode'],
            ['_platform_memmove', '_RNvNtC_qr_static8temporal6encode',
             '_RNvNtC_qr_static5tiled6encode'],
            ['_RNvNtC_qr_static6sha25612digest_bytes', '_RNvNtC_qr_static5tiled6encode'],
            ['_RNvNtC_qr_static10video_wire12pack_samples'],
            ['_RNvNtC_qr_static2fs11write_bytes'],
            ['_RNvNtC_qr_static4main'],
        ]
        result = profile.classify(rows)
        self.assertEqual(result['stages_sample_counts'], {
            'tiled_generation': 3, 'sample_packing': 1, 'final_file_output': 1,
            'other_target_work': 1})
        self.assertEqual(sum(result['generation_subcost_sample_counts'].values()), 3)
        self.assertEqual(result['generation_subcost_sample_counts']['qr_encode'], 1)
        self.assertEqual(result['generation_subcost_sample_counts']['allocation_clone_or_growth'], 1)
        self.assertEqual(result['generation_subcost_sample_counts']['sha256_and_prng'], 1)

    def test_sample_packing_inline_is_not_misreported_as_a_measured_cost(self):
        result = profile.classify([['_RNvNtC_qr_static4main']])
        self.assertEqual(result['stages_sample_counts']['sample_packing'], 0)
        self.assertIn('inlines sample packing', result['stage_method'])

    def test_target_pid_selects_only_profiled_process_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'samples.xml'
            path.write_text('''<trace-query-result><node><schema name="time-profile"/>
<defs><process id="p1"><pid fmt="101">101</pid></process><process id="p2"><pid fmt="202">202</pid></process></defs>
<row><process ref="p1"/><tagged-backtrace><frame name="qr_static::main"/></tagged-backtrace></row>
<row><process ref="p2"/><tagged-backtrace><frame name="other::main"/></tagged-backtrace></row>
<row><process ref="p1"/><tagged-backtrace><frame name="qr_static::tiled::encode"/></tagged-backtrace></row>
</node></trace-query-result>''')
            rows = profile.profile_samples(path, 101)
            self.assertEqual(len(rows), 2)
            self.assertIn('qr_static::tiled::encode', rows[1][0])

    def test_launch_pid_is_read_from_instruments_toc(self):
        toc = '''<trace-toc><run><info><target><process type="launched" name="qr-static-profile" pid="55"/></target></info></run></trace-toc>'''
        self.assertEqual(profile.process_pid(toc, 'qr-static-profile'), 55)


if __name__ == '__main__':
    unittest.main()
