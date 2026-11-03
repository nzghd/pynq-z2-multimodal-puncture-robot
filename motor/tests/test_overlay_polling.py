"""Fresh overlay guards must not reopen/resolve unchanged files per UART byte."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from pynq_robot.control import Rejected
from pynq_robot.overlay import _identity, _state, assert_overlay_current


class OverlayPollingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'global_state.json'
        self.record = dict(bitfile_name=str(Path(self.tmp.name)/'robot.bit'),
                           timestamp='download-1', bitfile_hash='a'*40)
        self.write(self.record)
        self.modules = patch.dict('sys.modules', {
            'pynq.pl_server.global_state': SimpleNamespace(_get_state_path=lambda: self.path)})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.overlay = SimpleNamespace(_robot_download_identity=_identity(self.record))

    def write(self, value):
        self.path.write_text(json.dumps(value), encoding='utf-8')

    def test_repeated_uart_guards_reuse_only_unchanged_file_contents(self):
        read_text = Path.read_text
        reads = []
        def counted(path, *args, **kwargs):
            reads.append(path)
            return read_text(path, *args, **kwargs)
        with patch.object(Path, 'read_text', new=counted):
            for _ in range(32):
                assert_overlay_current(self.overlay)
        self.assertEqual(len(reads), 1)

    def test_same_length_update_invalidates_next_guard(self):
        assert_overlay_current(self.overlay)
        stamp = self.path.stat().st_mtime_ns
        self.write({**self.record, 'timestamp':'download-2'})
        os.utime(self.path, ns=(stamp+1000000, stamp+1000000))
        with self.assertRaises(Rejected):
            assert_overlay_current(self.overlay)

    def test_atomic_replace_is_detected_even_with_same_size_and_mtime(self):
        assert_overlay_current(self.overlay)
        stamp = self.path.stat().st_mtime_ns
        replacement = self.path.with_suffix('.new')
        replacement.write_text(json.dumps({**self.record, 'bitfile_hash':'b'*40}), encoding='utf-8')
        os.utime(replacement, ns=(stamp, stamp))
        os.replace(replacement, self.path)
        with self.assertRaises(Rejected):
            assert_overlay_current(self.overlay)

    def test_missing_or_partial_record_never_reuses_last_good_identity(self):
        assert_overlay_current(self.overlay)
        self.path.write_text('{', encoding='utf-8')
        with self.assertRaises(Rejected):
            assert_overlay_current(self.overlay)
        self.write(self.record)
        assert_overlay_current(self.overlay)
        self.path.unlink()
        self.assertEqual(_state(), {})
        with self.assertRaises(Rejected):
            assert_overlay_current(self.overlay)

    def test_identical_identity_fields_are_resolved_once(self):
        # A different download token must still be resolved and compared anew.
        record = {**self.record, 'timestamp':'uncached-polling-token'}
        resolve = Path.resolve
        paths = []
        def counted(path, *args, **kwargs):
            paths.append(path)
            return resolve(path, *args, **kwargs)
        with patch.object(Path, 'resolve', new=counted):
            for _ in range(32):
                _identity(record)
            _identity({**record, 'timestamp':'different-polling-token'})
        self.assertEqual(len(paths), 2)


if __name__ == '__main__':
    unittest.main()
