import builtins
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core import app_log


class SessionLogTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for name, value in (("LOGS", Path(directory.name)), ("_handle", None), ("_session_path", None)):
            override = patch.object(app_log, name, value)
            override.start()
            self.addCleanup(override.stop)
        self.addCleanup(app_log._close_handle)

    def test_lazy_log_opens_one_owned_handle_and_preserves_start_event(self):
        with patch.object(app_log, "open", wraps=builtins.open, create=True) as opened:
            app_log.info("test", "first")
            handle = app_log._handle
            app_log.error("test", "second")
            self.assertIs(app_log._handle, handle)
            self.assertEqual(opened.call_count, 1)
        contents = app_log._session_path.read_text(encoding="utf-8")
        self.assertEqual(contents.count("INFO app: start"), 1)
        self.assertIn("INFO test: first", contents)
        self.assertIn("ERROR test: second", contents)

    def test_concurrent_lazy_writes_share_one_handle(self):
        with patch.object(app_log, "open", wraps=builtins.open, create=True) as opened:
            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(lambda i: app_log.info("parallel", str(i)), range(24)))
            self.assertEqual(opened.call_count, 1)
        contents = app_log._session_path.read_text(encoding="utf-8")
        self.assertEqual(contents.count("INFO parallel:"), 24)

    def test_close_is_idempotent_and_late_writes_do_not_reopen(self):
        app_log.SessionStream().write("raw stream")
        handle = app_log._handle
        with patch.object(app_log, "init_session", side_effect=AssertionError("recursive log")):
            app_log._close_handle()
            app_log._close_handle()
        self.assertTrue(handle.closed)
        with patch.object(app_log, "open", side_effect=AssertionError("reopened"), create=True):
            app_log.info("test", "after shutdown")
            app_log.SessionStream().write("after shutdown")
        self.assertIsNone(app_log._handle)

    def test_close_attempts_close_even_if_flush_fails(self):
        handle = Mock()
        handle.flush.side_effect = OSError("disk error")
        handle.close.side_effect = ValueError("already closed")
        app_log._handle = handle
        app_log._close_handle()
        app_log._close_handle()
        handle.flush.assert_called_once()
        handle.close.assert_called_once()
        self.assertIsNone(app_log._handle)

    def test_failed_open_does_not_latch_an_unusable_session_path(self):
        with patch.object(app_log, "open", side_effect=OSError("unavailable"), create=True):
            app_log.info("test", "lost")
        self.assertIsNone(app_log._session_path)
        app_log.info("test", "retry")
        self.assertIn("test: retry", app_log._session_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
