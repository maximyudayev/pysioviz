"""Unit tests for PlaybackEngine native `play_to` target landing, backward seek, and cancellation."""

from __future__ import annotations

import os
import unittest

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtCore, QtWidgets

from pysioviz.qt.playback_engine import PlaybackEngine


class TestPlaybackEnginePlayTo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def _pump_until(self, predicate, timeout_ms: int = 2000):
        elapsed = QtCore.QElapsedTimer()
        elapsed.start()
        while not predicate() and elapsed.elapsed() < timeout_ms:
            self.app.processEvents()
            QtCore.QThread.msleep(5)

    def test_play_to_lands_exactly_with_zero_overshoot(self):
        pe = PlaybackEngine(min_toa_s=100.0, max_toa_s=110.0, fps=30.0)
        emitted_times: list[float] = []
        reached: list[float] = []
        cancelled: list[float] = []

        pe.time_changed.connect(emitted_times.append)
        pe.target_reached.connect(reached.append)
        pe.target_cancelled.connect(cancelled.append)

        target = pe.play_to(100.25, speed=4.0)
        self.assertAlmostEqual(target, 100.25, places=6)
        self.assertTrue(pe.is_playing)
        self.assertAlmostEqual(pe.stop_target_toa_s, 100.25, places=6)

        self._pump_until(lambda: not pe.is_playing, timeout_ms=2000)

        self.assertFalse(pe.is_playing)
        self.assertIsNone(pe.stop_target_toa_s)
        self.assertAlmostEqual(pe.current_toa_s, 100.25, places=6)
        self.assertEqual(len(reached), 1)
        self.assertAlmostEqual(reached[0], 100.25, places=6)
        self.assertEqual(cancelled, [])
        # Zero overshoot: no emitted timestamp ever exceeded target
        self.assertTrue(all(t <= 100.25 + 1e-9 for t in emitted_times))
        self.assertAlmostEqual(emitted_times[-1], 100.25, places=6)

    def test_play_to_earlier_target_seeks_backward_and_pauses(self):
        pe = PlaybackEngine(min_toa_s=100.0, max_toa_s=110.0, fps=30.0)
        pe.set_time(105.0)
        reached: list[float] = []
        pe.target_reached.connect(reached.append)

        pe.play()
        self.assertTrue(pe.is_playing)

        landed = pe.play_to(102.5)
        self.assertAlmostEqual(landed, 102.5, places=6)
        self.assertFalse(pe.is_playing)
        self.assertIsNone(pe.stop_target_toa_s)
        self.assertAlmostEqual(pe.current_toa_s, 102.5, places=6)
        self.assertEqual(len(reached), 1)
        self.assertAlmostEqual(reached[0], 102.5, places=6)

    def test_manual_interruptions_cancel_play_to(self):
        for interrupt_name in ('pause', 'set_time', 'start_scrubbing', 'plain_play'):
            with self.subTest(interrupt=interrupt_name):
                pe = PlaybackEngine(min_toa_s=100.0, max_toa_s=110.0, fps=30.0)
                reached: list[float] = []
                cancelled: list[float] = []
                pe.target_reached.connect(reached.append)
                pe.target_cancelled.connect(cancelled.append)

                pe.play_to(108.0, speed=1.0)
                self.assertEqual(pe.stop_target_toa_s, 108.0)

                if interrupt_name == 'pause':
                    pe.pause()
                    self.assertFalse(pe.is_playing)
                elif interrupt_name == 'set_time':
                    pe.set_time(101.0)
                elif interrupt_name == 'start_scrubbing':
                    pe.start_scrubbing()
                    self.assertFalse(pe.is_playing)
                elif interrupt_name == 'plain_play':
                    pe.play()
                    self.assertTrue(pe.is_playing)
                    pe.pause()

                self.assertIsNone(pe.stop_target_toa_s)
                self.assertEqual(reached, [])
                self.assertEqual(len(cancelled), 1)
                pe.pause()

    def test_play_to_clamps_to_max_toa(self):
        pe = PlaybackEngine(min_toa_s=100.0, max_toa_s=100.2, fps=30.0)
        reached: list[float] = []
        pe.target_reached.connect(reached.append)

        target = pe.play_to(150.0, speed=4.0)
        self.assertAlmostEqual(target, 100.2, places=6)
        self._pump_until(lambda: not pe.is_playing, timeout_ms=2000)

        self.assertFalse(pe.is_playing)
        self.assertAlmostEqual(pe.current_toa_s, 100.2, places=6)
        self.assertEqual(len(reached), 1)


if __name__ == '__main__':
    unittest.main()
