"""Unit tests for shared-memory backward frame history buffer, backpressure, and smart pre-roll."""

from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock
import numpy as np

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtCore, QtWidgets

from pysioviz.qt.video_seeker import VideoSeekerWorker
from pysioviz.utils.cache import (
    SharedVideoCircularBuffer,
    VideoDecoderSubprocessManager,
    _video_decoder_worker_entry,
)


def _make_fake_mgr(buf_len: int = 90, history_len: int = 30, read_head: int = 0) -> mock.MagicMock:
    mgr = mock.MagicMock()
    mgr.width = 160
    mgr.height = 120
    mgr.buf_len = buf_len
    mgr.history_len = history_len
    mgr.prefetch_len = buf_len - history_len
    mgr.get_read_head.return_value = read_head
    return mgr


class TestSharedVideoCircularBuffer(unittest.TestCase):
    def test_get_frame_copy_returns_independent_array_and_respects_valid(self):
        name = f'psio_test_shm_{os.getpid()}_{int(time.time() * 1000) % 1000000}'
        buf = SharedVideoCircularBuffer(name=name, buf_len=4, width=8, height=6, channels=3, create=True)
        try:
            slot_fids = [-1] * 4
            slot_toas = [0.0] * 4
            slot_valid = [0] * 4
            lock = threading.Lock()

            buf.frames[2][:] = 42
            slot_fids[2] = 6  # 6 % 4 == 2
            slot_toas[2] = 1.25
            slot_valid[2] = 1

            hit = buf.get_frame(6, slot_fids, slot_toas, slot_valid, lock, copy=True)
            self.assertIsNotNone(hit)
            arr, toa = hit
            self.assertAlmostEqual(toa, 1.25)
            self.assertTrue(np.all(arr == 42))

            # Mutating the returned copy must not mutate shared memory
            arr[:] = 99
            self.assertTrue(np.all(buf.frames[2] == 42))

            # Invalidated slot must miss
            slot_valid[2] = 0
            self.assertIsNone(buf.get_frame(6, slot_fids, slot_toas, slot_valid, lock, copy=True))
        finally:
            buf.close()


class TestVideoDecoderHistoryBackpressure(unittest.TestCase):
    def _create_shared_state(self, buf_len: int, width: int, height: int):
        name = f'psio_test_dec_{os.getpid()}_{time.monotonic_ns() % 100000000}'
        buf = SharedVideoCircularBuffer(name=name, buf_len=buf_len, width=width, height=height, channels=3, create=True)
        cmd_queue: mp.Queue = mp.Queue()
        slot_fids = mp.Array('q', [-1] * buf_len)
        slot_toas = mp.Array('d', [0.0] * buf_len)
        slot_valid = mp.Array('b', [0] * buf_len)
        write_head = mp.Value('i', 0)
        read_head = mp.Value('q', 0)
        new_frame_event = mp.Event()
        metadata_lock = mp.Lock()
        return buf, cmd_queue, slot_fids, slot_toas, slot_valid, write_head, read_head, new_frame_event, metadata_lock

    def test_backpressure_retains_history_without_respawning_ffmpeg(self):
        """With buf_len=20, history_len=10 (prefetch_len=10), verify:
        - Writer stops at cur_fid = rh + 10.
        - Advancing rh to 15 retains [5, 14] in history and decodes [15, 24].
        - Stepping backward 15 -> 5 hits cache without relaunching FFmpeg.
        - Resuming forward 5 -> 28 decodes seamlessly without relaunching FFmpeg.
        """
        width, height = 4, 4
        frame_bytes = width * height * 3
        buf_len, history_len = 20, 10

        class _FakeStdout:
            def __init__(self, total_frames: int = 80, start_fid: int = 0):
                self._fid = start_fid
                self._end = total_frames

            def readinto(self, view) -> int:
                if self._fid >= self._end:
                    return 0
                payload = bytes([self._fid % 256]) * frame_bytes
                flat = view.cast('B')
                flat[:frame_bytes] = payload
                self._fid += 1
                return frame_bytes

        spawn_count = 0

        class _FakeProc:
            def __init__(self, cmd, **_kwargs):
                nonlocal spawn_count
                spawn_count += 1
                self.returncode = 0
                ss_idx = cmd.index('-ss')
                start_s = float(cmd[ss_idx + 1])
                start_fid = round(start_s * 30.0)
                self.stdout = _FakeStdout(total_frames=80, start_fid=start_fid)

            def kill(self):
                pass

            def wait(self):
                return 0

        (
            buf,
            cmd_queue,
            slot_fids,
            slot_toas,
            slot_valid,
            write_head,
            read_head,
            new_frame_event,
            metadata_lock,
        ) = self._create_shared_state(buf_len, width, height)

        worker_thread = threading.Thread(
            target=_video_decoder_worker_entry,
            args=(
                'fake.mkv',
                None,
                30.0,
                buf.name,
                width,
                height,
                buf_len,
                cmd_queue,
                slot_fids,
                slot_toas,
                slot_valid,
                write_head,
                read_head,
                new_frame_event,
                metadata_lock,
                None,
                history_len,
            ),
            daemon=True,
        )

        def _wait_until(pred, timeout_s: float = 2.0):
            deadline = time.perf_counter() + timeout_s
            while time.perf_counter() < deadline:
                if pred():
                    return True
                time.sleep(0.005)
            return pred()

        with mock.patch('pysioviz.utils.cache.subprocess.Popen', side_effect=_FakeProc):
            worker_thread.start()
            try:
                cmd_queue.put(('seek', (0, 0)))
                self.assertTrue(_wait_until(lambda: slot_valid[9] == 1 and slot_fids[9] == 9))
                time.sleep(0.05)
                # Writer must pause at cur_fid = 10 (prefetch_len=10 ahead of rh=0)
                self.assertEqual(slot_valid[10], 0)
                self.assertEqual(spawn_count, 1)

                # Advance read_head to 15; writer should decode through 24 and pause before 25
                with metadata_lock:
                    read_head.value = 15
                self.assertTrue(_wait_until(lambda: slot_fids[24 % buf_len] == 24 and slot_valid[24 % buf_len] == 1))
                time.sleep(0.05)

                # Verify all 10 history frames [5, 14], current 15, and forward [16, 24] are valid with exact content
                for fid in range(5, 25):
                    hit = buf.get_frame(fid, slot_fids, slot_toas, slot_valid, metadata_lock, copy=True)
                    self.assertIsNotNone(hit, f'Expected frame {fid} to remain cached at rh=15')
                    self.assertEqual(int(hit[0][0, 0, 0]), fid)

                # Backward navigation within history: move rh back to 5; writer stays paused
                with metadata_lock:
                    read_head.value = 5
                time.sleep(0.05)
                self.assertEqual(spawn_count, 1)
                for fid in (14, 10, 6, 5):
                    hit = buf.get_frame(fid, slot_fids, slot_toas, slot_valid, metadata_lock, copy=True)
                    self.assertIsNotNone(hit, f'Expected history frame {fid} to stay valid after rewind')
                    self.assertEqual(int(hit[0][0, 0, 0]), fid)

                # Resume forward past 15 to 20; writer should resume seamlessly past 25 with no restart
                with metadata_lock:
                    read_head.value = 20
                self.assertTrue(_wait_until(lambda: slot_fids[29 % buf_len] == 29 and slot_valid[29 % buf_len] == 1))
                self.assertEqual(spawn_count, 1)
                for fid in range(10, 30):
                    hit = buf.get_frame(fid, slot_fids, slot_toas, slot_valid, metadata_lock, copy=True)
                    self.assertIsNotNone(hit)
                    self.assertEqual(int(hit[0][0, 0, 0]), fid)

                # Pre-roll seek: start decoding at 40 with read_head anchored at 50
                cmd_queue.put(('seek', (40, 50)))
                self.assertTrue(_wait_until(lambda: slot_fids[59 % buf_len] == 59 and slot_valid[59 % buf_len] == 1))
                self.assertEqual(spawn_count, 2)
                with metadata_lock:
                    self.assertEqual(read_head.value, 50)
                for fid in range(40, 60):
                    hit = buf.get_frame(fid, slot_fids, slot_toas, slot_valid, metadata_lock, copy=True)
                    self.assertIsNotNone(hit, f'Expected pre-rolled frame {fid} to be cached')
                    self.assertEqual(int(hit[0][0, 0, 0]), fid)
            finally:
                cmd_queue.put(('stop', None))
                worker_thread.join(timeout=2.0)
                buf.close()

    def test_get_frame_miss_does_not_overwrite_read_head_and_hit_updates_it(self):
        # Construct manager without spawning real process
        with mock.patch('pysioviz.utils.cache.mp.Process') as mock_proc:
            mock_proc.return_value.is_alive.return_value = False
            mgr = VideoDecoderSubprocessManager(
                unique_id='test_rh',
                video_path='dummy.mkv',
                toas=np.arange(100, dtype=np.float64) / 30.0,
                fps=30.0,
                width=16,
                height=16,
                buf_len=20,
                history_len=8,
                target_height=None,
            )
            try:
                self.assertEqual(mgr.buf_len, 20)
                self.assertEqual(mgr.history_len, 8)
                self.assertEqual(mgr.prefetch_len, 12)

                with mgr.metadata_lock:
                    mgr.read_head.value = 10
                    mgr.buffer.frames[10 % 20][:] = 7
                    mgr.slot_fids[10 % 20] = 10
                    mgr.slot_toas[10 % 20] = 10 / 30.0
                    mgr.slot_valid[10 % 20] = 1

                # Miss far ahead must NOT advance read_head
                self.assertIsNone(mgr.get_frame(500))
                self.assertEqual(mgr.get_read_head(), 10)

                # Hit at an earlier frame MUST update read_head and return an independent copy
                res = mgr.get_frame(10)
                self.assertIsNotNone(res)
                self.assertEqual(mgr.get_read_head(), 10)
                arr, _ = res
                arr[:] = 123
                self.assertTrue(np.all(mgr.buffer.frames[10 % 20] == 7))

                # request_seek with read_head_target updates read_head to target
                mgr.request_seek(35, read_head_target=45)
                self.assertEqual(mgr.get_read_head(), 45)
            finally:
                mgr.stop()

    @unittest.skipIf(shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None, 'ffmpeg/ffprobe not installed')
    def test_end_to_end_real_ffmpeg_backward_cache_hits(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, 'test.mp4')
            subprocess.run(
                [
                    'ffmpeg',
                    '-y',
                    '-f',
                    'lavfi',
                    '-i',
                    'testsrc=duration=3:size=160x120:rate=30',
                    '-c:v',
                    'libx264',
                    '-g',
                    '15',
                    '-pix_fmt',
                    'yuv420p',
                    video_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            toas = np.arange(90, dtype=np.float64) / 30.0
            mgr = VideoDecoderSubprocessManager(
                unique_id='e2e_test',
                video_path=video_path,
                toas=toas,
                fps=30.0,
                width=160,
                height=120,
                buf_len=30,
                history_len=15,
                target_height=None,
            )
            try:
                # Advance sequentially through frame 20
                for fid in range(21):
                    res = mgr.wait_for_frame(fid, timeout_s=3.0)
                    self.assertIsNotNone(res, f'Failed to decode frame {fid}')

                # Stepping backward 20 -> 10 must all be immediate cache hits (no wait/seek)
                for fid in range(20, 9, -1):
                    t0 = time.perf_counter()
                    res = mgr.get_frame(fid)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self.assertIsNotNone(res, f'Expected history frame {fid} to be cached')
                    self.assertLess(elapsed_ms, 50.0)
            finally:
                mgr.stop()


class TestVideoSeekerWorkerHistoryAndPreroll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def _create_worker(self, fake_mgr, **kwargs):
        toas = np.arange(300, dtype=np.float64) / 30.0
        with mock.patch.object(
            VideoSeekerWorker, '_get_video_properties', return_value=(1280, 720, 30.0, 300)
        ), mock.patch(
            'pysioviz.qt.video_seeker.VideoDecoderSubprocessManager', return_value=fake_mgr
        ) as mock_cls:
            worker = VideoSeekerWorker(unique_id='cam0', video_path='cam0.mkv', toas=toas, fps=30.0, **kwargs)
        return worker, mock_cls

    def test_default_buffer_sizes(self):
        fake_mgr = _make_fake_mgr()
        worker, mock_cls = self._create_worker(fake_mgr)
        self.assertEqual(worker._prefetch_window_s, 2.0)
        self.assertEqual(worker._history_window_s, 1.0)
        self.assertEqual(worker._prefetch_len, 60)
        self.assertEqual(worker._history_len, 30)
        self.assertEqual(worker._buf_len, 90)
        self.assertEqual(worker._back_seek_preroll, 30)
        call_kwargs = mock_cls.call_args.kwargs
        self.assertEqual(call_kwargs['buf_len'], 90)
        self.assertEqual(call_kwargs['history_len'], 30)

    def test_compute_seek_start_preroll_behavior(self):
        fake_mgr = _make_fake_mgr(buf_len=90, history_len=30, read_head=100)
        worker, _ = self._create_worker(fake_mgr)

        # Stepping 1 frame behind oldest retained frame (rh=70 -> target=69)
        fake_mgr.get_read_head.return_value = 70
        self.assertEqual(worker._compute_seek_start(69), (39, 69))

        # Dragging just behind retained window (rh=100, history=30, target=69 -> dist=31 <= 60)
        fake_mgr.get_read_head.return_value = 100
        self.assertEqual(worker._compute_seek_start(69), (39, 69))

        # Near start of video clamps seek_start to 0
        fake_mgr.get_read_head.return_value = 25
        self.assertEqual(worker._compute_seek_start(15), (0, 15))

        # Far backward jump does NOT pre-roll
        fake_mgr.get_read_head.return_value = 500
        self.assertEqual(worker._compute_seek_start(100), (100, None))

        # Forward jump does NOT pre-roll
        fake_mgr.get_read_head.return_value = 100
        self.assertEqual(worker._compute_seek_start(180), (180, None))

        # history_window_s=0 disables pre-roll
        worker_no_hist, _ = self._create_worker(fake_mgr, history_window_s=0.0)
        fake_mgr.get_read_head.return_value = 70
        self.assertEqual(worker_no_hist._compute_seek_start(69), (69, None))

    def test_worker_rechecks_cache_before_seeking_and_drops_stale_emissions(self):
        frame_a = np.full((6, 8, 3), 10, dtype=np.uint8)
        frame_b = np.full((6, 8, 3), 200, dtype=np.uint8)
        fake_mgr = _make_fake_mgr(read_head=50)

        # First call (request_frame fast path) misses; second call (run re-check) hits!
        fake_mgr.get_frame.side_effect = [None, (frame_a, 1.5)]
        worker, _ = self._create_worker(fake_mgr)
        emitted: list[tuple[int, float]] = []
        worker.frame_ready.connect(lambda _uid, fid, toa, _img: emitted.append((fid, toa)))

        worker.start()
        try:
            worker.request_frame(45, 1.5)
            elapsed = QtCore.QElapsedTimer()
            elapsed.start()
            while not emitted and elapsed.elapsed() < 1000:
                self.app.processEvents()
                QtCore.QThread.msleep(5)
            self.assertEqual(emitted, [(45, 1.5)])
            fake_mgr.request_seek.assert_not_called()

            # Now test stale miss suppression when a cache hit arrives mid-wait
            emitted.clear()
            entered_wait = threading.Event()

            def _slow_wait(_fid, timeout_s=2.5, should_abort=None):
                entered_wait.set()
                time.sleep(0.08)
                if should_abort is not None and should_abort():
                    return None
                return (frame_a, 2.0)

            fake_mgr.get_frame.side_effect = [None, None, (frame_b, 1.0)]
            fake_mgr.wait_for_frame.side_effect = _slow_wait

            worker.request_frame(60, 2.0)
            self.assertTrue(entered_wait.wait(timeout=1.0))
            # Cache hit arrives while frame 60 is waiting
            worker.request_frame(30, 1.0)
            time.sleep(0.12)
            self.app.processEvents()
            self.assertEqual(emitted, [(30, 1.0)])
        finally:
            worker.stop()


if __name__ == '__main__':
    unittest.main()
