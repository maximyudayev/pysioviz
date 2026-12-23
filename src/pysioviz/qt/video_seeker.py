"""
On-Demand Video Frame Seeker using Subprocess FFmpeg and Shared Memory.
Interfaces on-disk video files through VideoDecoderSubprocessManager and
SharedVideoCircularBuffer, eliminating GUI blocking and GIL contention.
"""

from typing import Optional, Tuple, Union
import threading
import numpy as np
import ffmpeg

from PyQt6 import QtCore, QtGui

from pysioviz.utils.cache import VideoDecoderSubprocessManager
from pysioviz.utils.types import HwAccelEnum


class VideoSeekerWorker(QtCore.QThread):
    """Background worker fetching on-demand frames via subprocess and shared memory."""

    frame_ready = QtCore.pyqtSignal(str, int, float, QtGui.QImage)
    decoding_state_changed = QtCore.pyqtSignal(str, bool)

    def __init__(
        self,
        unique_id: str,
        video_path: str,
        toas: np.ndarray,
        fps: float = 30.0,
        hwaccel: Optional[Union[str, HwAccelEnum]] = None,
        prefetch_window_s: float = 2.0,
        history_window_s: float = 1.0,
        target_height: Optional[int] = 720,
        target_width: Optional[int] = None,
        parent: Optional[QtCore.QObject] = None,
    ):
        super().__init__(parent)
        self.unique_id = unique_id
        self.video_path = video_path
        self.toas = np.asarray(toas).squeeze()
        self.hwaccel = hwaccel

        # Get video properties via ffprobe
        self._orig_width, self._orig_height, self._fps, self._total_frames = self._get_video_properties(
            fallback_fps=fps
        )
        if len(self.toas) > 0:
            self._total_frames = max(self._total_frames, len(self.toas))

        self._prefetch_window_s = max(0.0, float(prefetch_window_s))
        self._history_window_s = max(0.0, float(history_window_s))
        self._prefetch_len = max(30, round(self._fps * self._prefetch_window_s))
        self._history_len = max(0, round(self._fps * self._history_window_s))
        self._buf_len = self._history_len + self._prefetch_len
        self._back_seek_preroll = min(self._history_len, round(self._fps * 1.0))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending_request: Optional[Tuple[int, float, int]] = None
        self._request_seq: int = 0
        self._is_decoding: bool = False
        self._running = True

        # Initialize background subprocess decoder with shared memory ring buffer
        self._decoder_mgr = VideoDecoderSubprocessManager(
            unique_id=self.unique_id,
            video_path=self.video_path,
            toas=self.toas,
            fps=self._fps,
            width=self._orig_width,
            height=self._orig_height,
            buf_len=self._buf_len,
            hwaccel=self.hwaccel,
            target_height=target_height,
            target_width=target_width,
            history_len=self._history_len,
        )
        self._width = self._decoder_mgr.width
        self._height = self._decoder_mgr.height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def aspect_ratio(self) -> float:
        if self._orig_height > 0:
            return self._orig_width / self._orig_height
        if self._height > 0:
            return self._width / self._height
        return 16.0 / 9.0

    def _get_video_properties(self, fallback_fps: float = 30.0) -> Tuple[int, int, float, int]:
        """Get video width, height, fps, and total frames using ffprobe."""
        try:
            probe = ffmpeg.probe(self.video_path)
            video_stream = next(stream for stream in probe['streams'] if stream['codec_type'] == 'video')
            width = int(video_stream['width'])
            height = int(video_stream['height'])
            fps_num, fps_denum = map(float, video_stream['r_frame_rate'].split('/'))
            fps = fps_num / fps_denum if fps_denum != 0 else fallback_fps
            duration = float(probe['format'].get('duration', len(self.toas) / fps))
            num_frames = round(duration * fps)
            return width, height, fps, num_frames
        except Exception as e:
            print(f'[{self.unique_id}] ffprobe error: {e}, using fallbacks', flush=True)
            return 1280, 720, fallback_fps, max(1, len(self.toas))

    def get_frame_for_toa(self, toa_s: float) -> int:
        """Find the closest frame index for a given `toa_s` timestamp."""
        if len(self.toas) == 0:
            return 0
        idx = int(np.searchsorted(self.toas, toa_s))
        if idx >= len(self.toas):
            return len(self.toas) - 1
        if idx > 0 and abs(self.toas[idx - 1] - toa_s) < abs(self.toas[idx] - toa_s):
            return idx - 1
        return idx

    @property
    def is_decoding(self) -> bool:
        """Return True while the latest frame request is still awaiting background decoding."""
        with self._lock:
            return self._is_decoding

    def _set_decoding(self, decoding: bool, req_seq: Optional[int] = None) -> bool:
        """Update decoding flag (optionally only if `req_seq` is still current) and emit on change."""
        emit_state: Optional[bool] = None
        with self._lock:
            if req_seq is not None and self._request_seq != req_seq:
                return False
            state = bool(decoding)
            if state != self._is_decoding:
                self._is_decoding = state
                emit_state = state
        if emit_state is not None:
            self.decoding_state_changed.emit(self.unique_id, emit_state)
        return True

    def _is_request_stale(self, req_seq: int) -> bool:
        with self._lock:
            return (not self._running) or (self._request_seq != req_seq)

    def _compute_seek_start(self, target_frame_id: int) -> Tuple[int, Optional[int]]:
        """Compute `(seek_start, read_head_target)` with smart backward pre-roll.

        When a cache miss is a small backward move near the retained history window,
        starts FFmpeg earlier so repeated backward steps remain cached without
        relaunching FFmpeg per frame. Far jumps seek directly to `target_frame_id`.
        """
        target = max(0, int(target_frame_id))
        if self._history_len <= 0 or self._back_seek_preroll <= 0 or target == 0:
            return target, None

        current_rh = self._decoder_mgr.get_read_head()
        back_dist = current_rh - target
        max_preroll_dist = self._history_len + self._back_seek_preroll
        if 0 < back_dist <= max_preroll_dist:
            seek_start = max(0, target - self._back_seek_preroll)
            return seek_start, target
        return target, None

    def request_frame(self, frame_id: int, toa_s: float):
        """Request frame retrieval. Fast O(1) cache hit path returns instantly;

        cache misses are queued to the worker thread without blocking caller.
        """
        with self._lock:
            self._request_seq += 1
            req_seq = self._request_seq

        # Fast path: check if frame is already present in shared memory circular buffer
        cached = self._decoder_mgr.get_frame(frame_id)
        if cached is not None:
            self._set_decoding(False, req_seq=req_seq)
            frame_arr, actual_toa = cached
            h, w = frame_arr.shape[:2]
            image = QtGui.QImage(
                frame_arr.data,
                w,
                h,
                w * 3,
                QtGui.QImage.Format.Format_RGB888,
            ).copy()
            self.frame_ready.emit(self.unique_id, frame_id, actual_toa, image)
            return

        # Slow path: queue seek request to worker thread
        queued = False
        with self._lock:
            if self._request_seq == req_seq:
                self._pending_request = (frame_id, toa_s, req_seq)
                self._cond.notify()
                queued = True
        if queued:
            self._set_decoding(True, req_seq=req_seq)

    def run(self):
        """Worker thread processing cache-miss seek requests."""
        while self._running:
            with self._cond:
                while self._running and self._pending_request is None:
                    self._cond.wait(timeout=0.05)

                if not self._running:
                    break

                target_frame_id, _target_toa_s, req_seq = self._pending_request
                self._pending_request = None

            if self._is_request_stale(req_seq):
                continue

            # Re-check cache in case the decoder subprocess produced this frame
            # between request_frame() and the worker waking up.
            res = self._decoder_mgr.get_frame(target_frame_id)
            if res is None:
                seek_start, rh_target = self._compute_seek_start(target_frame_id)
                self._decoder_mgr.request_seek(seek_start, read_head_target=rh_target)
                res = self._decoder_mgr.wait_for_frame(
                    target_frame_id,
                    timeout_s=2.5,
                    should_abort=lambda seq=req_seq: self._is_request_stale(seq),
                )

            if res is not None and not self._is_request_stale(req_seq):
                self._set_decoding(False, req_seq=req_seq)
                frame_arr, actual_toa = res
                h, w = frame_arr.shape[:2]
                image = QtGui.QImage(
                    frame_arr.data,
                    w,
                    h,
                    w * 3,
                    QtGui.QImage.Format.Format_RGB888,
                ).copy()
                self.frame_ready.emit(self.unique_id, target_frame_id, actual_toa, image)
            elif not self._is_request_stale(req_seq):
                # Clear overlay on timeout so the indicator never sticks indefinitely
                self._set_decoding(False, req_seq=req_seq)

    def stop(self):
        """Signal thread to terminate and stop decoder subprocess."""
        with self._lock:
            self._running = False
            self._cond.notify_all()
        self.wait(500)
        self._decoder_mgr.stop()
