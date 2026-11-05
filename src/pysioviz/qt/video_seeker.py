"""
On-Demand Video Frame Seeker using Subprocess FFmpeg and Shared Memory.
Interfaces on-disk video files through VideoDecoderSubprocessManager and
SharedVideoCircularBuffer, eliminating GUI blocking and GIL contention.
"""

import os
from typing import Optional, Tuple
import threading
import numpy as np
import ffmpeg

from PyQt6 import QtCore, QtGui

from pysioviz.utils.cache import VideoDecoderSubprocessManager
from pysioviz.utils.types import HwAccelEnum


def resolve_hwaccel() -> Optional[str]:
    """FFmpeg hardware decoder from the PYSIOVIZ_HWACCEL env var (default d3d12va).
    'none' or an empty value selects software decoding."""
    value = os.environ.get('PYSIOVIZ_HWACCEL', HwAccelEnum.D3D12VA.value).strip().lower()
    return None if value in ('', 'none', 'software', 'cpu') else value


DEFAULT_VIDEO_HEIGHT = 480
DEFAULT_VIDEO_BUFFER_MB = 256.0
DEFAULT_FOCUS_VIDEO_HEIGHT = 1080
_NATIVE_HEIGHT_VALUES = ('native', 'full', 'original', 'source', '0')


def resolve_video_height() -> Optional[int]:
    """Decoded video height in pixels from the PYSIOVIZ_VIDEO_HEIGHT env var (default 480).
    'native' (or 0) decodes at the recording's own resolution. Never upscales."""
    value = os.environ.get('PYSIOVIZ_VIDEO_HEIGHT', str(DEFAULT_VIDEO_HEIGHT)).strip().lower()
    if value in _NATIVE_HEIGHT_VALUES:
        return None
    try:
        return max(2, int(value))
    except ValueError:
        print(f'Invalid PYSIOVIZ_VIDEO_HEIGHT={value!r}, using {DEFAULT_VIDEO_HEIGHT}', flush=True)
        return DEFAULT_VIDEO_HEIGHT


def resolve_video_buffer_mb() -> float:
    """Frame cache budget per video stream in MB from PYSIOVIZ_VIDEO_BUFFER_MB (default 256)."""
    try:
        return max(16.0, float(os.environ.get('PYSIOVIZ_VIDEO_BUFFER_MB', DEFAULT_VIDEO_BUFFER_MB)))
    except ValueError:
        return DEFAULT_VIDEO_BUFFER_MB


def resolve_focus_video_height() -> Optional[int]:
    """Decoded height for an enlarged camera from PYSIOVIZ_FOCUS_VIDEO_HEIGHT (default 1080).
    'native' (or 0) decodes at the recording's own resolution. Never upscales."""
    value = os.environ.get('PYSIOVIZ_FOCUS_VIDEO_HEIGHT', str(DEFAULT_FOCUS_VIDEO_HEIGHT)).strip().lower()
    if value in _NATIVE_HEIGHT_VALUES:
        return None
    try:
        return max(2, int(value))
    except ValueError:
        print(f'Invalid PYSIOVIZ_FOCUS_VIDEO_HEIGHT={value!r}, using {DEFAULT_FOCUS_VIDEO_HEIGHT}', flush=True)
        return DEFAULT_FOCUS_VIDEO_HEIGHT


def height_is_higher(a: Optional[int], b: Optional[int]) -> bool:
    """True if decode height `a` is higher than `b`; None means native (highest)."""
    if a is None:
        return b is not None
    return b is not None and a > b


_FROM_ENV = object()  # sentinel: take the decoded height from PYSIOVIZ_VIDEO_HEIGHT


class VideoSeekerWorker(QtCore.QThread):
    """Background worker fetching on-demand frames via subprocess and shared memory."""

    frame_ready = QtCore.pyqtSignal(str, int, float, QtGui.QImage)

    def __init__(
        self,
        unique_id: str,
        video_path: str,
        toas: np.ndarray,
        fps: float = 30.0,
        hwaccel: Optional[str] = None,
        prefetch_window_s: float = 2.0,
        lookbehind_window_s: float = 1.0,
        target_height=_FROM_ENV,
        target_width: Optional[int] = None,
        parent: Optional[QtCore.QObject] = None,
    ):
        super().__init__(parent)
        self.unique_id = unique_id
        self.video_path = video_path
        self.toas = np.asarray(toas).squeeze()
        self.hwaccel = hwaccel if hwaccel is not None else resolve_hwaccel()
        if target_height is _FROM_ENV:
            target_height = resolve_video_height()

        # Get video properties via ffprobe
        self._orig_width, self._orig_height, self._fps, self._total_frames = self._get_video_properties(fallback_fps=fps)
        if len(self.toas) > 0:
            self._total_frames = max(self._total_frames, len(self.toas))

        self._prefetch_window_s = prefetch_window_s
        self._lookbehind_window_s = lookbehind_window_s
        self._target_width = target_width
        self._decode_height: Optional[int] = target_height
        self._last_request_fid: Optional[int] = None

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending_request: Optional[Tuple[int, float]] = None
        # New decode height requested via set_decode_height (applied by the worker thread)
        self._pending_resize: Optional[Tuple[Optional[int]]] = None
        self._running = True
        # Guards self._decoder_mgr against being swapped while the GUI thread reads from it
        self._mgr_lock = threading.Lock()

        self._decoder_mgr = self._create_decoder(target_height)

    def _create_decoder(self, target_height: Optional[int]) -> VideoDecoderSubprocessManager:
        """Start a decoder subprocess with a ring buffer sized for `target_height`."""
        # The ring buffer keeps `prefetch_window_s` of frames ahead of the requested frame and
        # `lookbehind_window_s` behind it, so stepping backward frame by frame stays cached
        ahead = max(30, round(self._fps * self._prefetch_window_s))
        behind = max(0, round(self._fps * self._lookbehind_window_s))
        # Higher decode resolutions shrink both windows so the ring stays within the memory budget
        scaled_w, scaled_h = VideoDecoderSubprocessManager._compute_scaled_dimensions(
            self._orig_width, self._orig_height, target_width=self._target_width, target_height=target_height
        )
        frame_mb = scaled_w * scaled_h * 3 / (1024 * 1024)
        budget_frames = int(resolve_video_buffer_mb() / max(frame_mb, 1e-6))
        if budget_frames < ahead + behind:
            scale = budget_frames / (ahead + behind)
            ahead = max(15, round(ahead * scale))
            behind = max(0, round(behind * scale))

        # When Windows cannot commit that much shared memory, retry with a smaller ring
        while True:
            try:
                mgr = VideoDecoderSubprocessManager(
                    unique_id=self.unique_id,
                    video_path=self.video_path,
                    toas=self.toas,
                    fps=self._fps,
                    width=self._orig_width,
                    height=self._orig_height,
                    buf_len=ahead + behind,
                    ahead_len=ahead,
                    hwaccel=self.hwaccel,
                    target_height=target_height,
                    target_width=self._target_width,
                )
                break
            except OSError as e:
                if ahead <= 8:
                    raise
                ahead = max(8, ahead // 2)
                behind //= 2
                print(
                    f'[{self.unique_id}] Not enough memory for the frame cache ({e}); '
                    f'retrying with {ahead + behind} frames',
                    flush=True,
                )

        self._ahead_len = ahead
        self._behind_len = behind
        self._buf_len = ahead + behind
        # A miss this many frames ahead of the running decoder waits instead of reseeking
        self._wait_ahead_len = min(max(1, round(self._fps * 0.5)), ahead)
        self._width = mgr.width
        self._height = mgr.height
        return mgr

    @property
    def decode_height(self) -> Optional[int]:
        """Height frames are decoded at (None = native resolution)."""
        return self._decode_height

    def set_decode_height(self, height: Optional[int]):
        """Switch the decode resolution (None = native). The decoder restarts in the worker
        thread and the current frame is shown again at the new resolution."""
        with self._lock:
            pending = self._pending_resize[0] if self._pending_resize is not None else self._decode_height
            if height == pending:
                return
            self._pending_resize = (height,)
            self._cond.notify()

    def _apply_resize(self, height: Optional[int]):
        """Worker thread: replace the decoder with one decoding at `height`."""
        if height == self._decode_height:
            return
        try:
            new_mgr = self._create_decoder(height)
        except Exception as e:
            print(f'[{self.unique_id}] Could not switch decode height to {height}: {e}', flush=True)
            return
        with self._mgr_lock:
            old_mgr, self._decoder_mgr = self._decoder_mgr, new_mgr
            self._decode_height = height
        old_mgr.stop()
        # Show the current frame again at the new resolution
        with self._lock:
            if self._pending_request is None and self._last_request_fid is not None:
                self._pending_request = (self._last_request_fid, 0.0)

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

    def request_frame(self, frame_id: int, toa_s: float):
        """Request frame retrieval. Fast O(1) cache hit path returns instantly;

        cache misses are queued to the worker thread without blocking caller.
        """
        # Fast path: check if frame is already present in shared memory circular buffer
        image = None
        with self._mgr_lock:
            cached = self._decoder_mgr.get_frame(frame_id)
            if cached is not None:
                frame_arr, actual_toa = cached
                h, w = frame_arr.shape[:2]
                image = QtGui.QImage(
                    frame_arr.data,
                    w,
                    h,
                    w * 3,
                    QtGui.QImage.Format.Format_RGB888,
                ).copy()
        if image is not None:
            self.frame_ready.emit(self.unique_id, frame_id, actual_toa, image)
            self._last_request_fid = frame_id
            return

        # Slow path: queue seek request to worker thread
        with self._lock:
            self._pending_request = (frame_id, toa_s)
            self._cond.notify()

    def run(self):
        """Worker thread processing cache-miss seek requests."""
        while self._running:
            with self._cond:
                while self._running and self._pending_request is None and self._pending_resize is None:
                    self._cond.wait(timeout=0.05)

                if not self._running:
                    break

                resize = self._pending_resize
                self._pending_resize = None

            if resize is not None:
                self._apply_resize(resize[0])

            with self._lock:
                if self._pending_request is None:
                    continue
                target_frame_id, target_toa_s = self._pending_request
                self._pending_request = None

            prev_fid = self._last_request_fid
            self._last_request_fid = target_frame_id
            if self._decoder_mgr.is_decoding_toward(target_frame_id, self._wait_ahead_len):
                # The running decoder reaches this frame shortly; respawning FFmpeg would be slower
                self._decoder_mgr.get_frame(target_frame_id)  # moves the read head, releasing backpressure
            elif prev_fid is not None and target_frame_id < prev_fid:
                # Moving backward: decode from one look-behind window earlier, so the following
                # backward steps are served from the ring instead of a new seek each frame
                self._decoder_mgr.request_seek(target_frame_id, target_frame_id - self._behind_len)
            else:
                self._decoder_mgr.request_seek(target_frame_id)
            res = self._decoder_mgr.wait_for_frame(target_frame_id, timeout_s=2.5)
            if res is not None:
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

    def stop(self):
        """Signal thread to terminate and stop decoder subprocess."""
        with self._lock:
            self._running = False
            self._cond.notify_all()
        self.wait(500)
        self._decoder_mgr.stop()
