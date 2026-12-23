"""Shared memory circular buffer and subprocess-based video decoder.

Provides zero-copy frame sharing between a background FFmpeg decoder subprocess
and the Qt UI process, preventing UI blocking and ensuring smooth 1x playback.
"""

from collections import defaultdict
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from queue import Empty, Queue
import subprocess
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union
import numpy as np

from pysioviz.utils.types import DataRequest, HwAccelEnum


class SharedVideoCircularBuffer:
    """Zero-copy circular frame buffer allocated in shared memory.

    Structured similarly to SharedTensorCircularBuffer in HERMES aidwear:
    holds raw RGB frame slots, timestamps, and sequence IDs with
    multiprocessing synchronization for non-blocking UI access.
    """

    def __init__(
        self,
        name: str,
        buf_len: int,
        width: int,
        height: int,
        channels: int = 3,
        create: bool = True,
    ):
        self.name = name
        self.buf_len = int(buf_len)
        self.width = int(width)
        self.height = int(height)
        self.channels = int(channels)
        self.frame_bytes = self.width * self.height * self.channels
        self.total_bytes = self.buf_len * self.frame_bytes
        self.is_owner = create

        if create:
            # Clean up potential leftover segment with the same name
            try:
                old_shm = shared_memory.SharedMemory(name=self.name)
                old_shm.close()
                old_shm.unlink()
            except FileNotFoundError:
                pass

            self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.total_bytes)
        else:
            self.shm = shared_memory.SharedMemory(name=self.name)

        self.frames = np.ndarray(
            (self.buf_len, self.height, self.width, self.channels),
            dtype=np.uint8,
            buffer=self.shm.buf,
        )

        self._closed = False

    def get_frame(
        self,
        frame_id: int,
        slot_fids: Any,
        slot_toas: Any,
        slot_valid: Any,
        lock: Any,
        copy: bool = False,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """O(1) lookup of a frame in the circular buffer.

        Returns (frame_arr, toa_s) if available and valid, else None.
        When `copy=True`, copies frame data while holding `lock` so the
        writer cannot overwrite the slot concurrently.
        """
        slot_idx = frame_id % self.buf_len
        with lock:
            if slot_fids[slot_idx] == frame_id and slot_valid[slot_idx] == 1:
                toa_s = float(slot_toas[slot_idx])
                arr = self.frames[slot_idx].copy() if copy else self.frames[slot_idx]
                return arr, toa_s
        return None

    def close(self):
        """Release buffer and close shared memory handle."""
        if not self._closed:
            self._closed = True
            try:
                # Release numpy buffer reference before closing mmap
                del self.frames
            except Exception:
                pass
            try:
                self.shm.close()
            except Exception:
                pass
            if self.is_owner:
                try:
                    self.shm.unlink()
                except Exception:
                    pass


def _video_decoder_worker_entry(
    video_path: str,
    toas_arr: Optional[np.ndarray],
    fps: float,
    shm_name: str,
    width: int,
    height: int,
    buf_len: int,
    cmd_queue: mp.Queue,
    slot_fids: Any,
    slot_toas: Any,
    slot_valid: Any,
    write_head: Any,
    read_head: Any,
    new_frame_event: Any,
    metadata_lock: Any,
    hwaccel: Optional[str] = None,
    history_len: int = 0,
):
    """Subprocess main loop: streams FFmpeg raw RGB frames into shared memory."""
    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        frame_bytes = width * height * 3
        frames = np.ndarray((buf_len, height, width, 3), dtype=np.uint8, buffer=shm.buf)
    except Exception as e:
        print(f'[VideoDecoderSubprocess] Init error: {e}', flush=True)
        return

    clamped_history_len = max(0, min(int(history_len), buf_len - 1))
    prefetch_len = max(1, buf_len - clamped_history_len)
    toas_len = len(toas_arr) if toas_arr is not None else 0
    ffmpeg_proc: Optional[subprocess.Popen] = None
    cur_fid = 0
    running = True

    try:
        while running:
            # 1. Check commands, collapsing rapid seek requests
            seek_request: Optional[Tuple[int, int]] = None
            while not cmd_queue.empty():
                try:
                    cmd, arg = cmd_queue.get_nowait()
                    if cmd == 'stop':
                        running = False
                        break
                    elif cmd == 'seek':
                        if isinstance(arg, tuple):
                            seek_start = max(0, int(arg[0]))
                            rh_target = max(seek_start, int(arg[1]))
                            seek_request = (seek_start, rh_target)
                        else:
                            seek_start = max(0, int(arg))
                            seek_request = (seek_start, seek_start)
                except Empty:
                    break
                except Exception:
                    break

            if not running:
                break

            # 2. Handle seek request
            if seek_request is not None:
                seek_start, rh_target = seek_request
                if ffmpeg_proc is not None:
                    try:
                        ffmpeg_proc.kill()
                        ffmpeg_proc.wait()
                    except Exception:
                        pass
                    ffmpeg_proc = None

                cur_fid = seek_start

                # Invalidate buffer slots and anchor read_head atomically
                with metadata_lock:
                    for i in range(buf_len):
                        slot_valid[i] = 0
                        slot_fids[i] = -1
                    read_head.value = rh_target

                # Calculate relative start timestamp in video file (0.0 at file start)
                start_s = max(0.0, cur_fid / fps)

                cmd = ['ffmpeg', '-y']
                if hwaccel:
                    cmd.extend(['-hwaccel', hwaccel])
                cmd.extend(
                    [
                        '-ss',
                        f'{start_s:.4f}',
                        '-i',
                        video_path,
                        '-vf',
                        f'scale={width}:{height}',
                        '-f',
                        'rawvideo',
                        '-pix_fmt',
                        'rgb24',
                        '-',
                    ]
                )
                try:
                    ffmpeg_proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=frame_bytes * 2,
                    )
                except Exception as e:
                    print(f'[VideoDecoderSubprocess] FFmpeg spawn error: {e}', flush=True)
                    ffmpeg_proc = None

            # 3. Stream frames if FFmpeg is active
            if ffmpeg_proc is not None:
                slot_idx = cur_fid % buf_len
                # Backpressure: reserve `clamped_history_len` slots behind read_head
                # and invalidate the target slot before writing so readers never tear.
                with metadata_lock:
                    rh = read_head.value
                    if (cur_fid - rh) >= prefetch_len:
                        can_write = False
                    else:
                        slot_valid[slot_idx] = 0
                        slot_fids[slot_idx] = -1
                        can_write = True
                if not can_write:
                    time.sleep(0.005)
                    continue

                view = memoryview(frames[slot_idx])
                try:
                    nread = ffmpeg_proc.stdout.readinto(view)
                except Exception:
                    nread = 0
                finally:
                    del view

                if nread < frame_bytes:
                    # Video stream ended or pipe broken
                    try:
                        ffmpeg_proc.kill()
                        ffmpeg_proc.wait()
                    except Exception:
                        pass
                    # If ffmpeg failed due to hwaccel error on startup, retry with software decoding
                    if hwaccel and ffmpeg_proc.returncode not in (0, None):
                        print(
                            f'[VideoDecoderSubprocess] FFmpeg exited with code {ffmpeg_proc.returncode} '
                            f'using hwaccel={hwaccel}, falling back to software decoding',
                            flush=True,
                        )
                        hwaccel = None
                        with metadata_lock:
                            rh_cur = read_head.value
                        cmd_queue.put(('seek', (cur_fid, max(cur_fid, rh_cur))))
                        ffmpeg_proc = None
                        continue
                    ffmpeg_proc = None
                else:
                    # Calculate timestamp for this frame
                    if toas_len > 0 and 0 <= cur_fid < toas_len:
                        cur_toa = float(toas_arr[cur_fid])
                    else:
                        cur_toa = cur_fid / fps

                    with metadata_lock:
                        slot_fids[slot_idx] = cur_fid
                        slot_toas[slot_idx] = cur_toa
                        slot_valid[slot_idx] = 1
                        write_head.value = slot_idx

                    new_frame_event.set()
                    cur_fid += 1
            else:
                time.sleep(0.005)

    finally:
        if ffmpeg_proc is not None:
            try:
                ffmpeg_proc.kill()
                ffmpeg_proc.wait()
            except Exception:
                pass
        try:
            del frames
            shm.close()
        except Exception:
            pass


class VideoDecoderSubprocessManager:
    """Manages the lifecycle of a dedicated FFmpeg video decoding subprocess

    and its shared memory circular buffer.
    """

    @staticmethod
    def _compute_scaled_dimensions(
        orig_width: int,
        orig_height: int,
        target_width: Optional[int] = None,
        target_height: Optional[int] = 480,
    ) -> Tuple[int, int]:
        """Calculates scaled width and height preserving aspect ratio, ensuring even dimensions."""
        if orig_width <= 0 or orig_height <= 0:
            fallback_w = (orig_width // 2) * 2 if orig_width > 0 else 568
            fallback_h = (orig_height // 2) * 2 if orig_height > 0 else 320
            return max(2, fallback_w), max(2, fallback_h)

        if target_width is None and target_height is None:
            return max(2, (orig_width // 2) * 2), max(2, (orig_height // 2) * 2)

        scale_w = target_width / orig_width if target_width is not None else 1.0
        scale_h = target_height / orig_height if target_height is not None else 1.0

        if target_width is not None and target_height is not None:
            scale = min(scale_w, scale_h)
        elif target_height is not None:
            scale = scale_h
        else:
            scale = scale_w

        # If already smaller or equal, do not upscale
        if scale >= 1.0:
            return max(2, (orig_width // 2) * 2), max(2, (orig_height // 2) * 2)

        scaled_w = int(round(orig_width * scale))
        scaled_h = int(round(orig_height * scale))

        # Ensure dimensions are positive and even (multiples of 2) for FFmpeg compatibility
        scaled_w = max(2, (scaled_w // 2) * 2)
        scaled_h = max(2, (scaled_h // 2) * 2)
        return scaled_w, scaled_h

    def __init__(
        self,
        unique_id: str,
        video_path: str,
        toas: np.ndarray,
        fps: float,
        width: int,
        height: int,
        buf_len: int = 60,
        hwaccel: Optional[Union[str, HwAccelEnum]] = None,
        target_height: Optional[int] = 480,
        target_width: Optional[int] = None,
        history_len: int = 0,
    ):
        self.unique_id = unique_id
        self.video_path = video_path
        self.toas = np.asarray(toas).squeeze()
        self.fps = float(fps)
        self.orig_width = int(width)
        self.orig_height = int(height)
        self.buf_len = max(1, int(buf_len))
        self.history_len = max(0, min(int(history_len), self.buf_len - 1))
        self.prefetch_len = self.buf_len - self.history_len
        if isinstance(hwaccel, HwAccelEnum):
            self.hwaccel: Optional[str] = hwaccel.value
        else:
            self.hwaccel = hwaccel
        self.target_height = target_height
        self.target_width = target_width

        # Compute scaled resolution to conserve shared memory and decode overhead
        self.width, self.height = self._compute_scaled_dimensions(
            self.orig_width,
            self.orig_height,
            target_width=self.target_width,
            target_height=self.target_height,
        )

        # Unique shared memory name
        pid = os.getpid()
        safe_id = self.unique_id.replace('/', '_').replace('\\', '_')
        self.shm_name = f'psio_{safe_id}_{pid}_{int(time.time() * 1000) % 1000000}'

        # Allocate shared memory circular buffer
        self.buffer = SharedVideoCircularBuffer(
            name=self.shm_name,
            buf_len=self.buf_len,
            width=self.width,
            height=self.height,
            channels=3,
            create=True,
        )

        # Shared synchronization objects
        self.cmd_queue: mp.Queue = mp.Queue()
        self.slot_fids = mp.Array('q', [-1] * self.buf_len)
        self.slot_toas = mp.Array('d', [0.0] * self.buf_len)
        self.slot_valid = mp.Array('b', [0] * self.buf_len)
        self.write_head = mp.Value('i', 0)
        self.read_head = mp.Value('q', 0)
        self.new_frame_event = mp.Event()
        self.metadata_lock = mp.Lock()

        # Start subprocess
        self.process = mp.Process(
            target=_video_decoder_worker_entry,
            args=(
                self.video_path,
                self.toas if len(self.toas) > 0 else None,
                self.fps,
                self.shm_name,
                self.width,
                self.height,
                self.buf_len,
                self.cmd_queue,
                self.slot_fids,
                self.slot_toas,
                self.slot_valid,
                self.write_head,
                self.read_head,
                self.new_frame_event,
                self.metadata_lock,
                self.hwaccel,
                self.history_len,
            ),
            daemon=True,
        )
        self.process.start()
        # Pre-seed buffer from frame 0
        self.request_seek(0)

    def get_read_head(self) -> int:
        """Return the current anchored read head frame index."""
        with self.metadata_lock:
            return int(self.read_head.value)

    def request_seek(self, frame_id: int, read_head_target: Optional[int] = None):
        """Request the decoding subprocess to seek to `frame_id`.

        When `read_head_target` is provided (e.g. backward pre-roll seeks), decoding starts
        at `frame_id` while backpressure anchors around `read_head_target >= frame_id`.
        """
        seek_start = max(0, int(frame_id))
        rh_target = seek_start if read_head_target is None else max(seek_start, int(read_head_target))
        with self.metadata_lock:
            self.read_head.value = rh_target
        self.cmd_queue.put(('seek', (seek_start, rh_target)))

    def get_frame(self, frame_id: int, copy: bool = True) -> Optional[Tuple[np.ndarray, float]]:
        """Instant O(1) lookup of a frame from shared memory.

        Updates `read_head` only on cache hit so pending seeks are not raced by
        premature forward decoding.
        """
        slot_idx = frame_id % self.buf_len
        with self.metadata_lock:
            if self.slot_fids[slot_idx] == frame_id and self.slot_valid[slot_idx] == 1:
                self.read_head.value = frame_id
                toa_s = float(self.slot_toas[slot_idx])
                arr = self.buffer.frames[slot_idx].copy() if copy else self.buffer.frames[slot_idx]
                return arr, toa_s
        return None

    def wait_for_frame(
        self,
        frame_id: int,
        timeout_s: float = 0.5,
        copy: bool = True,
        should_abort: Optional[Callable[[], bool]] = None,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Wait for frame to be decoded, or return None on timeout/abort."""
        start_t = time.perf_counter()
        while (time.perf_counter() - start_t) < timeout_s:
            if should_abort is not None and should_abort():
                return None
            res = self.get_frame(frame_id, copy=copy)
            if res is not None:
                return res
            self.new_frame_event.wait(timeout=0.02)
            self.new_frame_event.clear()
        if should_abort is not None and should_abort():
            return None
        return self.get_frame(frame_id, copy=copy)

    def stop(self):
        """Terminate decoding subprocess and release shared memory."""
        try:
            self.cmd_queue.put(('stop', None))
        except Exception:
            pass

        if self.process.is_alive():
            self.process.join(timeout=1.0)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=0.5)

        self.buffer.close()


class Cache:
    """Legacy Cache interface retained for backwards compatibility."""

    def __init__(self, fetch_fn: Callable[[Any], Dict[Any, Any]], fetch_offset: int):
        self._cache: Dict[Any, Any] = {}
        self._fetch_fn = fetch_fn
        self._fetch_offset = fetch_offset
        self._request_queue: Queue[DataRequest] = Queue()
        self._data_events: Dict[Any, Any] = defaultdict(mp.Event)

    def start(self):
        pass

    def join(self):
        pass

    def get_data(self, key: Any) -> Any:
        if key in self._cache:
            return self._cache[key]
        self._cache = self._fetch_fn(max(0, key - self._fetch_offset))
        return self._cache.get(key, b'')
