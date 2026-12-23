"""
Pipeline Overlay Manager for PysioViz.

Loads and synchronizes computer vision gait analysis artifacts (Stage 1 ingestion
bounding boxes and foreground segmentation masks, Stage 4 2D/3D dense landmarks,
and Stage 8 wireframe reprojection overlays) on top of external camera video feeds.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import threading
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
try:
    from PyQt6 import QtGui
    HAS_PYQT6 = True
except ImportError:
    QtGui = None  # type: ignore[assignment]
    HAS_PYQT6 = False

try:
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

try:
    import zarr
    HAS_ZARR = True
except ImportError:
    HAS_ZARR = False

try:
    import numcodecs
    HAS_NUMCODECS = True
except ImportError:
    numcodecs = None  # type: ignore[assignment]
    HAS_NUMCODECS = False


_THREAD_LOCAL = threading.local()


def _get_zstd_codec() -> Any:
    """Return a thread-local numcodecs.Zstd instance for lock-free parallel decoding."""
    codec = getattr(_THREAD_LOCAL, 'zstd_codec', None)
    if codec is None:
        codec = numcodecs.Zstd()
        _THREAD_LOCAL.zstd_codec = codec
    return codec


@dataclass(frozen=True)
class _DirectZarrMaskReader:
    """Fast-path reader for Zarr v3 LocalStore mask arrays chunked along axis 0.

    Bypasses Zarr v3's async-to-sync event-loop bridge so multiple worker threads can
    read and Zstd-decompress chunks in parallel with the GIL released.
    """

    dataset_dir: Path
    total_v: int
    chunk_t: int
    height: int
    width: int
    separator: str
    use_zstd: bool

    def read_chunk(self, chunk_idx: int) -> Optional[np.ndarray]:
        chunk_start = chunk_idx * self.chunk_t
        if chunk_idx < 0 or chunk_start >= self.total_v:
            return None
        actual_t = min(self.chunk_t, self.total_v - chunk_start)

        if self.separator == '/':
            chunk_path = self.dataset_dir / 'c' / str(chunk_idx) / '0' / '0'
        else:
            chunk_path = self.dataset_dir / 'c' / f'{chunk_idx}{self.separator}0{self.separator}0'

        if not chunk_path.exists():
            return None

        raw = chunk_path.read_bytes()
        buf = _get_zstd_codec().decode(raw) if self.use_zstd else raw
        expected_bytes = self.chunk_t * self.height * self.width
        if len(buf) != expected_bytes:
            raise ValueError(f'Unexpected decoded chunk size {len(buf)} != {expected_bytes}')
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(self.chunk_t, self.height, self.width)
        return arr[:actual_t] if actual_t < self.chunk_t else arr


# Hardware camera serial IDs matching hermes-gait-analysis conventions
DEFAULT_CAMERA_IDS: Tuple[int, ...] = (40478064, 40549960, 40549975, 40549976)
CAMERA_ID_TO_INT8: Dict[int, int] = {cam_id: idx for idx, cam_id in enumerate(DEFAULT_CAMERA_IDS)}
INT8_TO_CAMERA_ID: Dict[int, int] = {idx: cam_id for idx, cam_id in enumerate(DEFAULT_CAMERA_IDS)}

# Standard anatomical bone linkages for monocular poses (e.g. 17 COCO / 23 Xsens joints)
XSENS_BONES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    (4, 7), (7, 8), (8, 9), (9, 10),
    (4, 11), (11, 12), (12, 13), (13, 14),
    (0, 15), (15, 16), (16, 17), (17, 18),
    (0, 19), (19, 20), (20, 21), (21, 22),
]


@dataclass
class FrameOverlayData:
    """Synchronized overlay telemetry for a single camera frame."""

    cam_id: str
    frame_idx: int
    t_mid_sec: float
    subj_present: bool
    reid_cosine_sim: float
    bbox_xyxy: Optional[Tuple[float, float, float, float]] = None
    v_idx: Optional[int] = None
    keypoints_2d: Optional[np.ndarray] = None  # (K, 2) float32 in full-frame pixels
    keypoint_confs: Optional[np.ndarray] = None  # (K,) float32
    bone_polylines: Optional[List[List[Tuple[float, float]]]] = None
    track_id: int = -1
    target_prob: float = 0.0
    reid_margin: float = 0.0
    det_score: float = 0.0
    assoc_state: int = 0
    all_detections: Optional[List[Dict[str, Any]]] = None


class PipelineOverlayManager:
    """Manages lazy loading, memory indexing, and fast retrieval of pipeline overlays."""

    def __init__(
        self,
        parquet_path: Optional[str | Path] = None,
        zarr_path: Optional[str | Path] = None,
        dense_zarr_path: Optional[str | Path] = None,
        telemetry_dir: Optional[str | Path] = None,
        detections_parquet_path: Optional[str | Path] = None,
        max_mask_cache_size: int = 1024,
        num_prefetch_workers: int = 4,
    ):
        self.parquet_path: Optional[Path] = Path(parquet_path) if parquet_path else None
        self.detections_parquet_path: Optional[Path] = (
            Path(detections_parquet_path) if detections_parquet_path else None
        )
        if (
            self.detections_parquet_path is None
            and self.parquet_path is not None
            and self.parquet_path.parent.exists()
        ):
            cand_det = self.parquet_path.parent / 'detections.parquet'
            if cand_det.exists() and cand_det != self.parquet_path:
                self.detections_parquet_path = cand_det
        self.zarr_path: Optional[Path] = Path(zarr_path) if zarr_path else None
        self.dense_zarr_path: Optional[Path] = Path(dense_zarr_path) if dense_zarr_path else None
        self.telemetry_dir: Optional[Path] = Path(telemetry_dir) if telemetry_dir else None

        # Lookups: (cam_str, frame_idx) -> FrameOverlayData
        self._frame_data: Dict[Tuple[str, int], FrameOverlayData] = {}
        # Sorted frame indices per camera for fast nearest-neighbor fallback
        self._cam_frames: Dict[str, np.ndarray] = {}

        # Zarr store references and pre-resolved per-camera mask readers
        self._zarr_root: Optional[Any] = None
        self._dense_zarr_root: Optional[Any] = None
        self._mask_datasets: Dict[str, Any] = {}
        self._direct_mask_readers: Dict[str, _DirectZarrMaskReader] = {}
        self._mask_chunk_t: Dict[str, int] = {}
        self._mask_total_v: Dict[str, int] = {}
        self._pose_missing_cams: Set[str] = set()

        # In-memory numerical caches: cam_str -> np.ndarray
        self._affines: Dict[str, np.ndarray] = {}
        self._mono_kps: Dict[str, np.ndarray] = {}
        self._mono_confs: Dict[str, np.ndarray] = {}
        self._kp2d_all: Dict[str, np.ndarray] = {}
        self._reid_emb: Dict[str, np.ndarray] = {}
        self._dense_kps: Dict[str, np.ndarray] = {}
        self._dense_confs: Dict[str, np.ndarray] = {}

        # Two-level LRU mask cache:
        # 1. Chunk cache: (cam_str, chunk_idx) -> uint8 (T, H, W) array (or None for empty sparse chunk)
        # 2. Zero-copy QImage cache: (cam_str, v_idx) -> (QImage, xmin, ymin, side)
        self._max_mask_cache_size = max(128, max_mask_cache_size)
        self._max_chunk_cache_entries = max(20, self._max_mask_cache_size // 64)
        self._max_qimage_cache_size = min(256, self._max_mask_cache_size)
        self._mask_chunk_cache: OrderedDict[Tuple[str, int], Optional[np.ndarray]] = OrderedDict()
        self._mask_qimage_cache: OrderedDict[Tuple[str, int], Tuple[QtGui.QImage, float, float, float]] = OrderedDict()
        self._cache_lock = threading.Lock()

        # Pre-built color table for Format_Indexed8 (0: transparent, 1: neon emerald #00f5a0 with ~38% alpha)
        self._mask_color_table: List[int] = (
            [
                QtGui.qRgba(0, 0, 0, 0),
                QtGui.qRgba(0, 245, 160, 95),
            ]
            if HAS_PYQT6
            else [0, 1]
        )

        # Multi-threaded priority prefetch pool with per-chunk deduplication
        self._prefetch_queue: queue.PriorityQueue[Tuple[int, int, str, int]] = queue.PriorityQueue()
        self._queued_priority: Dict[Tuple[str, int], int] = {}
        self._active_chunks: Set[Tuple[str, int]] = set()
        self._prefetch_seq: int = 0
        self._last_v_idx: Dict[str, int] = {}
        self._mask_ready_callback: Optional[Callable[[str, int, int], None]] = None
        self._prefetch_running = True
        self._num_prefetch_workers = max(1, int(num_prefetch_workers))
        self._prefetch_threads: List[threading.Thread] = [
            threading.Thread(
                target=self._run_prefetch_worker,
                daemon=True,
                name=f'OverlayMaskPrefetchWorker-{i}',
            )
            for i in range(self._num_prefetch_workers)
        ]

        # Reprojection overlays from Stage 8 JSON: (cam_str, frame_idx) -> polylines
        self._reproj_polylines: Dict[Tuple[str, int], List[List[Tuple[float, float]]]] = {}

        # Display flags
        self.show_bboxes: bool = True
        self.show_masks: bool = True
        self.show_poses: bool = True
        self.show_reid_labels: bool = True
        self.show_detections: bool = True

        self._load_all()
        for t in self._prefetch_threads:
            t.start()
        self._warm_initial_chunks()

    @classmethod
    def discover(cls, search_root: str | Path) -> Optional[PipelineOverlayManager]:
        """Auto-discover Stage 1/4/8 artifacts in a session or pipeline data root."""
        root = Path(search_root).resolve()
        search_bases = [root, root.parent, root / 'data']
        candidates_parquet = [
            *[base / '01_ingestion' / 'frame_index.parquet' for base in search_bases],
            root / 'frame_index.parquet',
        ]
        candidates_detections = [
            *[base / '01_ingestion' / 'detections.parquet' for base in search_bases],
            root / 'detections.parquet',
        ]
        candidates_zarr = [
            *[base / '01_ingestion' / 'masks_and_kp2d.zarr' for base in search_bases],
            root / 'masks_and_kp2d.zarr',
        ]
        candidates_dense = [
            *[base / '04_landmarks' / 'dense_observations.zarr' for base in search_bases],
            root / 'dense_observations.zarr',
        ]
        candidates_telemetry = [
            *[base / '08_gui_telemetry' for base in search_bases],
        ]

        found_parquet = next((p for p in candidates_parquet if p.exists() and p.is_file()), None)
        found_detections = next((p for p in candidates_detections if p.exists() and p.is_file()), None)
        found_zarr = next((p for p in candidates_zarr if p.exists()), None)
        found_dense = next((p for p in candidates_dense if p.exists()), None)
        found_telem = next((p for p in candidates_telemetry if p.exists() and p.is_dir()), None)

        if found_parquet or found_detections or found_zarr:
            return cls(
                parquet_path=found_parquet or found_detections,
                zarr_path=found_zarr,
                dense_zarr_path=found_dense,
                telemetry_dir=found_telem,
                detections_parquet_path=found_detections,
            )
        return None

    def _load_all(self):
        """Load parquet index, initialize zarr handles, and load telemetry polylines."""
        self._load_parquet()
        self._load_detections_parquet()
        self._open_zarr()
        self._load_telemetry_json()

    def _normalize_cam_id(self, cam_id: Any) -> str:
        """Convert camera ID representation into canonical serial string."""
        s = str(cam_id).strip()
        if s.startswith('cam_'):
            s = s[4:]
        elif s.startswith('cameras_'):
            s = s[8:]
        # Check if int8 index (0..3)
        if s.isdigit():
            val = int(s)
            if val in INT8_TO_CAMERA_ID:
                return str(INT8_TO_CAMERA_ID[val])
        return s

    def _load_parquet(self):
        """Load and index frame_index.parquet into fast memory tables."""
        if not self.parquet_path or not self.parquet_path.exists() or not HAS_PYARROW:
            return

        try:
            tbl = pq.read_table(str(self.parquet_path))
            pydict = tbl.to_pydict()
            # If parquet_path is actually detections.parquet, delegate to _load_detections_parquet
            if 'is_target' in pydict and 'subj_present' not in pydict:
                if self.detections_parquet_path is None:
                    self.detections_parquet_path = self.parquet_path
                return

            cam_ids = pydict.get('cam_id', [])
            frame_indices = pydict.get('frame_idx', [])
            t_mids = pydict.get('t_mid_sec', [])
            subj_presents = pydict.get('subj_present', [])
            reid_sims = pydict.get('reid_cosine_sim', [])
            bboxes = pydict.get('bbox_xyxy', [])

            cam_v_counts: Dict[str, int] = {}
            frames_by_cam: Dict[str, List[int]] = {}

            for i in range(len(frame_indices)):
                raw_cid = cam_ids[i]
                cam_str = self._normalize_cam_id(raw_cid)
                f_idx = int(frame_indices[i])
                v_idx = cam_v_counts.get(cam_str, 0)
                cam_v_counts[cam_str] = v_idx + 1

                bbox_raw = bboxes[i] if i < len(bboxes) else [0.0, 0.0, 0.0, 0.0]
                bbox = tuple(float(x) for x in bbox_raw) if len(bbox_raw) == 4 else None

                entry = FrameOverlayData(
                    cam_id=cam_str,
                    frame_idx=f_idx,
                    t_mid_sec=float(t_mids[i]) if i < len(t_mids) else 0.0,
                    subj_present=bool(subj_presents[i]) if i < len(subj_presents) else False,
                    reid_cosine_sim=float(reid_sims[i]) if i < len(reid_sims) else 0.0,
                    bbox_xyxy=bbox,
                    v_idx=v_idx,
                )
                self._frame_data[(cam_str, f_idx)] = entry
                if cam_str not in frames_by_cam:
                    frames_by_cam[cam_str] = []
                frames_by_cam[cam_str].append(f_idx)

            for c, f_list in frames_by_cam.items():
                self._cam_frames[c] = np.array(f_list, dtype=np.int64)

        except Exception as e:
            print(f'[PipelineOverlayManager] Error loading parquet {self.parquet_path}: {e}', flush=True)

    def _load_detections_parquet(self):
        """Load 01_ingestion/detections.parquet and attach per-frame detections and Pass B metrics."""
        if not self.detections_parquet_path or not self.detections_parquet_path.exists() or not HAS_PYARROW:
            return

        try:
            tbl = pq.read_table(str(self.detections_parquet_path))
            pydict = tbl.to_pydict()
            cam_ids = pydict.get('cam_id', [])
            frame_indices = pydict.get('frame_idx', [])
            t_mids = pydict.get('t_mid_sec', [])
            det_ids = pydict.get('det_id', [])
            track_ids = pydict.get('track_id', [])
            bboxes = pydict.get('bbox_xyxy', [])
            det_scores = pydict.get('det_score', [])
            reid_sims = pydict.get('reid_sim_anchor', [])
            reid_margins = pydict.get('reid_margin', [])
            target_probs = pydict.get('target_prob', [])
            is_targets = pydict.get('is_target', [])
            assoc_states = pydict.get('assoc_state', [])
            emb_rows = pydict.get('emb_row', [])

            frames_by_cam: Dict[str, List[int]] = {}
            cam_v_counts: Dict[str, int] = {}

            for i in range(len(frame_indices)):
                cam_str = self._normalize_cam_id(cam_ids[i])
                f_idx = int(frame_indices[i])
                key = (cam_str, f_idx)
                bbox_raw = bboxes[i] if i < len(bboxes) else [0.0, 0.0, 0.0, 0.0]
                bbox = tuple(float(x) for x in bbox_raw) if len(bbox_raw) == 4 else (0.0, 0.0, 0.0, 0.0)

                det_record = {
                    'det_id': int(det_ids[i]) if i < len(det_ids) else 0,
                    'track_id': int(track_ids[i]) if i < len(track_ids) else -1,
                    'bbox_xyxy': bbox,
                    'det_score': float(det_scores[i]) if i < len(det_scores) else 0.0,
                    'reid_sim_anchor': float(reid_sims[i]) if i < len(reid_sims) else 0.0,
                    'reid_margin': float(reid_margins[i]) if i < len(reid_margins) else 0.0,
                    'target_prob': float(target_probs[i]) if i < len(target_probs) else 0.0,
                    'is_target': bool(is_targets[i]) if i < len(is_targets) else False,
                    'assoc_state': int(assoc_states[i]) if i < len(assoc_states) else 0,
                    'emb_row': int(emb_rows[i]) if i < len(emb_rows) else -1,
                }

                if key not in self._frame_data:
                    v_idx = cam_v_counts.get(cam_str, 0)
                    cam_v_counts[cam_str] = v_idx + 1
                    self._frame_data[key] = FrameOverlayData(
                        cam_id=cam_str,
                        frame_idx=f_idx,
                        t_mid_sec=float(t_mids[i]) if i < len(t_mids) else 0.0,
                        subj_present=det_record['is_target'],
                        reid_cosine_sim=det_record['reid_sim_anchor'],
                        bbox_xyxy=bbox if det_record['is_target'] else (0.0, 0.0, 0.0, 0.0),
                        v_idx=v_idx,
                        track_id=det_record['track_id'] if det_record['is_target'] else -1,
                        target_prob=det_record['target_prob'],
                        reid_margin=det_record['reid_margin'],
                        det_score=det_record['det_score'],
                        assoc_state=det_record['assoc_state'],
                        all_detections=[det_record],
                    )
                    if cam_str not in frames_by_cam:
                        frames_by_cam[cam_str] = []
                    frames_by_cam[cam_str].append(f_idx)
                else:
                    entry = self._frame_data[key]
                    if entry.all_detections is None:
                        entry.all_detections = []
                    entry.all_detections.append(det_record)
                    if det_record['is_target']:
                        entry.subj_present = True
                        entry.reid_cosine_sim = det_record['reid_sim_anchor']
                        entry.track_id = det_record['track_id']
                        entry.target_prob = det_record['target_prob']
                        entry.reid_margin = det_record['reid_margin']
                        entry.det_score = det_record['det_score']
                        entry.assoc_state = det_record['assoc_state']
                        if entry.bbox_xyxy is None or entry.bbox_xyxy == (0.0, 0.0, 0.0, 0.0):
                            entry.bbox_xyxy = bbox

            if not self._cam_frames and frames_by_cam:
                for c, f_list in frames_by_cam.items():
                    self._cam_frames[c] = np.array(sorted(set(f_list)), dtype=np.int64)
        except Exception as e:
            print(f'[PipelineOverlayManager] Error loading detections parquet {self.detections_parquet_path}: {e}', flush=True)

    def _build_direct_mask_reader(self, cam_str: str, mask_ds: Any) -> Optional[_DirectZarrMaskReader]:
        """Inspect Zarr v3 mask metadata and build a direct Zstd/raw reader when safe."""
        if self.zarr_path is None or not self.zarr_path.is_dir():
            return None

        metadata = getattr(mask_ds, 'metadata', None)
        if getattr(metadata, 'zarr_format', None) != 3:
            return None
        if getattr(mask_ds, 'shards', None) is not None:
            return None
        if getattr(metadata, 'storage_transformers', ()):
            return None
        if mask_ds.ndim != 3 or len(mask_ds.chunks) != 3:
            return None

        total_v, h, w = (int(x) for x in mask_ds.shape)
        chunk_t, chunk_h, chunk_w = (int(x) for x in mask_ds.chunks)
        if chunk_t <= 0 or chunk_h != h or chunk_w != w:
            return None
        if mask_ds.dtype not in (np.dtype(np.bool_), np.dtype(np.uint8)):
            return None
        if bool(getattr(metadata, 'fill_value', 0)):
            return None

        cke = getattr(metadata, 'chunk_key_encoding', None)
        separator = getattr(cke, 'separator', '/')
        if type(cke).__name__ != 'DefaultChunkKeyEncoding' or separator not in ('/', '.'):
            return None

        codecs = tuple(getattr(metadata, 'codecs', ()))
        codec_names = tuple(type(c).__name__ for c in codecs)
        if codec_names == ('BytesCodec',):
            use_zstd = False
        elif codec_names == ('BytesCodec', 'ZstdCodec') and HAS_NUMCODECS:
            use_zstd = True
        else:
            return None

        dataset_dir = self.zarr_path / 'fg_masks' / f'cam_{cam_str}'
        if not dataset_dir.is_dir():
            return None

        return _DirectZarrMaskReader(
            dataset_dir=dataset_dir,
            total_v=total_v,
            chunk_t=chunk_t,
            height=h,
            width=w,
            separator=separator,
            use_zstd=use_zstd,
        )

    def _register_mask_dataset(self, cam_str: str, mask_ds: Any):
        """Cache Zarr mask dataset handle, chunk size, and optional direct reader."""
        self._mask_datasets[cam_str] = mask_ds
        total_v = int(mask_ds.shape[0])
        chunk_t = max(1, int(mask_ds.chunks[0])) if mask_ds.chunks else 64
        self._mask_total_v[cam_str] = total_v
        self._mask_chunk_t[cam_str] = chunk_t
        self._max_chunk_cache_entries = max(
            20,
            (self._max_mask_cache_size + chunk_t - 1) // chunk_t,
        )
        direct_reader = self._build_direct_mask_reader(cam_str, mask_ds)
        if direct_reader is not None:
            self._direct_mask_readers[cam_str] = direct_reader

    def _open_zarr(self):
        """Open masks_and_kp2d.zarr and optional dense_observations.zarr in read-only mode and preload arrays."""
        if not HAS_ZARR:
            return

        cam_keys = set(self._cam_frames.keys()) | {str(c) for c in DEFAULT_CAMERA_IDS}

        if self.zarr_path and self.zarr_path.exists():
            try:
                self._zarr_root = zarr.open_group(store=str(self.zarr_path), mode='r')
                for cam_str in cam_keys:
                    aff_path = f'affine_c2i/cam_{cam_str}'
                    if aff_path in self._zarr_root:
                        self._affines[cam_str] = np.asarray(self._zarr_root[aff_path], dtype=np.float32)
                    kp_mono_path = f'kp2d_mono/cam_{cam_str}'
                    if kp_mono_path in self._zarr_root:
                        self._mono_kps[cam_str] = np.asarray(self._zarr_root[kp_mono_path], dtype=np.float32)
                    conf_mono_path = f'kp2d_mono_conf/cam_{cam_str}'
                    if conf_mono_path in self._zarr_root:
                        self._mono_confs[cam_str] = np.asarray(self._zarr_root[conf_mono_path], dtype=np.float32)
                    kp_all_path = f'kp2d_all/cam_{cam_str}'
                    if kp_all_path in self._zarr_root:
                        self._kp2d_all[cam_str] = np.asarray(self._zarr_root[kp_all_path], dtype=np.float32)
                    mask_path = f'fg_masks/cam_{cam_str}'
                    if mask_path in self._zarr_root:
                        self._register_mask_dataset(cam_str, self._zarr_root[mask_path])
            except Exception as e:
                print(f'[PipelineOverlayManager] Error opening Zarr {self.zarr_path}: {e}', flush=True)

        if self.dense_zarr_path and self.dense_zarr_path.exists():
            try:
                self._dense_zarr_root = zarr.open_group(store=str(self.dense_zarr_path), mode='r')
                for cam_str in cam_keys:
                    kp_path = f'kp2d_full/cam_{cam_str}'
                    if kp_path in self._dense_zarr_root:
                        self._dense_kps[cam_str] = np.asarray(self._dense_zarr_root[kp_path], dtype=np.float32)
                    conf_path = f'kp2d_conf/cam_{cam_str}'
                    if conf_path in self._dense_zarr_root:
                        self._dense_confs[cam_str] = np.asarray(self._dense_zarr_root[conf_path], dtype=np.float32)
            except Exception as e:
                print(f'[PipelineOverlayManager] Error opening dense landmarks Zarr: {e}', flush=True)

    def _load_telemetry_json(self):
        """Load optional Stage 8 2D reprojection polylines."""
        if not self.telemetry_dir or not self.telemetry_dir.exists():
            return

        try:
            for p in self.telemetry_dir.glob('reprojection_overlays_*.json'):
                cam_stem = p.stem[len('reprojection_overlays_'):]
                cam_str = self._normalize_cam_id(cam_stem)
                data = json.loads(p.read_text(encoding='utf-8'))
                for f_item in data.get('frames', []):
                    f_idx = int(f_item['frame_idx'])
                    polys = [
                        [tuple(float(c) for c in pt) for pt in poly]
                        for poly in f_item.get('bone_polylines_uv', [])
                    ]
                    self._reproj_polylines[(cam_str, f_idx)] = polys
        except Exception as e:
            print(f'[PipelineOverlayManager] Error loading telemetry overlays: {e}', flush=True)

    def get_overlay_data(self, cam_id: str, frame_idx: int) -> Optional[FrameOverlayData]:
        """Retrieve synchronized overlay metadata for a camera and frame index."""
        cam_str = self._normalize_cam_id(cam_id)
        key = (cam_str, frame_idx)
        if key in self._frame_data:
            entry = self._frame_data[key]
        else:
            # Check if nearest frame is close (within 2 frames)
            if cam_str in self._cam_frames:
                arr = self._cam_frames[cam_str]
                pos = np.searchsorted(arr, frame_idx)
                cand_idx = None
                if pos < len(arr) and abs(arr[pos] - frame_idx) <= 2:
                    cand_idx = int(arr[pos])
                elif pos > 0 and abs(arr[pos - 1] - frame_idx) <= 2:
                    cand_idx = int(arr[pos - 1])
                if cand_idx is not None:
                    entry = self._frame_data.get((cam_str, cand_idx))
                else:
                    return None
            else:
                return None

        if entry is None:
            return None

        # Return cached pose data immediately if already populated
        if entry.bone_polylines is not None or entry.keypoints_2d is not None:
            return entry

        # Attach 2D pose / wireframe polylines if available
        if key in self._reproj_polylines:
            entry.bone_polylines = self._reproj_polylines[key]
        elif cam_str in self._dense_kps and entry.v_idx is not None:
            dense_arr = self._dense_kps[cam_str]
            if entry.v_idx < len(dense_arr):
                entry.keypoints_2d = dense_arr[entry.v_idx]
                if cam_str in self._dense_confs:
                    entry.keypoint_confs = self._dense_confs[cam_str][entry.v_idx]
        elif cam_str in self._mono_kps and entry.v_idx is not None:
            mono_arr = self._mono_kps[cam_str]
            if entry.v_idx < len(mono_arr):
                entry.keypoints_2d = mono_arr[entry.v_idx]
                if cam_str in self._mono_confs:
                    entry.keypoint_confs = self._mono_confs[cam_str][entry.v_idx]
        elif cam_str not in self._pose_missing_cams and self._dense_zarr_root is not None and entry.v_idx is not None:
            kp_path = f'kp2d_full/cam_{cam_str}'
            conf_path = f'kp2d_conf/cam_{cam_str}'
            if kp_path in self._dense_zarr_root:
                try:
                    self._dense_kps[cam_str] = np.asarray(self._dense_zarr_root[kp_path], dtype=np.float32)
                    entry.keypoints_2d = self._dense_kps[cam_str][entry.v_idx]
                    if conf_path in self._dense_zarr_root:
                        self._dense_confs[cam_str] = np.asarray(self._dense_zarr_root[conf_path], dtype=np.float32)
                        entry.keypoint_confs = self._dense_confs[cam_str][entry.v_idx]
                except Exception:
                    pass
            else:
                self._pose_missing_cams.add(cam_str)
        elif cam_str not in self._pose_missing_cams and self._zarr_root is not None and entry.v_idx is not None:
            kp_mono_path = f'kp2d_mono/cam_{cam_str}'
            conf_mono_path = f'kp2d_mono_conf/cam_{cam_str}'
            if kp_mono_path in self._zarr_root:
                try:
                    self._mono_kps[cam_str] = np.asarray(self._zarr_root[kp_mono_path], dtype=np.float32)
                    entry.keypoints_2d = self._mono_kps[cam_str][entry.v_idx]
                    if conf_mono_path in self._zarr_root:
                        self._mono_confs[cam_str] = np.asarray(self._zarr_root[conf_mono_path], dtype=np.float32)
                        entry.keypoint_confs = self._mono_confs[cam_str][entry.v_idx]
                except Exception:
                    pass
            else:
                self._pose_missing_cams.add(cam_str)

        if entry.keypoints_2d is None and cam_str in self._kp2d_all and entry.all_detections:
            kp_all_arr = self._kp2d_all[cam_str]
            for det_rec in entry.all_detections:
                if det_rec.get('is_target') and 0 <= int(det_rec.get('emb_row', -1)) < len(kp_all_arr):
                    kp_row = kp_all_arr[int(det_rec['emb_row'])]
                    entry.keypoints_2d = kp_row[:, :2]
                    entry.keypoint_confs = kp_row[:, 2]
                    break

        return entry

    def set_mask_ready_callback(self, callback: Optional[Callable[[str, int, int], None]]):
        """Register an optional callback `(cam_str, chunk_start, chunk_end)` fired when a mask chunk loads."""
        self._mask_ready_callback = callback

    def _warm_initial_chunks(self):
        """Pre-enqueue chunk 0 for each discovered mask camera so initial display is instant."""
        for cam_str in list(self._mask_datasets.keys()):
            self._enqueue_chunk_prefetch(cam_str, 0, priority=1)

    def _ensure_mask_dataset(self, cam_str: str) -> Optional[Any]:
        """Return cached Zarr mask dataset handle for `cam_str`, resolving lazily if needed."""
        mask_ds = self._mask_datasets.get(cam_str)
        if mask_ds is not None:
            return mask_ds
        if self._zarr_root is None:
            return None
        mask_ds_name = f'fg_masks/cam_{cam_str}'
        if mask_ds_name not in self._zarr_root:
            return None
        mask_ds = self._zarr_root[mask_ds_name]
        self._register_mask_dataset(cam_str, mask_ds)
        return mask_ds

    def _ensure_affines(self, cam_str: str) -> Optional[np.ndarray]:
        """Return cached affine transform array for `cam_str`, loading lazily if needed."""
        aff_arr = self._affines.get(cam_str)
        if aff_arr is not None:
            return aff_arr
        if self._zarr_root is None:
            return None
        affine_ds_name = f'affine_c2i/cam_{cam_str}'
        if affine_ds_name not in self._zarr_root:
            return None
        aff_arr = np.asarray(self._zarr_root[affine_ds_name], dtype=np.float32)
        self._affines[cam_str] = aff_arr
        return aff_arr

    def _build_qimage_entry(
        self,
        cam_str: str,
        v_idx: int,
        chunk_arr: Optional[np.ndarray],
        chunk_start: int,
    ) -> Optional[Tuple[QtGui.QImage, float, float, float]]:
        """Construct a zero-copy Format_Indexed8 QImage view backed by the cached chunk array."""
        if chunk_arr is None or not HAS_PYQT6:
            return None
        local_idx = v_idx - chunk_start
        if local_idx < 0 or local_idx >= len(chunk_arr):
            return None

        aff_arr = self._ensure_affines(cam_str)
        if aff_arr is None or len(aff_arr) == 0:
            return None

        m = chunk_arr[local_idx]
        if not m.flags.c_contiguous:
            m = np.ascontiguousarray(m)
        h, w = m.shape

        # Zero-copy buffer wrap into indexed 8-bit QImage; attach backing array ref so
        # the numpy memory stays alive even if the chunk is later evicted from LRU cache.
        qimg = QtGui.QImage(m.data, w, h, w, QtGui.QImage.Format.Format_Indexed8)
        qimg.setColorTable(self._mask_color_table)
        qimg._backing_ref = m  # type: ignore[attr-defined]

        affine = aff_arr[v_idx] if v_idx < len(aff_arr) else aff_arr[0]
        scale = float(affine[0, 0])
        xmin = float(affine[0, 2])
        ymin = float(affine[1, 2])
        side = scale * float(w)
        return (qimg, xmin, ymin, side)

    def _read_mask_chunk_array(self, cam_str: str, chunk_idx: int) -> Tuple[Optional[np.ndarray], int, int]:
        """Read and decompress one native Zarr chunk without holding `_cache_lock`."""
        direct_reader = self._direct_mask_readers.get(cam_str)
        if direct_reader is not None:
            chunk_start = chunk_idx * direct_reader.chunk_t
            chunk_end = min(direct_reader.total_v, chunk_start + direct_reader.chunk_t)
            if chunk_start >= direct_reader.total_v or chunk_idx < 0:
                return None, chunk_start, chunk_end
            try:
                arr = direct_reader.read_chunk(chunk_idx)
                return arr, chunk_start, chunk_end
            except Exception:
                # Fall through to standard Zarr API if direct read encounters an unexpected layout
                pass

        mask_ds = self._ensure_mask_dataset(cam_str)
        if mask_ds is None:
            return None, 0, 0
        total_v = self._mask_total_v.get(cam_str, int(mask_ds.shape[0]))
        chunk_t = self._mask_chunk_t.get(cam_str, max(1, int(mask_ds.chunks[0])))
        chunk_start = chunk_idx * chunk_t
        chunk_end = min(total_v, chunk_start + chunk_t)
        if chunk_idx < 0 or chunk_start >= total_v:
            return None, chunk_start, chunk_end
        arr = np.asarray(mask_ds[chunk_start:chunk_end], dtype=np.uint8)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        return arr, chunk_start, chunk_end

    def _store_chunk_in_cache(self, cam_str: str, chunk_idx: int, chunk_arr: Optional[np.ndarray]):
        """Insert a decoded chunk array into the chunk LRU cache under `_cache_lock`."""
        chunk_key = (cam_str, chunk_idx)
        evicted: List[Optional[np.ndarray]] = []
        with self._cache_lock:
            self._mask_chunk_cache[chunk_key] = chunk_arr
            self._mask_chunk_cache.move_to_end(chunk_key)
            while len(self._mask_chunk_cache) > self._max_chunk_cache_entries:
                _, old_arr = self._mask_chunk_cache.popitem(last=False)
                evicted.append(old_arr)
        # Release large evicted numpy buffers outside `_cache_lock` to prevent allocator stalls
        evicted.clear()

    def _load_mask_chunk(
        self,
        cam_str: str,
        v_idx: int,
    ) -> Optional[Tuple[QtGui.QImage, float, float, float]]:
        """Synchronously load one native-aligned Zarr chunk into the chunk cache and build `v_idx`."""
        if self._zarr_root is None or v_idx is None:
            return None

        mask_ds = self._ensure_mask_dataset(cam_str)
        if mask_ds is None:
            return None

        total_v = self._mask_total_v.get(cam_str, int(mask_ds.shape[0]))
        if v_idx < 0 or v_idx >= total_v:
            return None

        chunk_t = self._mask_chunk_t.get(cam_str, 64)
        chunk_idx = v_idx // chunk_t
        chunk_key = (cam_str, chunk_idx)

        with self._cache_lock:
            if chunk_key in self._mask_chunk_cache:
                self._mask_chunk_cache.move_to_end(chunk_key)
                chunk_arr = self._mask_chunk_cache[chunk_key]
                chunk_start = chunk_idx * chunk_t
                cached_hit = True
            else:
                chunk_arr = None
                chunk_start = chunk_idx * chunk_t
                cached_hit = False

        if not cached_hit:
            try:
                chunk_arr, chunk_start, _ = self._read_mask_chunk_array(cam_str, chunk_idx)
                self._store_chunk_in_cache(cam_str, chunk_idx, chunk_arr)
            except Exception:
                return None

        entry = self._build_qimage_entry(cam_str, v_idx, chunk_arr, chunk_start)
        if entry is not None:
            with self._cache_lock:
                self._mask_qimage_cache[(cam_str, v_idx)] = entry
                self._mask_qimage_cache.move_to_end((cam_str, v_idx))
                while len(self._mask_qimage_cache) > self._max_qimage_cache_size:
                    self._mask_qimage_cache.popitem(last=False)
        return entry

    def _enqueue_chunk_prefetch(self, cam_str: str, chunk_idx: int, priority: int = 1):
        """Deduplicated priority enqueue of a chunk for background decoding."""
        if not self._prefetch_running or chunk_idx < 0:
            return
        total_v = self._mask_total_v.get(cam_str)
        chunk_t = self._mask_chunk_t.get(cam_str, 64)
        if total_v is not None and (chunk_idx * chunk_t) >= total_v:
            return

        chunk_key = (cam_str, chunk_idx)
        with self._cache_lock:
            if chunk_key in self._mask_chunk_cache or chunk_key in self._active_chunks:
                return
            prev_prio = self._queued_priority.get(chunk_key)
            if prev_prio is not None and prev_prio <= priority:
                return
            self._queued_priority[chunk_key] = priority
            self._prefetch_seq += 1
            # Demand misses (priority 0) use LIFO so the most recent scrub/seek target wins;
            # speculative lookahead (priority >= 1) uses FIFO in playback order.
            order_key = -self._prefetch_seq if priority == 0 else self._prefetch_seq

        self._prefetch_queue.put((priority, order_key, cam_str, chunk_idx))

    def _schedule_lookahead(self, cam_str: str, v_idx: int):
        """Schedule direction-aware multi-chunk prefetch ahead of `v_idx`."""
        chunk_t = self._mask_chunk_t.get(cam_str, 64)
        chunk_idx = v_idx // chunk_t
        prev_v = self._last_v_idx.get(cam_str)
        self._last_v_idx[cam_str] = v_idx

        if prev_v is not None and v_idx < prev_v:
            # Backward scrubbing: prioritize previous chunk, then next
            if chunk_idx > 0:
                self._enqueue_chunk_prefetch(cam_str, chunk_idx - 1, priority=1)
            self._enqueue_chunk_prefetch(cam_str, chunk_idx + 1, priority=2)
        else:
            # Forward playback (1x, 2x, 4x): prefetch 2 full chunks ahead (e.g. 128 frames)
            self._enqueue_chunk_prefetch(cam_str, chunk_idx + 1, priority=1)
            self._enqueue_chunk_prefetch(cam_str, chunk_idx + 2, priority=2)

    def _trigger_prefetch(self, cam_str: str, target_v_idx: int):
        """Enqueue the chunk containing `target_v_idx` for background prefetching."""
        if not self._prefetch_running or target_v_idx < 0:
            return
        chunk_t = self._mask_chunk_t.get(cam_str, 64)
        self._enqueue_chunk_prefetch(cam_str, target_v_idx // chunk_t, priority=1)

    def prefetch_for_frame(self, cam_id: str, frame_idx: int):
        """Proactively prefetch the mask chunk for `(cam_id, frame_idx)` before video decode finishes."""
        if self._zarr_root is None or not self.show_masks:
            return
        cam_str = self._normalize_cam_id(cam_id)
        entry = self._frame_data.get((cam_str, frame_idx))
        if entry is None:
            arr = self._cam_frames.get(cam_str)
            if arr is not None and len(arr) > 0:
                pos = int(np.searchsorted(arr, frame_idx))
                cand_idx = None
                if pos < len(arr) and abs(int(arr[pos]) - frame_idx) <= 2:
                    cand_idx = int(arr[pos])
                elif pos > 0 and abs(int(arr[pos - 1]) - frame_idx) <= 2:
                    cand_idx = int(arr[pos - 1])
                if cand_idx is not None:
                    entry = self._frame_data.get((cam_str, cand_idx))
        if entry is None or entry.v_idx is None:
            return

        v_idx = entry.v_idx
        chunk_t = self._mask_chunk_t.get(cam_str, 64)
        chunk_idx = v_idx // chunk_t
        self._enqueue_chunk_prefetch(cam_str, chunk_idx, priority=0)
        self._schedule_lookahead(cam_str, v_idx)

    def _run_prefetch_worker(self):
        """Background worker thread pre-loading mask chunks into the chunk LRU cache in parallel."""
        while self._prefetch_running:
            try:
                priority, _order_key, cam_str, chunk_idx = self._prefetch_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if priority < 0 or not self._prefetch_running:
                break

            chunk_key = (cam_str, chunk_idx)
            with self._cache_lock:
                self._queued_priority.pop(chunk_key, None)
                if chunk_key in self._mask_chunk_cache or chunk_key in self._active_chunks:
                    continue
                self._active_chunks.add(chunk_key)

            chunk_start = 0
            chunk_end = 0
            loaded = False
            try:
                chunk_arr, chunk_start, chunk_end = self._read_mask_chunk_array(cam_str, chunk_idx)
                if chunk_end > chunk_start:
                    self._store_chunk_in_cache(cam_str, chunk_idx, chunk_arr)
                    loaded = True
            except Exception:
                pass
            finally:
                with self._cache_lock:
                    self._active_chunks.discard(chunk_key)

            if loaded and self._mask_ready_callback is not None and self._prefetch_running:
                try:
                    self._mask_ready_callback(cam_str, chunk_start, chunk_end)
                except Exception:
                    pass

    def get_mask_and_bounds(
        self,
        cam_id: str,
        v_idx: int,
        blocking: bool = True,
    ) -> Optional[Tuple[QtGui.QImage, float, float, float]]:
        """Retrieve pre-built transparent QImage mask and bounding geometry for canvas rendering.

        Args:
            cam_id: Camera identifier.
            v_idx: Sequential valid-frame index into the Zarr mask dataset.
            blocking: If False, never blocks the calling thread on cache miss; instead enqueues
                a high-priority background load and returns None immediately.

        Returns:
            Tuple of (mask_qimage, xmin, ymin, side) in full-frame image pixel space,
            or None if mask is not yet cached (when blocking=False) or unavailable.
        """
        if self._zarr_root is None or v_idx is None:
            return None

        cam_str = self._normalize_cam_id(cam_id)
        cache_key = (cam_str, v_idx)

        # 1. L1 cache: zero-copy QImage LRU hit
        l1_res: Optional[Tuple[QtGui.QImage, float, float, float]] = None
        with self._cache_lock:
            if cache_key in self._mask_qimage_cache:
                self._mask_qimage_cache.move_to_end(cache_key)
                l1_res = self._mask_qimage_cache[cache_key]
            else:
                chunk_t = self._mask_chunk_t.get(cam_str, 64)
                chunk_idx = v_idx // chunk_t
                chunk_key = (cam_str, chunk_idx)
                if chunk_key in self._mask_chunk_cache:
                    self._mask_chunk_cache.move_to_end(chunk_key)
                    chunk_arr = self._mask_chunk_cache[chunk_key]
                    chunk_hit = True
                else:
                    chunk_arr = None
                    chunk_hit = False

        if l1_res is not None:
            self._schedule_lookahead(cam_str, v_idx)
            return l1_res

        # 2. L2 cache: decoded chunk array hit -> build zero-copy QImage in ~0.006 ms
        if chunk_hit:
            chunk_start = chunk_idx * chunk_t
            entry = self._build_qimage_entry(cam_str, v_idx, chunk_arr, chunk_start)
            if entry is not None:
                with self._cache_lock:
                    self._mask_qimage_cache[cache_key] = entry
                    self._mask_qimage_cache.move_to_end(cache_key)
                    while len(self._mask_qimage_cache) > self._max_qimage_cache_size:
                        self._mask_qimage_cache.popitem(last=False)
            self._schedule_lookahead(cam_str, v_idx)
            return entry

        # 3. Cache miss
        if not blocking:
            self._enqueue_chunk_prefetch(cam_str, chunk_idx, priority=0)
            self._schedule_lookahead(cam_str, v_idx)
            return None

        res = self._load_mask_chunk(cam_str, v_idx)
        self._schedule_lookahead(cam_str, v_idx)
        return res

    def query_anomalies(
        self,
        cam_id: Optional[str] = None,
        reasons: Optional[List[str]] = None,
        min_reid_sim: Optional[float] = None,
        min_reid_margin: Optional[float] = None,
        min_target_prob: Optional[float] = None,
        max_gap_frames: int = 3,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Scan loaded pipeline overlay metadata and group contiguous anomalous frames into intervals.

        Supported reason filters:
            - `missing_target`: `subj_present` is False
            - `low_reid_sim`: `subj_present` is True and `reid_cosine_sim < min_reid_sim` (default 0.65)
            - `low_reid_margin`: `subj_present` is True and `reid_margin < min_reid_margin` (default 0.05)
            - `low_target_prob`: `subj_present` is True and `target_prob < min_target_prob` (default 0.5)
            - `track_switch`: target `track_id` changed from the previous valid frame for the same camera
            - `multi_detection`: 2 or more raw detections present in the frame
        """
        allowed_reasons = set(reasons) if reasons else {
            'missing_target',
            'low_reid_sim',
            'low_reid_margin',
            'low_target_prob',
            'track_switch',
        }
        sim_thr = 0.65 if min_reid_sim is None else float(min_reid_sim)
        margin_thr = 0.05 if min_reid_margin is None else float(min_reid_margin)
        prob_thr = 0.50 if min_target_prob is None else float(min_target_prob)
        gap = max(1, int(max_gap_frames))

        target_cams = (
            [self._normalize_cam_id(cam_id)]
            if cam_id is not None
            else sorted(self._cam_frames.keys())
        )
        if not target_cams and self._frame_data:
            target_cams = sorted({k[0] for k in self._frame_data.keys()})

        intervals: List[Dict[str, Any]] = []

        for cam in target_cams:
            if cam in self._cam_frames:
                frame_ids = [int(x) for x in self._cam_frames[cam]]
            else:
                frame_ids = sorted(fid for c, fid in self._frame_data.keys() if c == cam)

            prev_valid_track: Optional[int] = None
            active_runs: Dict[str, Dict[str, Any]] = {}

            def _flush_run(reason_key: str):
                run = active_runs.pop(reason_key, None)
                if run is not None:
                    intervals.append(run)

            for fid in frame_ids:
                entry = self._frame_data.get((cam, fid))
                if entry is None:
                    continue

                triggered: Dict[str, float] = {}
                if 'missing_target' in allowed_reasons and not entry.subj_present:
                    triggered['missing_target'] = 1.0

                if entry.subj_present:
                    if 'low_reid_sim' in allowed_reasons and entry.reid_cosine_sim < sim_thr:
                        triggered['low_reid_sim'] = float(sim_thr - entry.reid_cosine_sim)
                    if (
                        'low_reid_margin' in allowed_reasons
                        and (entry.all_detections is not None or min_reid_margin is not None)
                        and entry.reid_margin < margin_thr
                    ):
                        triggered['low_reid_margin'] = float(margin_thr - entry.reid_margin)
                    if (
                        'low_target_prob' in allowed_reasons
                        and (entry.all_detections is not None or min_target_prob is not None)
                        and entry.target_prob < prob_thr
                    ):
                        triggered['low_target_prob'] = float(prob_thr - entry.target_prob)
                    if (
                        'track_switch' in allowed_reasons
                        and entry.track_id >= 0
                        and prev_valid_track is not None
                        and entry.track_id != prev_valid_track
                    ):
                        triggered['track_switch'] = 1.0
                    if entry.track_id >= 0:
                        prev_valid_track = entry.track_id

                if (
                    'multi_detection' in allowed_reasons
                    and entry.all_detections is not None
                    and len(entry.all_detections) >= 2
                ):
                    triggered['multi_detection'] = float(len(entry.all_detections))

                # Close expired runs
                for reason_key in list(active_runs.keys()):
                    if reason_key not in triggered and (fid - active_runs[reason_key]['end_frame']) > gap:
                        _flush_run(reason_key)

                # Update or start runs
                for reason_key, severity in triggered.items():
                    run = active_runs.get(reason_key)
                    if run is not None and (fid - run['end_frame']) <= gap:
                        run['end_frame'] = fid
                        run['end_t_mid_sec'] = float(entry.t_mid_sec)
                        run['num_frames'] += 1
                        if severity > run['peak_severity']:
                            run['peak_severity'] = float(severity)
                            run['peak_frame'] = fid
                            run['peak_t_mid_sec'] = float(entry.t_mid_sec)
                            run['peak_metrics'] = {
                                'reid_cosine_sim': float(entry.reid_cosine_sim),
                                'reid_margin': float(entry.reid_margin),
                                'target_prob': float(entry.target_prob),
                                'track_id': int(entry.track_id),
                                'assoc_state': int(entry.assoc_state),
                                'num_detections': len(entry.all_detections) if entry.all_detections else 0,
                            }
                    else:
                        if run is not None:
                            _flush_run(reason_key)
                        active_runs[reason_key] = {
                            'cam_id': cam,
                            'reason': reason_key,
                            'start_frame': fid,
                            'end_frame': fid,
                            'peak_frame': fid,
                            'start_t_mid_sec': float(entry.t_mid_sec),
                            'end_t_mid_sec': float(entry.t_mid_sec),
                            'peak_t_mid_sec': float(entry.t_mid_sec),
                            'num_frames': 1,
                            'peak_severity': float(severity),
                            'peak_metrics': {
                                'reid_cosine_sim': float(entry.reid_cosine_sim),
                                'reid_margin': float(entry.reid_margin),
                                'target_prob': float(entry.target_prob),
                                'track_id': int(entry.track_id),
                                'assoc_state': int(entry.assoc_state),
                                'num_detections': len(entry.all_detections) if entry.all_detections else 0,
                            },
                        }

            for reason_key in list(active_runs.keys()):
                _flush_run(reason_key)

        intervals.sort(key=lambda item: (item['start_frame'], item['cam_id'], item['reason']))
        if limit is not None and limit > 0:
            return intervals[: int(limit)]
        return intervals

    def stop(self):
        """Stop all background prefetch worker threads cleanly."""
        self._prefetch_running = False
        self._mask_ready_callback = None
        for i in range(len(self._prefetch_threads)):
            try:
                self._prefetch_queue.put_nowait((-1, i, '', -1))
            except Exception:
                pass
        for t in self._prefetch_threads:
            if t.is_alive():
                t.join(timeout=0.5)

