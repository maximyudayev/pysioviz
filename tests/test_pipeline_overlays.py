"""Unit tests for PysioViz pipeline computer vision overlays."""

import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtGui, QtWidgets

from pysioviz.qt.pipeline_overlays import (
    DEFAULT_CAMERA_IDS,
    FrameOverlayData,
    PipelineOverlayManager,
)
from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.widgets.video_grid_dock import CameraViewportWidget, VideoCanvasWidget, VideoGridDock


class TestPipelineOverlays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def test_pipeline_overlay_manager_discovery(self):
        workspace_data = Path('c:/Users/maxim/Documents/Code/Frameworks/hermes-gait-analysis/data')
        if not workspace_data.exists():
            self.skipTest('hermes-gait-analysis data folder not found on disk.')

        mgr = PipelineOverlayManager.discover(workspace_data)
        self.assertIsNotNone(mgr)
        self.assertGreater(len(mgr._frame_data), 0)

        # Query a frame where the subject is present for the first camera
        cam_id = str(DEFAULT_CAMERA_IDS[0])
        sample_entry = next(
            (e for e in mgr._frame_data.values() if e.cam_id == cam_id and e.subj_present),
            None,
        )
        self.assertIsNotNone(sample_entry)
        data = mgr.get_overlay_data(cam_id, sample_entry.frame_idx)
        self.assertIsNotNone(data)
        self.assertIsInstance(data, FrameOverlayData)
        self.assertEqual(data.cam_id, cam_id)
        self.assertTrue(data.subj_present)
        self.assertIsNotNone(data.bbox_xyxy)
        self.assertEqual(len(data.bbox_xyxy), 4)
        self.assertIsNotNone(data.keypoints_2d)

        # Test mask and bounds retrieval (fast Format_Indexed8 path)
        mask_info = mgr.get_mask_and_bounds(cam_id, data.v_idx)
        self.assertIsNotNone(mask_info)
        qimg, xmin, ymin, side = mask_info
        self.assertIsInstance(qimg, QtGui.QImage)
        self.assertEqual(qimg.width(), 1024)
        self.assertEqual(qimg.height(), 1024)
        self.assertGreater(side, 0)

        # Clean shutdown of background prefetch worker
        mgr.stop()

    def test_video_canvas_overlay_rendering(self):
        canvas = VideoCanvasWidget()
        canvas.resize(640, 360)

        # Mock video frame
        frame_img = QtGui.QImage(1920, 1080, QtGui.QImage.Format.Format_RGB888)
        frame_img.fill(QtGui.QColor(25, 25, 30))
        canvas.set_pixmap(QtGui.QPixmap.fromImage(frame_img))

        # Mock overlay
        overlay = FrameOverlayData(
            cam_id='40478064',
            frame_idx=100,
            t_mid_sec=10.0,
            subj_present=True,
            reid_cosine_sim=0.98,
            bbox_xyxy=(500.0, 200.0, 900.0, 800.0),
            v_idx=0,
            keypoints_2d=np.array([[700.0, 300.0], [700.0, 500.0]], dtype=np.float32),
            keypoint_confs=np.array([0.95, 0.90], dtype=np.float32),
        )

        # Mock mask
        mask_img = QtGui.QImage(1024, 1024, QtGui.QImage.Format.Format_RGBA8888)
        mask_img.fill(QtGui.QColor(0, 245, 160, 90))
        mask_info = (mask_img, 450.0, 150.0, 700.0)

        canvas.set_overlay(overlay, mask_info)

        # Render to target pixmap
        target = QtGui.QPixmap(640, 360)
        canvas.render(target)
        self.assertFalse(target.isNull())

        # Toggle options
        canvas.set_overlay_visibility(show_bbox=False, show_mask=False, show_pose=False, show_reid_label=False, show_detections=False)
        canvas.render(target)
        self.assertFalse(target.isNull())

    def test_raw_detections_parquet_and_toggle(self):
        det_parquet = Path(r'C:\Users\maxim\Documents\Code\Frameworks\hermes-gait-analysis\data\01_ingestion\detections.parquet')
        if det_parquet.exists():
            mgr = PipelineOverlayManager(detections_parquet_path=det_parquet)
            try:
                multi_entry = next(
                    (
                        entry
                        for entry in mgr._frame_data.values()
                        if entry.all_detections and len(entry.all_detections) >= 2
                    ),
                    None,
                )
                self.assertIsNotNone(multi_entry)
                data = mgr.get_overlay_data(multi_entry.cam_id, multi_entry.frame_idx)
                self.assertIsNotNone(data)
                self.assertIsNotNone(data.all_detections)
                self.assertGreaterEqual(len(data.all_detections), 2)
            finally:
                mgr.stop()

        canvas = VideoCanvasWidget()
        canvas.resize(640, 360)
        frame_img = QtGui.QImage(1920, 1080, QtGui.QImage.Format.Format_RGB888)
        frame_img.fill(QtGui.QColor(25, 25, 30))
        canvas.set_pixmap(QtGui.QPixmap.fromImage(frame_img))

        overlay = FrameOverlayData(
            cam_id='40478064',
            frame_idx=2262,
            t_mid_sec=75.4,
            subj_present=False,
            reid_cosine_sim=0.0,
            all_detections=[
                {'bbox_xyxy': (100.0, 100.0, 300.0, 400.0), 'det_score': 0.77, 'is_target': False},
                {'bbox_xyxy': (400.0, 150.0, 550.0, 350.0), 'det_score': 0.25, 'is_target': False},
            ],
        )
        canvas.set_overlay(overlay)

        target_on = QtGui.QPixmap(640, 360)
        canvas.render(target_on)
        self.assertTrue(canvas.show_detections)

        canvas.set_overlay_visibility(show_detections=False)
        self.assertFalse(canvas.show_detections)
        target_off = QtGui.QPixmap(640, 360)
        canvas.render(target_off)

        self.assertNotEqual(target_on.toImage(), target_off.toImage())

    def _create_synthetic_zarr_v3_masks(self, root_dir: Path, cam_id: str = '40478064', n_frames: int = 70):
        """Create a Zarr v3 mask store with 64-frame chunks and a partial trailing chunk."""
        zarr_path = root_dir / 'masks_and_kp2d.zarr'
        root = zarr.open_group(store=str(zarr_path), mode='w', zarr_format=3)
        fg_grp = root.create_group('fg_masks')
        aff_grp = root.create_group('affine_c2i')

        masks = np.zeros((n_frames, 64, 64), dtype=np.bool_)
        for i in range(n_frames):
            r = i % 32
            masks[i, r : r + 8, r : r + 8] = True

        fg_grp.create_array(f'cam_{cam_id}', data=masks, chunks=(64, 64, 64))
        affines = np.zeros((n_frames, 2, 3), dtype=np.float32)
        affines[:, 0, 0] = 2.0
        affines[:, 1, 1] = 2.0
        affines[:, 0, 2] = 100.0
        affines[:, 1, 2] = 50.0
        aff_grp.create_array(f'cam_{cam_id}', data=affines, chunks=(64, 2, 3))
        return zarr_path, masks

    def test_direct_zarr_v3_reader_and_nonblocking_async_delivery(self):
        cam_id = '40478064'
        with tempfile.TemporaryDirectory() as tmpdir:
            zarr_path, expected_masks = self._create_synthetic_zarr_v3_masks(Path(tmpdir), cam_id=cam_id, n_frames=70)
            mgr = PipelineOverlayManager(zarr_path=zarr_path, num_prefetch_workers=2)
            try:
                # Direct fast-path reader must be active for Zarr v3 LocalStore
                self.assertIn(cam_id, mgr._direct_mask_readers)
                self.assertEqual(mgr._mask_chunk_t[cam_id], 64)

                # Verify full chunk (v_idx=5) and partial trailing chunk (v_idx=69) exact pixel match
                for v_idx in (5, 69):
                    info = mgr.get_mask_and_bounds(cam_id, v_idx, blocking=True)
                    self.assertIsNotNone(info)
                    qimg, xmin, ymin, side = info
                    self.assertEqual((qimg.width(), qimg.height()), (64, 64))
                    self.assertAlmostEqual(xmin, 100.0)
                    self.assertAlmostEqual(ymin, 50.0)
                    self.assertAlmostEqual(side, 128.0)
                    # Check pixel inside vs outside the expected True square
                    r = v_idx % 32
                    self.assertEqual(qimg.pixelIndex(r + 2, r + 2), 1)
                    self.assertEqual(qimg.pixelIndex(63, 63), 0)

                # Clear caches and verify non-blocking miss + async callback delivery
                with mgr._cache_lock:
                    mgr._mask_chunk_cache.clear()
                    mgr._mask_qimage_cache.clear()

                ready_evt = threading.Event()
                received = []

                def on_ready(c_str: str, c_start: int, c_end: int):
                    received.append((c_str, c_start, c_end))
                    if c_str == cam_id and c_start <= 68 < c_end:
                        ready_evt.set()

                mgr.set_mask_ready_callback(on_ready)
                t0 = time.perf_counter()
                miss = mgr.get_mask_and_bounds(cam_id, 68, blocking=False)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertIsNone(miss)
                self.assertLess(elapsed_ms, 50.0)

                self.assertTrue(ready_evt.wait(timeout=2.0))
                hit = mgr.get_mask_and_bounds(cam_id, 68, blocking=False)
                self.assertIsNotNone(hit)
                self.assertEqual(hit[0].pixelIndex(68 % 32 + 1, 68 % 32 + 1), 1)

                # Repeat query hits L1 QImage cache cleanly without lock re-entrancy deadlock
                l1_hit = mgr.get_mask_and_bounds(cam_id, 68, blocking=False)
                self.assertIsNotNone(l1_hit)
                self.assertIs(l1_hit[0], hit[0])
            finally:
                mgr.stop()

    def test_video_grid_dock_async_mask_delivery(self):
        cam_id = '40478064'
        with tempfile.TemporaryDirectory() as tmpdir:
            zarr_path, _ = self._create_synthetic_zarr_v3_masks(Path(tmpdir), cam_id=cam_id, n_frames=70)
            mgr = PipelineOverlayManager(zarr_path=zarr_path, num_prefetch_workers=2)
            # Register one synthetic frame entry pointing to trailing chunk (v_idx=68)
            mgr._frame_data[(cam_id, 68)] = FrameOverlayData(
                cam_id=cam_id,
                frame_idx=68,
                t_mid_sec=2.0,
                subj_present=True,
                reid_cosine_sim=0.95,
                bbox_xyxy=(100.0, 50.0, 228.0, 178.0),
                v_idx=68,
            )
            mgr._cam_frames[cam_id] = np.array([68], dtype=np.int64)
            with mgr._cache_lock:
                mgr._mask_chunk_cache.clear()
                mgr._mask_qimage_cache.clear()

            engine = PlaybackEngine(0.0, 10.0)
            dock = VideoGridDock(engine)
            try:
                vp = CameraViewportWidget(cam_id, 'Cam Test', dock)
                dock._register_viewport(cam_id, vp, 0, 0)
                dock.set_overlay_manager(mgr)

                frame_img = QtGui.QImage(320, 180, QtGui.QImage.Format.Format_RGB888)
                frame_img.fill(QtGui.QColor(10, 10, 10))
                dock._on_frame_ready(cam_id, 68, 2.0, frame_img)

                # Wait for queued mask_chunk_ready signal to populate viewport canvas mask
                deadline = time.perf_counter() + 2.0
                while vp.canvas._mask_info is None and time.perf_counter() < deadline:
                    QtWidgets.QApplication.processEvents()
                    time.sleep(0.01)

                self.assertIsNotNone(vp.canvas._mask_info)
                self.assertEqual(vp.canvas._mask_info[0].width(), 64)
            finally:
                dock.stop_all()
                dock.close()

    def test_discovery_matches_hermes_data_folder_structure(self):
        cam_id = '40478064'
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            data_root = repo_root / 'data'
            raw_dir = data_root / '00_raw_input'
            ing_dir = data_root / '01_ingestion'
            lm_dir = data_root / '04_landmarks'
            telem_dir = data_root / '08_gui_telemetry'
            for d in (raw_dir, ing_dir, lm_dir, telem_dir):
                d.mkdir(parents=True, exist_ok=True)

            # 01_ingestion/frame_index.parquet
            tbl = pa.table(
                {
                    'cam_id': [cam_id],
                    'frame_idx': [10],
                    't_mid_sec': [0.5],
                    'subj_present': [True],
                    'reid_cosine_sim': [0.91],
                    'bbox_xyxy': [[10.0, 20.0, 110.0, 220.0]],
                }
            )
            pq.write_table(tbl, str(ing_dir / 'frame_index.parquet'))

            # 01_ingestion/masks_and_kp2d.zarr
            zarr_path, _ = self._create_synthetic_zarr_v3_masks(ing_dir, cam_id=cam_id, n_frames=1)
            self.assertTrue(zarr_path.exists())

            # 04_landmarks/dense_observations.zarr
            dense_root = zarr.open_group(store=str(lm_dir / 'dense_observations.zarr'), mode='w', zarr_format=3)
            kp_grp = dense_root.create_group('kp2d_full')
            conf_grp = dense_root.create_group('kp2d_conf')
            kp_grp.create_array(f'cam_{cam_id}', data=np.array([[[100.0, 200.0], [120.0, 240.0]]], dtype=np.float32))
            conf_grp.create_array(f'cam_{cam_id}', data=np.array([[0.95, 0.90]], dtype=np.float32))

            # 08_gui_telemetry/reprojection_overlays_{c}.json
            telem_payload = {
                'cam_id': int(cam_id),
                'frames': [
                    {
                        'frame_idx': 10,
                        't_mid_sec': 0.5,
                        'bone_polylines_uv': [[[11.0, 22.0], [33.0, 44.0]]],
                    }
                ],
            }
            (telem_dir / f'reprojection_overlays_{cam_id}.json').write_text(
                json.dumps(telem_payload), encoding='utf-8'
            )

            for search_root in (data_root, raw_dir, repo_root):
                mgr = PipelineOverlayManager.discover(search_root)
                self.assertIsNotNone(mgr, f'Failed to discover overlays from {search_root}')
                try:
                    self.assertEqual(mgr.parquet_path, (ing_dir / 'frame_index.parquet').resolve())
                    self.assertEqual(mgr.zarr_path, (ing_dir / 'masks_and_kp2d.zarr').resolve())
                    self.assertEqual(mgr.dense_zarr_path, (lm_dir / 'dense_observations.zarr').resolve())
                    self.assertEqual(mgr.telemetry_dir, telem_dir.resolve())

                    ov = mgr.get_overlay_data(cam_id, 10)
                    self.assertIsNotNone(ov)
                    self.assertEqual(ov.bone_polylines, [[(11.0, 22.0), (33.0, 44.0)]])
                    self.assertIn(cam_id, mgr._dense_kps)
                finally:
                    mgr.stop()


if __name__ == '__main__':
    unittest.main()
