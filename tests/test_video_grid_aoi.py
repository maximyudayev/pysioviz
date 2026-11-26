"""Unit tests for synchronized 4-view AOI bounding boxes and Zarr v3 export in VideoGridDock."""

import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import zarr

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from pysioviz.qt.pipeline_overlays import FrameOverlayData
from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.widgets.egocentric_video_dock import EgocentricVideoDock
from pysioviz.qt.widgets.video_grid_dock import CameraViewportWidget, VideoCanvasWidget, VideoGridDock


class TestVideoGridAOI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def _make_grid_with_4_cameras(self) -> tuple[VideoGridDock, list[CameraViewportWidget]]:
        engine = PlaybackEngine()
        dock = VideoGridDock(engine)
        dock.resize(800, 600)

        cam_ids = ['40478064', '40549960', '40549975', '40549976']
        coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
        viewports: list[CameraViewportWidget] = []

        for cam_id, (r, c) in zip(cam_ids, coords):
            vp = CameraViewportWidget(cam_id, f'Cam {cam_id}', dock)
            vp.canvas.orig_video_width = 1920.0
            vp.canvas.orig_video_height = 1080.0
            img = QtGui.QImage(640, 360, QtGui.QImage.Format.Format_RGB888)
            img.fill(QtGui.QColor(20, 20, 28))
            vp.set_frame(frame_id=100 + r * 2 + c, toa_s=10.0, image=img)
            dock._register_viewport(cam_id, vp, row=r, col=c)
            viewports.append(vp)

        dock.show()
        self.app.processEvents()
        for vp in viewports:
            self.assertGreaterEqual(vp.canvas.y(), vp.top_bar.height())
            self.assertFalse(vp.top_bar.geometry().intersects(vp.canvas.geometry()))
        return dock, viewports

    def _video_to_canvas_point(self, canvas: VideoCanvasWidget, vx: float, vy: float) -> QtCore.QPoint:
        transform = canvas._get_image_transform()
        self.assertIsNotNone(transform)
        x, y, _, _, _, _, sx, sy = transform
        return QtCore.QPoint(round(x + vx * sx), round(y + vy * sy))

    def test_double_click_toggles_all_four_boxes_without_buffering(self):
        dock, viewports = self._make_grid_with_4_cameras()
        try:
            self.assertFalse(dock._roi_active)
            self.assertFalse(dock.add_aoi_btn.isEnabled())
            for vp in viewports:
                self.assertFalse(vp.canvas.is_roi_visible())
                self.assertIsNone(vp.canvas.get_roi_bbox())

            # Double-click camera 2 (index 1) -> all 4 views show a pink box
            QtTest.QTest.mouseDClick(viewports[1].canvas, QtCore.Qt.MouseButton.LeftButton)
            self.app.processEvents()

            self.assertTrue(dock._roi_active)
            self.assertTrue(dock.add_aoi_btn.isEnabled())
            for vp in viewports:
                self.assertTrue(vp.canvas.is_roi_visible())
                self.assertIsNotNone(vp.canvas.get_roi_bbox())

            # Render check with pink ROI visible
            target = QtGui.QPixmap(viewports[0].canvas.size())
            viewports[0].canvas.render(target)
            self.assertFalse(target.isNull())

            # Double-click camera 4 (index 3) -> all 4 boxes disappear without adding to buffers
            QtTest.QTest.mouseDClick(viewports[3].canvas, QtCore.Qt.MouseButton.LeftButton)
            self.app.processEvents()

            self.assertFalse(dock._roi_active)
            self.assertFalse(dock.add_aoi_btn.isEnabled())
            self.assertEqual(dock.added_aoi_count, 0)
            self.assertEqual(dock.aoi_index_input.text(), '0')
            self.assertFalse(dock.aoi_index_input.isEnabled())
            self.assertEqual(dock.aoi_count_label.text(), '/ 0')
            for vp in viewports:
                self.assertFalse(vp.canvas.is_roi_visible())
                self.assertIsNone(vp.canvas.get_roi_bbox())
        finally:
            dock.close()

    def test_edge_crop_and_drag_move(self):
        dock, viewports = self._make_grid_with_4_cameras()
        try:
            dock.set_roi_active(True)
            canvas = viewports[0].canvas
            self.app.processEvents()

            initial = canvas.get_roi_bbox()
            self.assertIsNotNone(initial)
            x1, y1, x2, y2 = initial

            # Drag left edge inward by +100 video pixels
            start_pt = self._video_to_canvas_point(canvas, x1, 0.5 * (y1 + y2))
            end_pt = self._video_to_canvas_point(canvas, x1 + 100.0, 0.5 * (y1 + y2))
            QtTest.QTest.mousePress(canvas, QtCore.Qt.MouseButton.LeftButton, pos=start_pt)
            QtTest.QTest.mouseMove(canvas, pos=end_pt)
            QtTest.QTest.mouseRelease(canvas, QtCore.Qt.MouseButton.LeftButton, pos=end_pt)
            self.app.processEvents()

            cropped = canvas.get_roi_bbox()
            self.assertIsNotNone(cropped)
            self.assertGreater(cropped[0], x1 + 50.0)
            self.assertAlmostEqual(cropped[1], y1, delta=5.0)
            self.assertAlmostEqual(cropped[2], x2, delta=5.0)
            self.assertAlmostEqual(cropped[3], y2, delta=5.0)

            # Drag interior of box to move it over the scene while preserving size
            cx = 0.5 * (cropped[0] + cropped[2])
            cy = 0.5 * (cropped[1] + cropped[3])
            w_before = cropped[2] - cropped[0]
            h_before = cropped[3] - cropped[1]

            move_start = self._video_to_canvas_point(canvas, cx, cy)
            move_end = self._video_to_canvas_point(canvas, cx + 120.0, cy - 60.0)
            QtTest.QTest.mousePress(canvas, QtCore.Qt.MouseButton.LeftButton, pos=move_start)
            QtTest.QTest.mouseMove(canvas, pos=move_end)
            QtTest.QTest.mouseRelease(canvas, QtCore.Qt.MouseButton.LeftButton, pos=move_end)
            self.app.processEvents()

            moved = canvas.get_roi_bbox()
            self.assertIsNotNone(moved)
            self.assertAlmostEqual(moved[2] - moved[0], w_before, delta=5.0)
            self.assertAlmostEqual(moved[3] - moved[1], h_before, delta=5.0)
            self.assertGreater(moved[0], cropped[0] + 60.0)
            self.assertLess(moved[1], cropped[1] - 20.0)
        finally:
            dock.close()

    def test_add_staging_buffers_and_export_zarr_v3(self):
        dock, viewports = self._make_grid_with_4_cameras()
        try:
            dock.set_roi_active(True)

            # Timestep 1
            custom_boxes_t1 = [
                (100.0, 120.0, 500.0, 720.0),
                (200.0, 140.0, 620.0, 800.0),
                (300.0, 160.0, 700.0, 840.0),
                (400.0, 180.0, 820.0, 900.0),
            ]
            for vp, box in zip(viewports, custom_boxes_t1):
                vp.canvas.set_roi_bbox(box)

            dock.add_aoi_btn.click()
            self.assertEqual(dock.added_aoi_count, 1)
            self.assertTrue(dock.aoi_index_input.isEnabled())
            self.assertEqual(dock.aoi_index_input.text(), '1')
            self.assertEqual(dock.aoi_count_label.text(), '/ 1')
            self.assertTrue(dock.export_aoi_btn.isEnabled())

            # Timestep 2: advance frames and adjust boxes
            img = QtGui.QImage(640, 360, QtGui.QImage.Format.Format_RGB888)
            img.fill(QtGui.QColor(30, 30, 38))
            for idx, vp in enumerate(viewports):
                vp.set_frame(frame_id=200 + idx * 3, toa_s=12.5, image=img)
                vp.canvas.set_roi_bbox((150.0 + idx * 10, 150.0, 550.0 + idx * 10, 750.0))

            dock.add_aoi_btn.click()
            self.assertEqual(dock.added_aoi_count, 2)
            self.assertEqual(dock.aoi_index_input.text(), '2')
            self.assertEqual(dock.aoi_count_label.text(), '/ 2')

            # Verify numpy staging buffers
            for idx, vp in enumerate(viewports):
                cam_id = vp.camera_id
                self.assertEqual(dock._bbox_buffers[cam_id].shape, (2, 4))
                self.assertEqual(dock._bbox_buffers[cam_id].dtype, np.float32)
                self.assertEqual(dock._frame_idx_buffers[cam_id].shape, (2,))
                self.assertEqual(dock._frame_idx_buffers[cam_id].dtype, np.int64)
                np.testing.assert_allclose(dock._bbox_buffers[cam_id][0], custom_boxes_t1[idx], atol=1e-4)
                self.assertEqual(dock._frame_idx_buffers[cam_id][1], 200 + idx * 3)

            # Export to Zarr v3
            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / 'aoi_export.zarr'
                exported = dock.export_aoi_zarr(out_path)
                self.assertTrue(exported.exists())
                self.assertTrue((exported / 'zarr.json').exists())

                root = zarr.open_group(store=str(exported), mode='r')
                self.assertEqual(root.metadata.zarr_format, 3)
                self.assertEqual(root.attrs['num_frames'], 2)
                self.assertEqual(root.attrs['bbox_format'], 'xyxy')
                self.assertEqual(root.attrs['camera_ids'], [vp.camera_id for vp in viewports])

                for idx, vp in enumerate(viewports):
                    cam_key = f'cam_{vp.camera_id}'
                    b_ds = root['bboxes'][cam_key]
                    f_ds = root['frame_ids'][cam_key]
                    self.assertEqual(b_ds.metadata.zarr_format, 3)
                    self.assertEqual(f_ds.metadata.zarr_format, 3)
                    np.testing.assert_allclose(b_ds[:], dock._bbox_buffers[vp.camera_id], atol=1e-4)
                    np.testing.assert_array_equal(f_ds[:], dock._frame_idx_buffers[vp.camera_id])

            # Double-clicking again hides without adding
            QtTest.QTest.mouseDClick(viewports[0].canvas, QtCore.Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertFalse(dock._roi_active)
            self.assertEqual(dock.added_aoi_count, 2)
        finally:
            dock.close()

    def test_load_extend_and_prev_next_navigation(self):
        dock, viewports = self._make_grid_with_4_cameras()
        try:
            dock.playback_engine.set_range(0.0, 100.0, 10.0)
            # Attach lightweight stub workers with `toas` arrays so frame_id -> toa_s resolves
            class _StubWorker:
                def __init__(self, toas: np.ndarray):
                    self.toas = toas

                def get_frame_for_toa(self, toa_s: float) -> int:
                    return int(np.argmin(np.abs(self.toas - toa_s)))

                def request_frame(self, frame_id: int, toa_s: float):
                    pass

                def stop(self):
                    pass

            toas = np.linspace(0.0, 100.0, 1001, dtype=np.float64)  # 0.1s per frame
            for vp in viewports:
                dock._workers[vp.camera_id] = _StubWorker(toas)

            img = QtGui.QImage(640, 360, QtGui.QImage.Format.Format_RGB888)
            img.fill(QtGui.QColor(20, 20, 28))

            with tempfile.TemporaryDirectory() as tmpdir:
                zarr_path = Path(tmpdir) / 'existing_aoi.zarr'

                # Create and export an initial 2-entry Zarr collection (at frames 100 -> 10.0s, 250 -> 25.0s)
                dock.set_roi_active(True)
                for idx, vp in enumerate(viewports):
                    vp.set_frame(frame_id=100, toa_s=10.0, image=img)
                    vp.canvas.set_roi_bbox((100.0 + idx * 10, 100.0, 400.0, 500.0))
                dock.add_aoi_btn.click()

                dock.playback_engine.set_time(25.0)
                for idx, vp in enumerate(viewports):
                    vp.set_frame(frame_id=250, toa_s=25.0, image=img)
                    vp.canvas.set_roi_bbox((200.0 + idx * 10, 150.0, 600.0, 650.0))
                dock.add_aoi_btn.click()

                dock.export_aoi_zarr(zarr_path)
                dock.clear_aoi_btn.click()
                self.assertEqual(dock.added_aoi_count, 0)
                self.assertFalse(dock.prev_aoi_btn.isEnabled())
                self.assertFalse(dock.next_aoi_btn.isEnabled())

                # Load existing .zarr collection into a fresh state
                emitted_times: list[float] = []
                dock.playback_engine.time_changed.connect(emitted_times.append)

                n_loaded = dock.load_aoi_zarr(zarr_path)
                self.assertEqual(n_loaded, 2)
                self.assertEqual(dock.added_aoi_count, 2)
                self.assertEqual(dock._current_aoi_idx, 0)
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 10.0, places=4)
                self.assertFalse(dock.prev_aoi_btn.isEnabled())
                self.assertTrue(dock.next_aoi_btn.isEnabled())

                # Extend with a 3rd entry at t=40.0s (frame 400)
                dock.playback_engine.set_time(40.0)
                for idx, vp in enumerate(viewports):
                    vp.set_frame(frame_id=400, toa_s=40.0, image=img)
                    vp.canvas.set_roi_bbox((300.0 + idx * 10, 200.0, 750.0, 800.0))
                dock.add_aoi_btn.click()
                self.assertEqual(dock.added_aoi_count, 3)
                self.assertEqual(dock._current_aoi_idx, 2)
                self.assertTrue(dock.prev_aoi_btn.isEnabled())
                self.assertFalse(dock.next_aoi_btn.isEnabled())

                # Navigate Previous -> index 1 (t=25.0s)
                dock.prev_aoi_btn.click()
                self.assertEqual(dock._current_aoi_idx, 1)
                self.assertEqual(dock.aoi_index_input.text(), '2')
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 25.0, places=4)
                self.assertAlmostEqual(viewports[0].canvas.get_roi_bbox()[0], 200.0, places=2)
                self.assertTrue(dock.prev_aoi_btn.isEnabled())
                self.assertTrue(dock.next_aoi_btn.isEnabled())

                # Navigate Previous -> index 0 (t=10.0s)
                dock.prev_aoi_btn.click()
                self.assertEqual(dock._current_aoi_idx, 0)
                self.assertEqual(dock.aoi_index_input.text(), '1')
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 10.0, places=4)
                self.assertAlmostEqual(viewports[0].canvas.get_roi_bbox()[0], 100.0, places=2)
                self.assertFalse(dock.prev_aoi_btn.isEnabled())

                # Navigate Next -> index 1 (t=25.0s), Next -> index 2 (t=40.0s)
                dock.next_aoi_btn.click()
                self.assertEqual(dock._current_aoi_idx, 1)
                self.assertEqual(dock.aoi_index_input.text(), '2')
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 25.0, places=4)
                dock.next_aoi_btn.click()
                self.assertEqual(dock._current_aoi_idx, 2)
                self.assertEqual(dock.aoi_index_input.text(), '3')
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 40.0, places=4)
                self.assertAlmostEqual(viewports[0].canvas.get_roi_bbox()[0], 300.0, places=2)
                self.assertIn(25.0, emitted_times)
                self.assertIn(10.0, emitted_times)

                # Direct navigation via editable counter field: jump to 1 (index 0, t=10.0s)
                dock.aoi_index_input.setText('1')
                dock.aoi_index_input.returnPressed.emit()
                self.assertEqual(dock._current_aoi_idx, 0)
                self.assertEqual(dock.aoi_index_input.text(), '1')
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 10.0, places=4)
                self.assertAlmostEqual(viewports[0].canvas.get_roi_bbox()[0], 100.0, places=2)

                # Direct navigation: jump to 2 (index 1, t=25.0s) via editingFinished
                dock.aoi_index_input.setText('2')
                dock.aoi_index_input.editingFinished.emit()
                self.assertEqual(dock._current_aoi_idx, 1)
                self.assertEqual(dock.aoi_index_input.text(), '2')
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 25.0, places=4)

                # Out-of-range high value clamps to last AOI (3 -> index 2)
                dock.aoi_index_input.setText('99')
                dock.aoi_index_input.returnPressed.emit()
                self.assertEqual(dock._current_aoi_idx, 2)
                self.assertEqual(dock.aoi_index_input.text(), '3')
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 40.0, places=4)

                # Out-of-range low value clamps to first AOI (0 -> index 0)
                dock.aoi_index_input.setText('0')
                dock.aoi_index_input.returnPressed.emit()
                self.assertEqual(dock._current_aoi_idx, 0)
                self.assertEqual(dock.aoi_index_input.text(), '1')
                self.assertAlmostEqual(dock.playback_engine.current_toa_s, 10.0, places=4)

                # Empty input reverts to current AOI index without changing selection
                dock.aoi_index_input.setText('')
                dock.aoi_index_input.returnPressed.emit()
                self.assertEqual(dock._current_aoi_idx, 0)
                self.assertEqual(dock.aoi_index_input.text(), '1')
        finally:
            dock.close()

    def test_sticky_trash_icon_marks_invalid_absent(self):
        dock, viewports = self._make_grid_with_4_cameras()
        try:
            dock.set_roi_active(True)
            canvas0 = viewports[0].canvas

            # Trash icon moves along with the top-right outer corner when resizing
            canvas0.set_roi_bbox((100.0, 150.0, 500.0, 600.0))
            trash_rect_before = canvas0._get_roi_trash_rect()
            self.assertIsNotNone(trash_rect_before)

            canvas0.set_roi_bbox((100.0, 250.0, 900.0, 600.0))
            trash_rect_after = canvas0._get_roi_trash_rect()
            self.assertIsNotNone(trash_rect_after)
            self.assertGreater(trash_rect_after.center().x(), trash_rect_before.center().x())
            self.assertGreater(trash_rect_after.center().y(), trash_rect_before.center().y())

            # Click trash icon on view 0 before Add -> removes only view 0's bbox
            click_pt = trash_rect_after.center().toPoint()
            QtTest.QTest.mouseClick(canvas0, QtCore.Qt.MouseButton.LeftButton, pos=click_pt)
            self.app.processEvents()

            self.assertFalse(canvas0.is_roi_visible())
            self.assertIsNone(canvas0.get_roi_bbox())
            for vp in viewports[1:]:
                self.assertTrue(vp.canvas.is_roi_visible())
                self.assertIsNotNone(vp.canvas.get_roi_bbox())

            # Add entry -> view 0 marked invalid/absent, views 1..3 valid
            dock.add_aoi_btn.click()
            self.assertEqual(dock.added_aoi_count, 1)
            cam0 = viewports[0].camera_id
            self.assertFalse(dock._valid_buffers[cam0][0])
            self.assertEqual(dock._frame_idx_buffers[cam0][0], -1)
            self.assertTrue(np.all(np.isnan(dock._bbox_buffers[cam0][0])))
            for vp in viewports[1:]:
                self.assertTrue(dock._valid_buffers[vp.camera_id][0])
                self.assertGreaterEqual(dock._frame_idx_buffers[vp.camera_id][0], 0)

            # Add a second entry where all 4 are valid, then jump to it and trash view 2 while editing
            dock.set_roi_active(True)
            dock.add_aoi_btn.click()
            self.assertEqual(dock.added_aoi_count, 2)

            dock.jump_to_aoi(1)
            self.assertTrue(viewports[2].canvas.is_roi_visible())
            trash_rect_v2 = viewports[2].canvas._get_roi_trash_rect()
            self.assertIsNotNone(trash_rect_v2)
            QtTest.QTest.mouseClick(
                viewports[2].canvas,
                QtCore.Qt.MouseButton.LeftButton,
                pos=trash_rect_v2.center().toPoint(),
            )
            self.app.processEvents()

            cam2 = viewports[2].camera_id
            self.assertFalse(viewports[2].canvas.is_roi_visible())
            self.assertFalse(dock._valid_buffers[cam2][1])
            self.assertEqual(dock._frame_idx_buffers[cam2][1], -1)
            self.assertTrue(np.all(np.isnan(dock._bbox_buffers[cam2][1])))
            self.assertTrue(dock._valid_buffers[cam0][1])

            # Export and reload -> valid masks and NaN/absent rows preserved
            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / 'partial_aoi.zarr'
                dock.export_aoi_zarr(out_path)
                root = zarr.open_group(store=str(out_path), mode='r')
                np.testing.assert_array_equal(root['valid'][f'cam_{cam0}'][:], [False, True])
                np.testing.assert_array_equal(root['valid'][f'cam_{cam2}'][:], [True, False])

                dock.clear_aoi_btn.click()
                dock.load_aoi_zarr(out_path)
                self.assertEqual(dock.added_aoi_count, 2)
                # At index 0, cam0 is absent and cam1..3 are visible
                self.assertFalse(viewports[0].canvas.is_roi_visible())
                self.assertTrue(viewports[1].canvas.is_roi_visible())
                # Jump to index 1 -> cam0 visible, cam2 hidden
                dock.next_aoi_btn.click()
                self.assertTrue(viewports[0].canvas.is_roi_visible())
                self.assertFalse(viewports[2].canvas.is_roi_visible())
        finally:
            dock.close()

    def test_export_sorts_samples_by_frame_id(self):
        dock, viewports = self._make_grid_with_4_cameras()
        try:
            dock.playback_engine.set_range(0.0, 100.0, 0.0)
            img = QtGui.QImage(640, 360, QtGui.QImage.Format.Format_RGB888)
            img.fill(QtGui.QColor(20, 20, 28))

            # Add entries out of monotonic frame order: 300, 100, 200
            entries = [
                (300, 30.0, 310.0),
                (100, 10.0, 110.0),
                (200, 20.0, 210.0),
            ]
            dock.set_roi_active(True)
            for base_frame, toa_s, x1_base in entries:
                dock.playback_engine.set_time(toa_s)
                for idx, vp in enumerate(viewports):
                    vp.set_frame(frame_id=base_frame + idx, toa_s=toa_s, image=img)
                    vp.canvas.set_roi_bbox((x1_base + idx, 100.0, x1_base + 300.0, 500.0))
                dock.add_aoi_btn.click()

            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / 'sorted_aoi.zarr'
                dock.export_aoi_zarr(out_path)
                root = zarr.open_group(store=str(out_path), mode='r')

                np.testing.assert_allclose(root['toa_s'][:], [10.0, 20.0, 30.0], atol=1e-6)
                for idx, vp in enumerate(viewports):
                    cam_key = f'cam_{vp.camera_id}'
                    np.testing.assert_array_equal(
                        root['frame_ids'][cam_key][:],
                        [100 + idx, 200 + idx, 300 + idx],
                    )
                    np.testing.assert_allclose(
                        root['bboxes'][cam_key][:, 0],
                        [110.0 + idx, 210.0 + idx, 310.0 + idx],
                        atol=1e-4,
                    )
                    np.testing.assert_array_equal(
                        root['valid'][cam_key][:],
                        [True, True, True],
                    )
        finally:
            dock.close()

    def test_egocentric_top_bar_outside_video(self):
        engine = PlaybackEngine()
        dock = EgocentricVideoDock(engine)
        try:
            dock.resize(400, 320)
            dock.show()
            self.app.processEvents()
            self.assertGreaterEqual(dock.ego_canvas.y(), dock.top_bar.height())
            self.assertFalse(dock.top_bar.geometry().intersects(dock.ego_canvas.geometry()))
        finally:
            dock.close()

    def test_expand_camera_fills_grid_preserves_overlays_aoi_and_renders_underneath(self):
        dock, viewports = self._make_grid_with_4_cameras()
        try:
            vp0 = viewports[0]
            vp1 = viewports[1]
            self.assertIsNone(dock.expanded_camera_id)
            for vp in viewports:
                self.assertTrue(vp.expand_btn.isVisible())
                self.assertFalse(vp.is_expanded())

            # Attach overlays and mask to minimized view 0 before expanding
            overlay = FrameOverlayData(
                cam_id=vp0.camera_id,
                frame_idx=100,
                t_mid_sec=10.0,
                subj_present=True,
                bbox_xyxy=(200.0, 120.0, 720.0, 880.0),
                reid_cosine_sim=0.91,
                keypoints_2d=np.array([[450.0, 220.0]] * 17, dtype=np.float32),
                keypoint_confs=np.ones((17,), dtype=np.float32),
                all_detections=[{'bbox_xyxy': (180.0, 100.0, 740.0, 900.0), 'det_score': 0.96}],
            )
            mask_img = QtGui.QImage(32, 32, QtGui.QImage.Format.Format_Indexed8)
            mask_img.setColorTable([QtGui.qRgba(0, 0, 0, 0), QtGui.qRgba(0, 245, 212, 90)])
            mask_img.fill(1)
            mask_info = (mask_img, 200.0, 120.0, 520.0)

            img0 = QtGui.QImage(640, 360, QtGui.QImage.Format.Format_RGB888)
            img0.fill(QtGui.QColor(24, 32, 48))
            vp0.set_frame(frame_id=100, toa_s=10.0, image=img0, overlay_data=overlay, mask_info=mask_info)

            # Activate AOI seed box on minimized view before expanding
            dock.set_roi_active(True)
            initial_roi = (250.0, 180.0, 850.0, 780.0)
            vp0.canvas.set_roi_bbox(initial_roi)
            self.app.processEvents()

            minimized_width = vp0.width()
            minimized_canvas_width = vp0.canvas.width()
            minimized_trash_rect = vp0.canvas._get_roi_trash_rect()
            self.assertIsNotNone(minimized_trash_rect)

            # Click the expand icon on camera 0
            vp0.expand_btn.click()
            self.app.processEvents()

            self.assertEqual(dock.expanded_camera_id, vp0.camera_id)
            self.assertTrue(vp0.is_expanded())
            self.assertTrue(dock._grid_stage.expanded_overlay.isVisible())
            self.assertGreater(vp0.width(), minimized_width * 1.5)
            self.assertGreater(vp0.canvas.width(), minimized_canvas_width * 1.5)
            # Expanded overlay covers the full 2x2 grid stage
            self.assertEqual(dock._grid_stage.expanded_overlay.geometry(), dock._grid_stage.rect())

            # Overlays & mask are still attached and render cleanly in expanded view
            self.assertIs(vp0.canvas._current_overlay, overlay)
            self.assertIs(vp0.canvas._mask_info, mask_info)
            self.assertTrue(vp0.target_badge.isVisible())
            rendered = QtGui.QPixmap(vp0.canvas.size())
            vp0.canvas.render(rendered)
            self.assertFalse(rendered.isNull())

            # AOI box is preserved in video coordinates and scaled in GUI canvas coordinates
            self.assertTrue(vp0.canvas.is_roi_visible())
            self.assertEqual(vp0.canvas.get_roi_bbox(), initial_roi)
            expanded_trash_rect = vp0.canvas._get_roi_trash_rect()
            self.assertIsNotNone(expanded_trash_rect)
            self.assertGreater(expanded_trash_rect.center().x(), minimized_trash_rect.center().x())

            # Drag the left edge of the AOI box while expanded and verify coordinates update
            x1, y1, x2, y2 = initial_roi
            start_pt = self._video_to_canvas_point(vp0.canvas, x1, 0.5 * (y1 + y2))
            end_pt = self._video_to_canvas_point(vp0.canvas, x1 + 120.0, 0.5 * (y1 + y2))
            QtTest.QTest.mousePress(vp0.canvas, QtCore.Qt.MouseButton.LeftButton, pos=start_pt)
            QtTest.QTest.mouseMove(vp0.canvas, pos=end_pt)
            QtTest.QTest.mouseRelease(vp0.canvas, QtCore.Qt.MouseButton.LeftButton, pos=end_pt)
            self.app.processEvents()

            updated_roi = vp0.canvas.get_roi_bbox()
            self.assertIsNotNone(updated_roi)
            self.assertGreater(updated_roi[0], x1 + 80.0)

            # Other cameras remain active and continue receiving frames underneath the expanded overlay
            img1 = QtGui.QImage(640, 360, QtGui.QImage.Format.Format_RGB888)
            img1.fill(QtGui.QColor(48, 24, 32))
            vp1.set_frame(frame_id=222, toa_s=15.0, image=img1)
            self.assertEqual(vp1.current_frame_id, 222)
            self.assertTrue(vp1.isVisible())

            # Resizing the dock while expanded keeps the overlay synced to the grid stage
            dock.resize(1040, 720)
            self.app.processEvents()
            self.assertEqual(dock._grid_stage.expanded_overlay.geometry(), dock._grid_stage.rect())

            # Click expand icon again to restore 2x2 grid view
            vp0.expand_btn.click()
            self.app.processEvents()

            self.assertIsNone(dock.expanded_camera_id)
            self.assertFalse(vp0.is_expanded())
            self.assertFalse(dock._grid_stage.expanded_overlay.isVisible())
            self.assertIs(vp0.parentWidget(), dock._containers[vp0.camera_id])
            # Updated AOI box from expanded view persists in minimized view
            self.assertEqual(vp0.canvas.get_roi_bbox(), updated_roi)

            # Expand again and verify Escape collapses back to grid
            vp1.expand_btn.click()
            self.app.processEvents()
            self.assertEqual(dock.expanded_camera_id, vp1.camera_id)
            QtTest.QTest.keyClick(dock, QtCore.Qt.Key.Key_Escape)
            self.app.processEvents()
            self.assertIsNone(dock.expanded_camera_id)
            self.assertFalse(vp1.is_expanded())
        finally:
            dock.close()


if __name__ == '__main__':
    unittest.main()
