"""Unit tests for synchronized 4-view AOI bounding boxes and Zarr v3 export in VideoGridDock."""

import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import zarr

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from pysioviz.qt.playback_engine import PlaybackEngine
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
            self.assertEqual(dock.aoi_count_label.text(), 'Added: 0')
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
            self.assertEqual(dock.aoi_count_label.text(), 'Added: 1')
            self.assertTrue(dock.export_aoi_btn.isEnabled())

            # Timestep 2: advance frames and adjust boxes
            img = QtGui.QImage(640, 360, QtGui.QImage.Format.Format_RGB888)
            img.fill(QtGui.QColor(30, 30, 38))
            for idx, vp in enumerate(viewports):
                vp.set_frame(frame_id=200 + idx * 3, toa_s=12.5, image=img)
                vp.canvas.set_roi_bbox((150.0 + idx * 10, 150.0, 550.0 + idx * 10, 750.0))

            dock.add_aoi_btn.click()
            self.assertEqual(dock.added_aoi_count, 2)
            self.assertEqual(dock.aoi_count_label.text(), 'Added: 2')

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


if __name__ == '__main__':
    unittest.main()
