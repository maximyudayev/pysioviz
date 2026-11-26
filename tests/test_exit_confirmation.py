"""Unit tests for unsaved-progress tracking and exit confirmation (GUI close & SIGINT)."""

import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest import mock

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtGui, QtWidgets

from pysioviz.main import _install_sigint_handler
from pysioviz.qt.main_window import PysiovizMainWindow
from pysioviz.qt.widgets.video_grid_dock import CameraViewportWidget


class TestExitConfirmation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def _make_window(self) -> PysiovizMainWindow:
        window = PysiovizMainWindow()
        window.show()
        self.app.processEvents()
        return window

    def _attach_dummy_camera(self, window: PysiovizMainWindow, cam_id: str = 'cam0') -> CameraViewportWidget:
        vp = CameraViewportWidget(cam_id, f'Cam {cam_id}', window.video_grid_dock)
        vp.canvas.orig_video_width = 1920.0
        vp.canvas.orig_video_height = 1080.0
        img = QtGui.QImage(320, 180, QtGui.QImage.Format.Format_RGB888)
        img.fill(QtGui.QColor(20, 20, 28))
        vp.set_frame(frame_id=10, toa_s=5.0, image=img)
        window.video_grid_dock._register_viewport(cam_id, vp, row=0, col=0)
        return vp

    def test_close_without_unsaved_changes_does_not_prompt(self):
        window = self._make_window()
        with mock.patch.object(QtWidgets.QMessageBox, 'warning') as mock_warn:
            self.assertFalse(window.has_unsaved_changes())
            self.assertEqual(window.get_unsaved_items(), [])
            closed = window.close()
            self.assertTrue(closed)
            mock_warn.assert_not_called()

    def test_annotations_unsaved_prompt_cancel_confirm_and_save_clears(self):
        window = self._make_window()
        try:
            window.playback_engine.set_range(0.0, 100.0, 10.0)
            inv = window.timeline_dock.add_activity_interval('Walking', 10.0, 12.0, row=0)
            self.assertTrue(window.timeline_dock.has_unsaved_changes)
            self.assertEqual(window.get_unsaved_items(), ['Annotations'])

            # User clicks No -> close is aborted
            with mock.patch.object(
                QtWidgets.QMessageBox,
                'warning',
                return_value=QtWidgets.QMessageBox.StandardButton.No,
            ) as mock_warn:
                self.assertFalse(window.close())
                mock_warn.assert_called_once()
                self.assertIn('Annotations', mock_warn.call_args.args[2])

            # Saving HDF5 clears unsaved flag
            with tempfile.TemporaryDirectory() as tmpdir:
                h5_path = str(Path(tmpdir) / 'annotations.hdf5')
                with mock.patch.object(
                    QtWidgets.QFileDialog,
                    'getSaveFileName',
                    return_value=(h5_path, 'HDF5 Files (*.hdf5)'),
                ), mock.patch.object(QtWidgets.QMessageBox, 'information'):
                    window.timeline_dock._on_save_hdf5()

                self.assertFalse(window.timeline_dock.has_unsaved_changes)
                self.assertFalse(window.has_unsaved_changes())

                # Editing mask marks dirty again
                assert inv.mask_item is not None
                inv.mask_item.start_rel_s = 11.0
                window.timeline_dock._on_mask_changed(inv.mask_item)
                self.assertTrue(window.timeline_dock.has_unsaved_changes)

                # Loading from HDF5 clears unsaved flag
                with mock.patch.object(
                    QtWidgets.QFileDialog,
                    'getOpenFileName',
                    return_value=(h5_path, 'HDF5 Files (*.hdf5)'),
                ), mock.patch.object(QtWidgets.QMessageBox, 'information'):
                    window.timeline_dock._on_load_hdf5()

                self.assertFalse(window.timeline_dock.has_unsaved_changes)

            # Deleting the only mask leaves empty list -> not dirty
            window.timeline_dock._on_mask_selected(window.timeline_dock._intervals[0].mask_item)
            window.timeline_dock._on_delete_selected_mask()
            self.assertFalse(window.timeline_dock.has_unsaved_changes)
        finally:
            window.close()

    def test_notes_unsaved_draft_add_export_and_delete(self):
        window = self._make_window()
        try:
            # Typing draft text marks unsaved
            window.notes_dock.note_edit.setPlainText('Observed gait hesitation')
            self.assertTrue(window.notes_dock.has_unsaved_changes)
            self.assertEqual(window.get_unsaved_items(), ['Notes'])

            # Adding note clears draft but keeps notes dirty
            window.notes_dock._on_add_note()
            self.assertEqual(window.notes_dock.note_edit.toPlainText(), '')
            self.assertTrue(window.notes_dock.has_unsaved_changes)

            # Canceling export keeps dirty
            with mock.patch.object(QtWidgets.QFileDialog, 'getSaveFileName', return_value=('', '')):
                window.notes_dock._on_export_notes()
            self.assertTrue(window.notes_dock.has_unsaved_changes)

            # Completing export clears dirty
            with tempfile.TemporaryDirectory() as tmpdir:
                json_path = str(Path(tmpdir) / 'notes.json')
                with mock.patch.object(
                    QtWidgets.QFileDialog,
                    'getSaveFileName',
                    return_value=(json_path, 'JSON Files (*.json)'),
                ), mock.patch.object(QtWidgets.QMessageBox, 'information'):
                    window.notes_dock._on_export_notes()

            self.assertFalse(window.notes_dock.has_unsaved_changes)
            self.assertFalse(window.has_unsaved_changes())

            # Add another note then delete all -> clean again
            window.notes_dock.note_edit.setPlainText('Second note')
            window.notes_dock._on_add_note()
            self.assertTrue(window.notes_dock.has_unsaved_changes)
            window.notes_dock._delete_note_at(1)
            self.assertTrue(window.notes_dock.has_unsaved_changes)
            window.notes_dock._delete_note_at(0)
            self.assertFalse(window.notes_dock.has_unsaved_changes)
        finally:
            window.close()

    def test_aoi_unsaved_add_export_load_trash_and_clear(self):
        window = self._make_window()
        try:
            vp = self._attach_dummy_camera(window, '40478064')
            window.video_grid_dock.set_roi_active(True)
            # Merely activating the pink box without adding is not dirty
            self.assertFalse(window.video_grid_dock.has_unsaved_changes)

            vp.canvas.set_roi_bbox((100.0, 120.0, 500.0, 600.0))
            window.video_grid_dock.add_current_aoi()
            self.assertTrue(window.video_grid_dock.has_unsaved_changes)
            self.assertEqual(window.get_unsaved_items(), ['AOI Boxes'])

            with tempfile.TemporaryDirectory() as tmpdir:
                zarr_path = Path(tmpdir) / 'aoi.zarr'
                window.video_grid_dock.export_aoi_zarr(zarr_path)
                self.assertFalse(window.video_grid_dock.has_unsaved_changes)

                # Reloading from zarr stays clean
                window.video_grid_dock.clear_aoi_buffers()
                window.video_grid_dock.load_aoi_zarr(zarr_path)
                self.assertFalse(window.video_grid_dock.has_unsaved_changes)

                # Trashing a view while editing marks dirty
                window.video_grid_dock._on_canvas_roi_trashed('40478064')
                self.assertTrue(window.video_grid_dock.has_unsaved_changes)

            # Clearing buffers resets dirty flag
            window.video_grid_dock.clear_aoi_buffers()
            self.assertFalse(window.video_grid_dock.has_unsaved_changes)
        finally:
            window.close()

    def test_prompt_lists_all_unsaved_categories_and_yes_closes(self):
        window = self._make_window()
        self._attach_dummy_camera(window, '40478064')
        window.timeline_dock.add_activity_interval('Standing', 1.0, 3.0, row=0)
        window.notes_dock.note_edit.setPlainText('Note text')
        window.notes_dock._on_add_note()
        window.video_grid_dock.set_roi_active(True)
        window.video_grid_dock.add_current_aoi()

        self.assertEqual(window.get_unsaved_items(), ['Annotations', 'Notes', 'AOI Boxes'])

        with mock.patch.object(
            QtWidgets.QMessageBox,
            'warning',
            return_value=QtWidgets.QMessageBox.StandardButton.Yes,
        ) as mock_warn:
            closed = window.close()
            self.assertTrue(closed)
            mock_warn.assert_called_once()
            msg = mock_warn.call_args.args[2]
            self.assertIn('Annotations', msg)
            self.assertIn('Notes', msg)
            self.assertIn('AOI Boxes', msg)

    def test_sigint_routes_through_exit_confirmation(self):
        window = self._make_window()
        previous_handler = signal.getsignal(signal.SIGINT)
        timer = None
        try:
            timer = _install_sigint_handler(window)
            installed_handler = signal.getsignal(signal.SIGINT)

            # Add unsaved note so SIGINT triggers confirmation
            window.notes_dock.note_edit.setPlainText('Unsaved terminal exit test')
            window.notes_dock._on_add_note()

            # Simulate Ctrl+C -> user clicks No -> window stays open
            with mock.patch.object(
                QtWidgets.QMessageBox,
                'warning',
                return_value=QtWidgets.QMessageBox.StandardButton.No,
            ) as mock_warn:
                installed_handler(signal.SIGINT, None)
                timer.timeout.emit()
                self.app.processEvents()
                mock_warn.assert_called_once()
                self.assertTrue(window.isVisible())

            # Simulate Ctrl+C again -> user clicks Yes -> window closes cleanly
            with mock.patch.object(
                QtWidgets.QMessageBox,
                'warning',
                return_value=QtWidgets.QMessageBox.StandardButton.Yes,
            ) as mock_warn:
                installed_handler(signal.SIGINT, None)
                timer.timeout.emit()
                self.app.processEvents()
                mock_warn.assert_called_once()
                self.assertFalse(window.isVisible())
        finally:
            if timer is not None:
                timer.stop()
            signal.signal(signal.SIGINT, previous_handler)
            if window.isVisible():
                window.notes_dock._has_unsaved_changes = False
                window.close()


if __name__ == '__main__':
    unittest.main()
