"""Unit tests for saving and loading HDF5 activity annotations across overlapping tracks."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import h5py
import numpy as np

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtWidgets

from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.widgets.annotation_timeline_dock import AnnotationTimelineDock


class TestAnnotationsHdf5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def test_save_and_load_preserves_track_for_overlapping_annotations(self):
        engine = PlaybackEngine(1000.0, 1100.0)
        dock = AnnotationTimelineDock(engine)
        try:
            # Add overlapping intervals across tracks 2, 0, 0, 1 (deliberately not i % 3)
            dock.add_activity_interval('Box Pickup', 1005.0, 1012.0, row=2)
            dock.add_activity_interval('Walking', 1006.0, 1015.0, row=0)
            dock.add_activity_interval('Standing', 1015.0, 1020.0, row=0)
            dock.add_activity_interval('Stair Ascent', 1008.0, 1014.0, row=1)

            with tempfile.TemporaryDirectory() as tmpdir:
                h5_path = str(Path(tmpdir) / 'annotations.hdf5')
                with mock.patch.object(
                    QtWidgets.QFileDialog,
                    'getSaveFileName',
                    return_value=(h5_path, 'HDF5 Files (*.hdf5)'),
                ), mock.patch.object(QtWidgets.QMessageBox, 'information'):
                    dock._on_save_hdf5()

                with mock.patch.object(
                    QtWidgets.QFileDialog,
                    'getOpenFileName',
                    return_value=(h5_path, 'HDF5 Files (*.hdf5)'),
                ), mock.patch.object(QtWidgets.QMessageBox, 'information'):
                    dock._on_load_hdf5()

            expected = [
                ('Box Pickup', 1005.0, 1012.0, 2),
                ('Walking', 1006.0, 1015.0, 0),
                ('Stair Ascent', 1008.0, 1014.0, 1),
                ('Standing', 1015.0, 1020.0, 0),
            ]
            self.assertEqual(len(dock._intervals), len(expected))
            for inv, (exp_label, exp_s, exp_e, exp_row) in zip(dock._intervals, expected):
                self.assertEqual(inv.label, exp_label)
                self.assertAlmostEqual(inv.start_toa_s, exp_s, places=5)
                self.assertAlmostEqual(inv.end_toa_s, exp_e, places=5)
                self.assertEqual(inv.row, exp_row)
                assert inv.mask_item is not None
                self.assertEqual(inv.mask_item.row, exp_row)
                self.assertAlmostEqual(inv.mask_item.boundingRect().center().y(), float(exp_row), places=5)
            self.assertFalse(dock.has_unsaved_changes)
        finally:
            dock._has_unsaved_changes = False
            dock.close()

    def test_load_supports_legacy_row_and_string_track_fields(self):
        engine = PlaybackEngine(1000.0, 1100.0)
        dock = AnnotationTimelineDock(engine)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                h5_path = str(Path(tmpdir) / 'legacy_annotations.hdf5')
                dtype_row = np.dtype([('label', 'S32'), ('task_start', np.float64), ('task_end', np.float64), ('row', np.int32)])
                arr = np.array([(b'Walking', 1002.0, 1006.0, 2), (b'Sitting', 1003.0, 1008.0, 2)], dtype=dtype_row)
                with h5py.File(h5_path, 'w') as f:
                    f.create_dataset('annotations', data=arr)

                with mock.patch.object(
                    QtWidgets.QFileDialog,
                    'getOpenFileName',
                    return_value=(h5_path, 'HDF5 Files (*.hdf5)'),
                ), mock.patch.object(QtWidgets.QMessageBox, 'information'):
                    dock._on_load_hdf5()

                self.assertEqual([inv.row for inv in dock._intervals], [2, 2])
        finally:
            dock._has_unsaved_changes = False
            dock.close()


if __name__ == '__main__':
    unittest.main()
