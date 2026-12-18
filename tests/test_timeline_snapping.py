"""Unit tests for neighbor-edge and scrubber snapping in AnnotationTimelineDock."""

import os
import unittest

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtCore, QtWidgets

from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.widgets.annotation_timeline_dock import (
    SCRUBBER_SNAP_THRESHOLD_S,
    AnnotationTimelineDock,
)


class _StubSceneMouseEvent:
    """Minimal QGraphicsSceneMouseEvent stub for deterministic drag unit tests."""

    def __init__(
        self,
        pos: QtCore.QPointF,
        button: QtCore.Qt.MouseButton = QtCore.Qt.MouseButton.LeftButton,
    ):
        self._pos = pos
        self._button = button
        self.accepted = False
        self.ignored = False

    def pos(self) -> QtCore.QPointF:
        return self._pos

    def button(self) -> QtCore.Qt.MouseButton:
        return self._button

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.ignored = True


class TestTimelineSnapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def _make_dock(self) -> AnnotationTimelineDock:
        engine = PlaybackEngine(1000.0, 1100.0)
        engine.set_time(1000.0)
        dock = AnnotationTimelineDock(engine)
        return dock

    def _drag_mask(self, mask, start_pos: QtCore.QPointF, end_pos: QtCore.QPointF):
        mask.set_active(True)
        mask.mousePressEvent(_StubSceneMouseEvent(start_pos))
        mask.mouseMoveEvent(_StubSceneMouseEvent(end_pos))
        mask.mouseReleaseEvent(_StubSceneMouseEvent(end_pos))

    def test_activity_mask_edges_snap_to_neighbor_edges_and_scrubber(self):
        dock = self._make_dock()
        try:
            inv_left = dock.add_activity_interval('Standing', 1002.0, 1005.0, row=0)
            inv_mid = dock.add_activity_interval('Walking', 1006.0, 1009.0, row=0)
            inv_right = dock.add_activity_interval('Sitting', 1012.0, 1015.0, row=1)
            assert inv_left.mask_item is not None
            assert inv_mid.mask_item is not None
            assert inv_right.mask_item is not None
            mask = inv_mid.mask_item

            # Drag left edge (at 6.0) within threshold of inv_left's right edge (5.0)
            self._drag_mask(mask, QtCore.QPointF(6.01, 0.0), QtCore.QPointF(5.06, 0.0))
            self.assertAlmostEqual(mask.start_rel_s, 5.0, places=5)
            self.assertAlmostEqual(mask.end_rel_s, 9.0, places=5)

            # Drag left edge outside threshold -> does not snap
            self._drag_mask(mask, QtCore.QPointF(5.01, 0.0), QtCore.QPointF(5.20, 0.0))
            self.assertAlmostEqual(mask.start_rel_s, 5.19, places=5)

            # Drag right edge (at 9.0) within threshold of inv_right's left edge (12.0)
            self._drag_mask(mask, QtCore.QPointF(8.99, 0.0), QtCore.QPointF(11.93, 0.0))
            self.assertAlmostEqual(mask.end_rel_s, 12.0, places=5)

            # Scrubber snapping still works using the same threshold
            dock.scrubber_line.setValue(10.5)
            self._drag_mask(mask, QtCore.QPointF(11.99, 0.0), QtCore.QPointF(10.55, 0.0))
            self.assertAlmostEqual(mask.end_rel_s, 10.5, places=5)
        finally:
            dock.close()

    def test_activity_mask_window_move_snaps_either_edge_preserving_duration(self):
        dock = self._make_dock()
        try:
            dock.add_activity_interval('Standing', 1002.0, 1005.0, row=0)
            inv_mid = dock.add_activity_interval('Walking', 1006.0, 1008.0, row=0)
            dock.add_activity_interval('Sitting', 1011.0, 1014.0, row=0)
            assert inv_mid.mask_item is not None
            mask = inv_mid.mask_item

            # Move window center (7.0) left by -0.94s -> start 5.06 snaps to neighbor end 5.0
            self._drag_mask(mask, QtCore.QPointF(7.0, 0.0), QtCore.QPointF(6.06, 0.0))
            self.assertAlmostEqual(mask.start_rel_s, 5.0, places=5)
            self.assertAlmostEqual(mask.end_rel_s, 7.0, places=5)

            # Move window center (6.0) right by +3.95s -> end 10.95 snaps to neighbor start 11.0
            self._drag_mask(mask, QtCore.QPointF(6.0, 0.0), QtCore.QPointF(9.95, 0.0))
            self.assertAlmostEqual(mask.start_rel_s, 9.0, places=5)
            self.assertAlmostEqual(mask.end_rel_s, 11.0, places=5)

            # Moving past threshold without hitting neighbor leaves exact offset
            self._drag_mask(mask, QtCore.QPointF(10.0, 0.0), QtCore.QPointF(8.5, 0.0))
            self.assertAlmostEqual(mask.start_rel_s, 7.5, places=5)
            self.assertAlmostEqual(mask.end_rel_s, 9.5, places=5)
        finally:
            dock.close()

    def test_note_handle_and_span_snap_to_neighbor_note_edges(self):
        dock = self._make_dock()
        try:
            class _StubNote:
                def __init__(self, note_id, start_toa_s, end_toa_s):
                    self.note_id = note_id
                    self.start_toa_s = start_toa_s
                    self.end_toa_s = end_toa_s
                    self.tag = 'Note'
                    self.text = note_id

            dock.add_or_update_note(_StubNote('n1', 1010.0, 1015.0))
            dock.add_or_update_note(_StubNote('n2', 1020.0, 1025.0))
            ov2 = dock._note_overlays['n2']
            assert ov2.end_handle is not None

            self.assertEqual(ov2.start_handle.snap_threshold_s, SCRUBBER_SNAP_THRESHOLD_S)
            dock._on_note_handle_activated('n2', 'start')

            # Stretch n2 start near n1 end (15.0)
            ov2.start_handle.drag_to_rel_x(15.06)
            self.assertAlmostEqual(ov2.start_toa_s, 1015.0, places=5)
            self.assertAlmostEqual(ov2.end_toa_s, 1025.0, places=5)

            # Move whole window n2 (dur 10s) so its end (25.0) -> 20.0 would not, wait ->
            # move start to 15.08 (away) -> snaps back to 15.0
            ov2.start_handle.drag_to_rel_x(18.0, move_whole=True)
            self.assertAlmostEqual(ov2.start_toa_s, 1018.0, places=5)
            self.assertAlmostEqual(ov2.end_toa_s, 1028.0, places=5)

            # Drag span body so n2 start (18.0) comes within threshold of n1 end (15.0)
            ov2.span_item.mousePressEvent(_StubSceneMouseEvent(QtCore.QPointF(20.0, 1.0)))
            ov2.span_item.mouseMoveEvent(_StubSceneMouseEvent(QtCore.QPointF(17.05, 1.0)))
            ov2.span_item.mouseReleaseEvent(_StubSceneMouseEvent(QtCore.QPointF(17.05, 1.0)))
            self.assertAlmostEqual(ov2.start_toa_s, 1015.0, places=5)
            self.assertAlmostEqual(ov2.end_toa_s, 1025.0, places=5)
        finally:
            dock.close()


if __name__ == '__main__':
    unittest.main()
