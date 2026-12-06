"""Unit tests for timestamped experiment notes loading, sorting, editing, and timeline overlays."""

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtCore, QtGui, QtWidgets

from pysioviz.qt.main_window import PysiovizMainWindow
from pysioviz.qt.widgets.annotation_timeline_dock import (
    ACTIVITY_MASK_Z_VALUE,
    NOTE_HANDLE_Z_VALUE,
    NOTE_SPAN_Z_VALUE,
    TIMELINE_Y_MAX,
    TIMELINE_Y_MIN,
)


class TestNotesTimeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def _make_window(self, min_toa: float = 1000.0, max_toa: float = 1100.0) -> PysiovizMainWindow:
        window = PysiovizMainWindow()
        window.playback_engine.set_range(min_toa, max_toa, min_toa)
        window.show()
        self.app.processEvents()
        return window

    def test_export_sorts_notes_chronologically_by_experiment_timebase(self):
        window = self._make_window(1000.0, 1100.0)
        try:
            # Add notes deliberately out of chronological order using 0-based experiment time
            window.notes_dock.radio_window.setChecked(True)
            window.notes_dock.start_input.setText('50.0')
            window.notes_dock.end_input.setText('60.0')
            window.notes_dock.note_edit.setPlainText('Late window artifact')
            window.notes_dock._on_add_note()

            window.notes_dock.radio_frame.setChecked(True)
            window.notes_dock.start_input.setText('10.5')
            window.notes_dock.note_edit.setPlainText('Early self-report')
            window.notes_dock._on_add_note()

            window.notes_dock.radio_window.setChecked(True)
            window.notes_dock.start_input.setText('25.0')
            window.notes_dock.end_input.setText('30.0')
            window.notes_dock.note_edit.setPlainText('Mid window')
            window.notes_dock._on_add_note()

            # Verify table displays 0-based experiment timestamps
            self.assertEqual(window.notes_dock.table.item(0, 0).text(), '10.50s')
            self.assertEqual(window.notes_dock.table.item(1, 0).text(), '25.00s - 30.00s')
            self.assertEqual(window.notes_dock.table.item(2, 0).text(), '50.00s - 60.00s')

            # Verify note_edit is compact so the saved notes list gets more vertical space
            self.assertLessEqual(window.notes_dock.note_edit.maximumHeight(), 60)

            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / 'notes.json'
                count = window.notes_dock.export_notes_to_file(out_path)
                self.assertEqual(count, 3)

                saved = json.loads(out_path.read_text(encoding='utf-8'))
                # Exported JSON must remain in UNIX timebase and sorted chronologically
                self.assertEqual([n['start_toa_s'] for n in saved], [1010.5, 1025.0, 1050.0])
                self.assertEqual([n['end_toa_s'] for n in saved], [None, 1030.0, 1060.0])
                self.assertEqual(
                    [n['text'] for n in saved],
                    ['Early self-report', 'Mid window', 'Late window artifact'],
                )
        finally:
            window.notes_dock._has_unsaved_changes = False
            window.close()

    def test_load_existing_notes_populates_sorted_table_and_timeline_overlays(self):
        window = self._make_window(1000.0, 1100.0)
        try:
            raw_notes = [
                {
                    'note_id': 'n_late',
                    'created_at': 1.0,
                    'start_toa_s': 1040.0,
                    'end_toa_s': 1055.0,
                    'tag': 'Artifact / Noise',
                    'text': 'Sensor dropout window',
                },
                {
                    'note_id': 'n_early',
                    'created_at': 2.0,
                    'start_toa_s': 1012.0,
                    'end_toa_s': None,
                    'tag': 'Subject Feedback',
                    'text': 'Reported dizziness',
                },
            ]
            with tempfile.TemporaryDirectory() as tmpdir:
                in_path = Path(tmpdir) / 'existing_notes.json'
                in_path.write_text(json.dumps(raw_notes), encoding='utf-8')

                with mock.patch.object(
                    QtWidgets.QFileDialog,
                    'getOpenFileName',
                    return_value=(str(in_path), 'JSON Files (*.json)'),
                ), mock.patch.object(QtWidgets.QMessageBox, 'information'):
                    window.notes_dock._on_load_notes()

            self.assertFalse(window.notes_dock.has_unsaved_changes)
            loaded = window.notes_dock.get_notes()
            self.assertEqual([n.note_id for n in loaded], ['n_early', 'n_late'])
            self.assertEqual(window.notes_dock.table.rowCount(), 2)

            # Timeline overlays created for both notes
            self.assertIn('n_early', window.timeline_dock._note_overlays)
            self.assertIn('n_late', window.timeline_dock._note_overlays)

            # Event note: single top triangle arrow, no end handle
            ov_event = window.timeline_dock._note_overlays['n_early']
            self.assertIsNotNone(ov_event.start_handle)
            self.assertIsNone(ov_event.end_handle)
            self.assertAlmostEqual(ov_event.start_handle.rel_s, 12.0, places=5)
            self.assertAlmostEqual(ov_event.start_handle.pos().y(), TIMELINE_Y_MAX, places=5)

            # Window note: opaque yellow span covering all 3 tracks behind activity masks + 2 triangle arrows
            ov_win = window.timeline_dock._note_overlays['n_late']
            self.assertIsNotNone(ov_win.start_handle)
            self.assertIsNotNone(ov_win.end_handle)
            self.assertAlmostEqual(ov_win.start_handle.rel_s, 40.0, places=5)
            self.assertAlmostEqual(ov_win.end_handle.rel_s, 55.0, places=5)

            span_rect = ov_win.span_item.boundingRect()
            self.assertAlmostEqual(span_rect.top(), TIMELINE_Y_MIN, places=5)
            self.assertAlmostEqual(span_rect.bottom(), TIMELINE_Y_MAX, places=5)
            self.assertAlmostEqual(span_rect.left(), 40.0, places=5)
            self.assertAlmostEqual(span_rect.right(), 55.0, places=5)

            # Verify Z-order: yellow span behind activity masks, triangle handles above masks
            inv = window.timeline_dock.add_activity_interval('Walking', 1042.0, 1050.0, row=1)
            assert inv.mask_item is not None
            self.assertLess(ov_win.span_item.zValue(), inv.mask_item.zValue())
            self.assertEqual(ov_win.span_item.zValue(), NOTE_SPAN_Z_VALUE)
            self.assertEqual(inv.mask_item.zValue(), ACTIVITY_MASK_Z_VALUE)
            self.assertGreater(ov_win.start_handle.zValue(), inv.mask_item.zValue())
            self.assertEqual(ov_win.start_handle.zValue(), NOTE_HANDLE_Z_VALUE)

            # Verify equilateral triangle geometry
            poly = ov_win.start_handle.triangle_polygon(12.0)
            self.assertEqual(poly.count(), 3)
            p0, p1, p2 = poly[0], poly[1], poly[2]
            d01 = math.hypot(p1.x() - p0.x(), p1.y() - p0.y())
            d12 = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
            d20 = math.hypot(p0.x() - p2.x(), p0.y() - p2.y())
            self.assertAlmostEqual(d01, 12.0, places=5)
            self.assertAlmostEqual(d12, 12.0, places=5)
            self.assertAlmostEqual(d20, 12.0, places=5)

            # Verify rendering into an offscreen image produces ~20% translucent yellow fill
            img = QtGui.QImage(200, 100, QtGui.QImage.Format.Format_ARGB32)
            img.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(img)
            painter.scale(2.0, 20.0)
            painter.translate(0.0, 1.0)
            ov_win.span_item.paint(painter, None, None)
            painter.end()
            # Sample inside the painted span (x=47.5*2=95, y=(1.0+1.0)*20=40)
            sample = img.pixelColor(95, 40)
            self.assertEqual(sample.alpha(), 51)
            self.assertGreater(sample.red(), 200)
            self.assertGreater(sample.green(), 150)
            self.assertLess(sample.blue(), 50)
        finally:
            window.timeline_dock._has_unsaved_changes = False
            window.notes_dock._has_unsaved_changes = False
            window.close()

    def test_rework_note_in_editor_updates_timeline_and_switches_event_window(self):
        window = self._make_window(1000.0, 1100.0)
        try:
            window.notes_dock.radio_frame.setChecked(True)
            window.notes_dock.start_input.setText('15.0')
            window.notes_dock.note_edit.setPlainText('Initial event note')
            window.notes_dock._on_add_note()

            note_id = window.notes_dock.get_notes()[0].note_id
            self.assertIsNone(window.timeline_dock._note_overlays[note_id].end_handle)

            # Double-click table row to edit and convert Event -> Window (inputs show 0-based time)
            window.notes_dock._on_table_double_clicked(0, 0)
            self.assertEqual(window.notes_dock._editing_note_id, note_id)
            self.assertEqual(window.notes_dock.start_input.text(), '15.0000')
            window.notes_dock.radio_window.setChecked(True)
            window.notes_dock.start_input.setText('20.0')
            window.notes_dock.end_input.setText('35.0')
            window.notes_dock.note_edit.setPlainText('Refined window note')
            window.notes_dock._on_add_note()

            self.assertIsNone(window.notes_dock._editing_note_id)
            notes = window.notes_dock.get_notes()
            self.assertEqual(len(notes), 1)
            self.assertEqual(notes[0].text, 'Refined window note')
            self.assertAlmostEqual(notes[0].start_toa_s, 1020.0, places=5)
            self.assertAlmostEqual(notes[0].end_toa_s, 1035.0, places=5)

            ov = window.timeline_dock._note_overlays[note_id]
            self.assertIsNotNone(ov.end_handle)
            self.assertAlmostEqual(ov.start_handle.rel_s, 20.0, places=5)
            self.assertAlmostEqual(ov.end_handle.rel_s, 35.0, places=5)
        finally:
            window.notes_dock._has_unsaved_changes = False
            window.close()

    def test_double_click_activation_and_dragging_note_ends_syncs_back(self):
        window = self._make_window(1000.0, 1100.0)
        try:
            # Add a window note and an event note (0-based experiment timestamps in editor)
            window.notes_dock.radio_window.setChecked(True)
            window.notes_dock.start_input.setText('20.0')
            window.notes_dock.end_input.setText('30.0')
            window.notes_dock.note_edit.setPlainText('Window note')
            window.notes_dock._on_add_note()

            window.notes_dock.radio_frame.setChecked(True)
            window.notes_dock.start_input.setText('60.0')
            window.notes_dock.note_edit.setPlainText('Event note')
            window.notes_dock._on_add_note()

            window.notes_dock._has_unsaved_changes = False
            notes = window.notes_dock.get_notes()
            win_id = notes[0].note_id
            evt_id = notes[1].note_id

            ov_win = window.timeline_dock._note_overlays[win_id]
            assert ov_win.end_handle is not None

            # Dragging before double-click activation is ignored
            ov_win.start_handle.drag_to_rel_x(15.0)
            self.assertAlmostEqual(ov_win.start_handle.rel_s, 20.0, places=5)

            # Double-clicking either end activates both ends for dragging
            window.timeline_dock._on_note_handle_activated(win_id, 'start')
            self.assertTrue(ov_win.start_handle.is_active)
            self.assertTrue(ov_win.end_handle.is_active)
            self.assertTrue(ov_win.span_item.is_active)

            # Stretch start left to 15.0s
            ov_win.start_handle.drag_to_rel_x(15.0)
            self.assertAlmostEqual(ov_win.start_toa_s, 1015.0, places=5)
            self.assertAlmostEqual(ov_win.end_toa_s, 1030.0, places=5)

            # Stretch end right to 45.0s
            ov_win.end_handle.drag_to_rel_x(45.0)
            self.assertAlmostEqual(ov_win.start_toa_s, 1015.0, places=5)
            self.assertAlmostEqual(ov_win.end_toa_s, 1045.0, places=5)

            # Shift-drag translates the whole window horizontally preserving 30s duration
            ov_win.start_handle.drag_to_rel_x(25.0, move_whole=True)
            self.assertAlmostEqual(ov_win.start_toa_s, 1025.0, places=5)
            self.assertAlmostEqual(ov_win.end_toa_s, 1055.0, places=5)

            # Verify NotesEditorDock synced and marked dirty
            self.assertTrue(window.notes_dock.has_unsaved_changes)
            updated_win = window.notes_dock._find_note_by_id(win_id)
            assert updated_win is not None
            self.assertAlmostEqual(updated_win.start_toa_s, 1025.0, places=5)
            self.assertAlmostEqual(updated_win.end_toa_s, 1055.0, places=5)

            # Drag Event note earlier than Window note -> notes re-sort chronologically!
            ov_evt = window.timeline_dock._note_overlays[evt_id]
            window.timeline_dock._on_note_handle_activated(evt_id, 'event')
            ov_evt.start_handle.drag_to_rel_x(5.0)
            self.assertAlmostEqual(ov_evt.start_toa_s, 1005.0, places=5)
            self.assertEqual([n.note_id for n in window.notes_dock.get_notes()], [evt_id, win_id])
        finally:
            window.notes_dock._has_unsaved_changes = False
            window.close()

    def test_infinite_start_and_end_toa_render_to_timeline_bounds(self):
        window = self._make_window(1000.0, 1100.0)
        try:
            raw_notes = [
                {
                    'note_id': 'n_open_start',
                    'created_at': 1.0,
                    'start_toa_s': '-inf',
                    'end_toa_s': 1030.0,
                    'tag': 'Artifact / Noise',
                    'text': 'Artifact from before recording start',
                },
                {
                    'note_id': 'n_open_end',
                    'created_at': 2.0,
                    'start_toa_s': 1070.0,
                    'end_toa_s': 'inf',
                    'tag': 'Artifact / Noise',
                    'text': 'Artifact until after recording end',
                },
                {
                    'note_id': 'n_full_span',
                    'created_at': 3.0,
                    'start_toa_s': float('-inf'),
                    'end_toa_s': float('inf'),
                    'tag': 'Clinical Note',
                    'text': 'Whole-session note',
                },
            ]
            with tempfile.TemporaryDirectory() as tmpdir:
                in_path = Path(tmpdir) / 'inf_notes.json'
                in_path.write_text(json.dumps(raw_notes), encoding='utf-8')
                window.notes_dock.load_notes_from_file(in_path)

            # Open start spans [0.0, 30.0]
            ov_start = window.timeline_dock._note_overlays['n_open_start']
            assert ov_start.end_handle is not None
            self.assertAlmostEqual(ov_start.span_item.boundingRect().left(), 0.0, places=5)
            self.assertAlmostEqual(ov_start.span_item.boundingRect().right(), 30.0, places=5)
            self.assertAlmostEqual(ov_start.start_handle.rel_s, 0.0, places=5)
            self.assertAlmostEqual(ov_start.end_handle.rel_s, 30.0, places=5)
            self.assertIn('-inf', ov_start.start_handle.toolTip())

            # Open end spans [70.0, 100.0]
            ov_end = window.timeline_dock._note_overlays['n_open_end']
            assert ov_end.end_handle is not None
            self.assertAlmostEqual(ov_end.span_item.boundingRect().left(), 70.0, places=5)
            self.assertAlmostEqual(ov_end.span_item.boundingRect().right(), 100.0, places=5)
            self.assertAlmostEqual(ov_end.end_handle.rel_s, 100.0, places=5)
            self.assertIn('inf', ov_end.end_handle.toolTip())

            # Full (-inf, inf) spans entire timeline [0.0, 100.0]
            ov_full = window.timeline_dock._note_overlays['n_full_span']
            assert ov_full.end_handle is not None
            self.assertAlmostEqual(ov_full.span_item.boundingRect().left(), 0.0, places=5)
            self.assertAlmostEqual(ov_full.span_item.boundingRect().right(), 100.0, places=5)

            # Selecting and dragging finite end preserves -inf on the start
            window.timeline_dock._on_note_handle_activated('n_open_start', 'end')
            ov_start.end_handle.drag_to_rel_x(40.0)
            self.assertEqual(ov_start.start_toa_s, float('-inf'))
            self.assertAlmostEqual(ov_start.end_toa_s, 1040.0, places=5)

            # Updating timeline range extends +inf endpoints to the new timeline end
            window.playback_engine.set_range(1000.0, 1250.0, 1000.0)
            self.assertAlmostEqual(ov_end.span_item.boundingRect().right(), 250.0, places=5)
            self.assertAlmostEqual(ov_end.end_handle.rel_s, 250.0, places=5)
        finally:
            window.notes_dock._has_unsaved_changes = False
            window.close()


if __name__ == '__main__':
    unittest.main()
