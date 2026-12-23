"""
Notes Editor Dock Widget for entering natural language annotations tied either to
the currently visualized absolute frame or a user-selected temporal window.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import List, Optional, Tuple, Union

from PyQt6 import QtCore, QtWidgets
from pysioviz.qt.playback_engine import PlaybackEngine


@dataclass
class NaturalLanguageNote:
    note_id: str
    created_at: float
    start_toa_s: float
    end_toa_s: Optional[float]
    tag: str
    text: str


def note_sort_key(note: NaturalLanguageNote) -> Tuple[float, float, float]:
    """Chronological sort key by occurrence in the experiment timebase."""
    end_key = note.end_toa_s if note.end_toa_s is not None else note.start_toa_s
    return (float(note.start_toa_s), float(end_key), float(note.created_at))


class NotesEditorDock(QtWidgets.QDockWidget):
    """Dockable natural language notes editor for multimodal recordings."""

    note_added = QtCore.pyqtSignal(object)
    note_updated = QtCore.pyqtSignal(object)
    note_deleted = QtCore.pyqtSignal(str)
    notes_loaded = QtCore.pyqtSignal(list)
    note_selected = QtCore.pyqtSignal(str)

    def __init__(
        self,
        playback_engine: PlaybackEngine,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__('Notes Editor', parent)
        self.setObjectName('NotesEditorDock')
        self.playback_engine = playback_engine
        self.setAllowedAreas(QtCore.Qt.DockWidgetArea.AllDockWidgetAreas)

        self._notes: List[NaturalLanguageNote] = []
        self._has_unsaved_changes: bool = False
        self._editing_note_id: Optional[str] = None
        self._suppress_table_selection: bool = False
        self._next_note_seq: int = 0

        self._build_ui()
        self.playback_engine.time_changed.connect(self._on_time_changed)
        self.playback_engine.range_changed.connect(self._on_range_changed)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(260, 480)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(180, 200)

    def _build_ui(self):
        container = QtWidgets.QWidget()
        container.setStyleSheet("""
            QWidget {
                background-color: #12131c;
                color: #f1f5f9;
            }
            QLabel {
                color: #cbd5e1;
                font-size: 11px;
            }
            QLineEdit, QTextEdit, QComboBox {
                background-color: #1a1b26;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 4px 6px;
                font-size: 11px;
            }
            QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
                border-color: #38bdf8;
            }
            QPushButton {
                background-color: #272738;
                color: #e2e8f0;
                border: 1px solid #3b3f54;
                border-radius: 4px;
                padding: 4px 10px;
                font-weight: 600;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #35394d;
                border-color: #38bdf8;
                color: #ffffff;
            }
            QRadioButton {
                color: #cbd5e1;
                font-size: 11px;
                spacing: 5px;
            }
            QRadioButton:hover {
                color: #ffffff;
            }
            QRadioButton:checked {
                color: #38bdf8;
                font-weight: 600;
            }
            QRadioButton::indicator {
                width: 12px;
                height: 12px;
                border-radius: 7px;
                border: 2px solid #475569;
                background-color: #1a1b26;
            }
            QRadioButton::indicator:hover {
                border-color: #38bdf8;
            }
            QRadioButton::indicator:checked {
                border: 2px solid #38bdf8;
                background-color: #38bdf8;
            }
        """)

        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Header card
        header_card = QtWidgets.QFrame()
        header_card.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Maximum,
        )
        header_card.setStyleSheet('background-color: #181926; border-radius: 6px; padding: 4px;')
        h_layout = QtWidgets.QVBoxLayout(header_card)
        h_layout.setContentsMargins(4, 4, 4, 4)
        h_layout.setSpacing(6)

        title = QtWidgets.QLabel('NOTES & ANNOTATIONS')
        title.setStyleSheet('font-size: 11px; font-weight: 700; color: #38bdf8;')
        h_layout.addWidget(title)

        # Mode selection: Event vs Window
        mode_layout = QtWidgets.QHBoxLayout()
        self.radio_frame = QtWidgets.QRadioButton('Event')
        self.radio_frame.setChecked(True)
        self.radio_window = QtWidgets.QRadioButton('Window')
        mode_layout.addWidget(self.radio_frame)
        mode_layout.addWidget(self.radio_window)
        h_layout.addLayout(mode_layout)

        # Timestamp Inputs
        time_grid = QtWidgets.QGridLayout()
        time_grid.setContentsMargins(0, 0, 0, 0)
        time_grid.setSpacing(4)

        time_grid.addWidget(QtWidgets.QLabel('Start:'), 0, 0)
        self.start_input = QtWidgets.QLineEdit()
        self.start_input.setPlaceholderText('Start (0-based s)')
        time_grid.addWidget(self.start_input, 0, 1)

        self.btn_set_start = QtWidgets.QPushButton('Set')
        self.btn_set_start.setToolTip('Set to current elapsed experiment time')
        self.btn_set_start.clicked.connect(self._set_start_to_current)
        time_grid.addWidget(self.btn_set_start, 0, 2)

        time_grid.addWidget(QtWidgets.QLabel('End:'), 1, 0)
        self.end_input = QtWidgets.QLineEdit()
        self.end_input.setPlaceholderText('End (0-based s)')
        self.end_input.setEnabled(False)
        time_grid.addWidget(self.end_input, 1, 1)

        self.btn_set_end = QtWidgets.QPushButton('Set')
        self.btn_set_end.setToolTip('Set to current elapsed experiment time')
        self.btn_set_end.setEnabled(False)
        self.btn_set_end.clicked.connect(self._set_end_to_current)
        time_grid.addWidget(self.btn_set_end, 1, 2)

        h_layout.addLayout(time_grid)

        self.radio_frame.toggled.connect(self._on_mode_toggled)

        # Tag category
        tag_row = QtWidgets.QHBoxLayout()
        tag_row.addWidget(QtWidgets.QLabel('Tag:'))
        self.tag_combo = QtWidgets.QComboBox()
        self.tag_combo.setEditable(True)
        self.tag_combo.addItems(
            ['Observation', 'Gait Event', 'Artifact / Noise', 'Clinical Note', 'Subject Feedback', 'Anomaly']
        )
        tag_row.addWidget(self.tag_combo)
        h_layout.addLayout(tag_row)

        # Note Text (compact height so the saved notes list gets maximum vertical space)
        self.note_edit = QtWidgets.QTextEdit()
        self.note_edit.setPlaceholderText('Enter note...')
        self.note_edit.setMinimumHeight(42)
        self.note_edit.setMaximumHeight(54)
        self.note_edit.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        h_layout.addWidget(self.note_edit)

        # Add / Update & Cancel Edit Row
        edit_btn_layout = QtWidgets.QHBoxLayout()
        self.btn_add_note = QtWidgets.QPushButton('➕ Add Note')
        self.btn_add_note.setStyleSheet("""
            QPushButton {
                background-color: #0284c7;
                color: white;
                border: 1px solid #38bdf8;
                font-weight: bold;
                padding: 5px 14px;
            }
            QPushButton:hover {
                background-color: #0369a1;
            }
        """)
        self.btn_add_note.clicked.connect(self._on_add_note)
        edit_btn_layout.addWidget(self.btn_add_note)

        self.btn_cancel_edit = QtWidgets.QPushButton('Cancel')
        self.btn_cancel_edit.setToolTip('Cancel editing and return to adding a new note')
        self.btn_cancel_edit.setVisible(False)
        self.btn_cancel_edit.clicked.connect(self._cancel_edit)
        edit_btn_layout.addWidget(self.btn_cancel_edit)
        h_layout.addLayout(edit_btn_layout)

        # Load / Export File Row
        io_btn_layout = QtWidgets.QHBoxLayout()
        self.btn_load = QtWidgets.QPushButton('📂 Load Notes')
        self.btn_load.setToolTip('Load existing timestamped notes from a JSON file')
        self.btn_load.clicked.connect(self._on_load_notes)
        io_btn_layout.addWidget(self.btn_load)

        self.btn_export = QtWidgets.QPushButton('💾 Export Notes')
        self.btn_export.setToolTip('Save notes sorted chronologically to a JSON file')
        self.btn_export.clicked.connect(self._on_export_notes)
        io_btn_layout.addWidget(self.btn_export)
        h_layout.addLayout(io_btn_layout)

        layout.addWidget(header_card)

        # Notes Table List
        notes_label = QtWidgets.QLabel('SAVED NOTES (Click to Seek, Double-Click to Edit)')
        notes_label.setStyleSheet('font-size: 11px; font-weight: 700; color: #94a3b8;')
        layout.addWidget(notes_label)

        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(['Timestamp', 'Tag', 'Note', 'Action'])
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellClicked.connect(self._on_table_clicked)
        self.table.cellDoubleClicked.connect(self._on_table_double_clicked)
        self.table.setStyleSheet("""
            QTableWidget {
                background-color: #181926;
                gridline-color: #2d3142;
                border: 1px solid #2d3142;
                border-radius: 4px;
                font-size: 11px;
            }
            QHeaderView::section {
                background-color: #212330;
                color: #94a3b8;
                border: 1px solid #2d3142;
                padding: 3px;
                font-weight: bold;
            }
            QTableWidget::item:selected {
                background-color: #0369a1;
                color: #ffffff;
            }
        """)
        layout.addWidget(self.table, stretch=1)

        self.setWidget(container)

    def _toa_to_rel(self, toa_s: float) -> float:
        """Convert absolute UNIX ToA (s) to 0-based experiment time (s), preserving ±inf/NaN."""
        val = float(toa_s)
        if not math.isfinite(val):
            return val
        return val - self.playback_engine.min_toa_s

    def _rel_to_toa(self, rel_s: float) -> float:
        """Convert 0-based experiment time (s) to absolute UNIX ToA (s), preserving ±inf/NaN."""
        val = float(rel_s)
        if not math.isfinite(val):
            return val
        return self.playback_engine.min_toa_s + val

    def _format_rel_input(self, toa_s: float) -> str:
        rel_s = self._toa_to_rel(toa_s)
        if math.isinf(rel_s):
            return '-inf' if rel_s < 0 else 'inf'
        if math.isnan(rel_s):
            return 'NaN'
        return f'{rel_s:.4f}'

    def _on_time_changed(self, current_toa_s: float):
        if self._editing_note_id is None and self.radio_frame.isChecked() and not self.start_input.hasFocus():
            self.start_input.setText(self._format_rel_input(current_toa_s))

    def _on_range_changed(self, _min_toa_s: float, _max_toa_s: float):
        """Refresh displayed 0-based timestamps when experiment start timebase changes."""
        if self._editing_note_id is not None:
            note = self._find_note_by_id(self._editing_note_id)
            if note is not None:
                self.start_input.setText(self._format_rel_input(note.start_toa_s))
                if note.end_toa_s is not None:
                    self.end_input.setText(self._format_rel_input(note.end_toa_s))
        elif self.radio_frame.isChecked() and not self.start_input.hasFocus():
            self.start_input.setText(self._format_rel_input(self.playback_engine.current_toa_s))
        self._refresh_table()

    def _on_mode_toggled(self, checked: bool):
        is_window = self.radio_window.isChecked()
        self.end_input.setEnabled(is_window)
        self.btn_set_end.setEnabled(is_window)

    def _set_start_to_current(self):
        self.start_input.setText(self._format_rel_input(self.playback_engine.current_toa_s))

    def _set_end_to_current(self):
        self.end_input.setText(self._format_rel_input(self.playback_engine.current_toa_s))

    @property
    def has_unsaved_changes(self) -> bool:
        """Return True if notes have been modified since last export or draft text is present."""
        return (self._has_unsaved_changes and bool(self._notes)) or bool(self.note_edit.toPlainText().strip())

    def get_notes(self) -> List[NaturalLanguageNote]:
        """Return a shallow copy of the current notes list."""
        return list(self._notes)

    def _sort_notes(self):
        """Sort notes in-place chronologically by occurrence in the experiment timebase."""
        self._notes.sort(key=note_sort_key)

    def _find_note_by_id(self, note_id: str) -> Optional[NaturalLanguageNote]:
        for note in self._notes:
            if note.note_id == note_id:
                return note
        return None

    def _begin_edit_note(self, note_id: str):
        """Populate editor inputs with an existing note so the user can rework it."""
        note = self._find_note_by_id(note_id)
        if note is None:
            return

        self._editing_note_id = note.note_id
        if note.end_toa_s is not None:
            self.radio_window.setChecked(True)
            self.end_input.setText(self._format_rel_input(note.end_toa_s))
        else:
            self.radio_frame.setChecked(True)
            self.end_input.clear()

        self.start_input.setText(self._format_rel_input(note.start_toa_s))
        idx = self.tag_combo.findText(note.tag)
        if idx >= 0:
            self.tag_combo.setCurrentIndex(idx)
        else:
            self.tag_combo.setCurrentText(note.tag)
        self.note_edit.setPlainText(note.text)

        self.btn_add_note.setText('💾 Update Note')
        self.btn_cancel_edit.setVisible(True)
        self.playback_engine.set_time(note.start_toa_s)
        self.note_selected.emit(note.note_id)

    def _cancel_edit(self):
        """Exit edit mode and reset inputs for adding a new note."""
        self._editing_note_id = None
        self.btn_add_note.setText('➕ Add Note')
        self.btn_cancel_edit.setVisible(False)
        self.note_edit.clear()
        if self.radio_frame.isChecked():
            self.start_input.setText(self._format_rel_input(self.playback_engine.current_toa_s))
            self.end_input.clear()

    def _on_add_note(self):
        text = self.note_edit.toPlainText().strip()
        if not text:
            return

        try:
            start_rel = float(self.start_input.text().strip())
            start_toa = self._rel_to_toa(start_rel)
        except ValueError:
            start_toa = self.playback_engine.current_toa_s

        end_toa: Optional[float] = None
        if self.radio_window.isChecked():
            try:
                end_rel = float(self.end_input.text().strip())
                end_toa = self._rel_to_toa(end_rel)
            except ValueError:
                end_toa = start_toa + 1.0
            if end_toa < start_toa:
                start_toa, end_toa = end_toa, start_toa

        tag = self.tag_combo.currentText().strip() or 'General'

        if self._editing_note_id is not None:
            existing = self._find_note_by_id(self._editing_note_id)
            if existing is not None:
                existing.start_toa_s = start_toa
                existing.end_toa_s = end_toa
                existing.tag = tag
                existing.text = text
                self._sort_notes()
                self._has_unsaved_changes = True
                self._editing_note_id = None
                self.btn_add_note.setText('➕ Add Note')
                self.btn_cancel_edit.setVisible(False)
                self.note_edit.clear()
                self._refresh_table()
                self.note_updated.emit(existing)
                return
            self._editing_note_id = None
            self.btn_add_note.setText('➕ Add Note')
            self.btn_cancel_edit.setVisible(False)

        self._next_note_seq += 1
        note = NaturalLanguageNote(
            note_id=f'note_{int(time.time() * 1000)}_{self._next_note_seq}',
            created_at=time.time(),
            start_toa_s=start_toa,
            end_toa_s=end_toa,
            tag=tag,
            text=text,
        )

        self._notes.append(note)
        self._sort_notes()
        self._has_unsaved_changes = True
        self._refresh_table()
        self.note_edit.clear()
        self.note_added.emit(note)

    def add_note(
        self,
        text: str,
        start_toa_s: float,
        end_toa_s: Optional[float] = None,
        tag: str = 'General',
    ) -> NaturalLanguageNote:
        """Programmatically append a natural language note and emit `note_added`."""
        clean_text = text.strip()
        if not clean_text:
            raise ValueError('Note text must be non-empty.')
        s = float(start_toa_s)
        e = float(end_toa_s) if end_toa_s is not None else None
        if e is not None and e < s:
            s, e = e, s

        self._next_note_seq += 1
        note = NaturalLanguageNote(
            note_id=f'note_{int(time.time() * 1000)}_{self._next_note_seq}',
            created_at=time.time(),
            start_toa_s=s,
            end_toa_s=e,
            tag=(tag or 'General').strip() or 'General',
            text=clean_text,
        )
        self._notes.append(note)
        self._sort_notes()
        self._has_unsaved_changes = True
        self._refresh_table()
        self.note_added.emit(note)
        return note

    def delete_note(self, note_id: str) -> bool:
        """Programmatically remove a note by its `note_id`."""
        for idx, note in enumerate(self._notes):
            if note.note_id == note_id:
                self._delete_note_at(idx)
                return True
        return False

    def update_note_timing(self, note_id: str, start_toa_s: float, end_toa_s: Optional[float]):
        """Update a note's temporal boundaries after interactive adjustment on the timeline."""
        note = self._find_note_by_id(note_id)
        if note is None:
            return

        new_start = float(start_toa_s)
        new_end = float(end_toa_s) if end_toa_s is not None else None
        if new_end is not None and new_end < new_start:
            new_start, new_end = new_end, new_start

        if note.start_toa_s == new_start and note.end_toa_s == new_end:
            return

        note.start_toa_s = new_start
        note.end_toa_s = new_end
        self._sort_notes()
        self._has_unsaved_changes = True
        self._refresh_table()

        if self._editing_note_id == note_id:
            self.start_input.setText(self._format_rel_input(note.start_toa_s))
            if note.end_toa_s is not None:
                self.end_input.setText(self._format_rel_input(note.end_toa_s))

    def select_note_by_id(self, note_id: Optional[str]):
        """Highlight the corresponding row in the notes table without re-emitting selection."""
        self._suppress_table_selection = True
        try:
            if note_id is None:
                self.table.clearSelection()
                return
            for row, n in enumerate(self._notes):
                if n.note_id == note_id:
                    self.table.selectRow(row)
                    break
        finally:
            self._suppress_table_selection = False

    def _format_rel_table(self, toa_s: float) -> str:
        rel_s = self._toa_to_rel(toa_s)
        if math.isinf(rel_s):
            return '-inf' if rel_s < 0 else 'inf'
        if math.isnan(rel_s):
            return 'NaN'
        return f'{rel_s:.2f}s'

    def _refresh_table(self):
        self.table.setRowCount(len(self._notes))
        for row, n in enumerate(self._notes):
            if n.end_toa_s is not None:
                t_str = f'{self._format_rel_table(n.start_toa_s)} - {self._format_rel_table(n.end_toa_s)}'
            else:
                t_str = self._format_rel_table(n.start_toa_s)

            self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(t_str))
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(n.tag))
            self.table.setItem(row, 2, QtWidgets.QTableWidgetItem(n.text))

            action_widget = QtWidgets.QWidget()
            action_layout = QtWidgets.QHBoxLayout(action_widget)
            action_layout.setContentsMargins(2, 1, 2, 1)
            action_layout.setSpacing(2)

            edit_btn = QtWidgets.QPushButton('✎')
            edit_btn.setMaximumWidth(26)
            edit_btn.setToolTip('Edit note')
            edit_btn.setStyleSheet('color: #38bdf8; font-weight: bold; padding: 2px;')
            edit_btn.clicked.connect(lambda _, nid=n.note_id: self._begin_edit_note(nid))
            action_layout.addWidget(edit_btn)

            del_btn = QtWidgets.QPushButton('✕')
            del_btn.setMaximumWidth(26)
            del_btn.setToolTip('Delete note')
            del_btn.setStyleSheet('color: #ef4444; font-weight: bold; padding: 2px;')
            del_btn.clicked.connect(lambda _, idx=row: self._delete_note_at(idx))
            action_layout.addWidget(del_btn)

            self.table.setCellWidget(row, 3, action_widget)

    def _delete_note_at(self, idx: int):
        if 0 <= idx < len(self._notes):
            n = self._notes.pop(idx)
            if self._editing_note_id == n.note_id:
                self._cancel_edit()
            self._has_unsaved_changes = bool(self._notes)
            self._refresh_table()
            self.note_deleted.emit(n.note_id)

    def _on_table_clicked(self, row: int, _):
        if self._suppress_table_selection:
            return
        if 0 <= row < len(self._notes):
            note = self._notes[row]
            self.playback_engine.set_time(note.start_toa_s)
            self.note_selected.emit(note.note_id)

    def _on_table_double_clicked(self, row: int, _):
        if 0 <= row < len(self._notes):
            note = self._notes[row]
            self._begin_edit_note(note.note_id)

    def export_notes_to_file(self, file_path: Union[str, Path]) -> int:
        """Sort notes chronologically by experiment timebase and export them to a JSON file."""
        self._sort_notes()
        self._refresh_table()
        data = [asdict(n) for n in self._notes]
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        self._has_unsaved_changes = False
        return len(data)

    def load_notes_from_file(self, file_path: Union[str, Path]) -> List[NaturalLanguageNote]:
        """Load timestamped notes from a JSON file, sort chronologically, and notify listeners."""
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        if not isinstance(raw_data, list):
            raise ValueError('Notes JSON file must contain a list of note objects.')

        loaded_notes: List[NaturalLanguageNote] = []
        seen_ids: set[str] = set()
        now = time.time()

        for idx, entry in enumerate(raw_data):
            if not isinstance(entry, dict):
                continue
            if 'start_toa_s' not in entry:
                raise ValueError(f'Note entry at index {idx} is missing required field "start_toa_s".')

            start_toa = float(entry['start_toa_s'])
            raw_end = entry.get('end_toa_s')
            end_toa = float(raw_end) if raw_end is not None else None
            if end_toa is not None and end_toa < start_toa:
                start_toa, end_toa = end_toa, start_toa

            raw_id = entry.get('note_id')
            note_id = str(raw_id) if raw_id else f'note_{int(now * 1000)}_{idx}'
            while note_id in seen_ids:
                self._next_note_seq += 1
                note_id = f'{note_id}_{self._next_note_seq}'
            seen_ids.add(note_id)

            loaded_notes.append(
                NaturalLanguageNote(
                    note_id=note_id,
                    created_at=float(entry.get('created_at', now)),
                    start_toa_s=start_toa,
                    end_toa_s=end_toa,
                    tag=str(entry.get('tag') or 'General'),
                    text=str(entry.get('text') or ''),
                )
            )

        self._cancel_edit()
        self._notes = loaded_notes
        self._sort_notes()
        self._has_unsaved_changes = False
        self._refresh_table()
        self.notes_loaded.emit(list(self._notes))
        return list(self._notes)

    def _on_load_notes(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load Notes', '', 'JSON Files (*.json)')
        if not fn:
            return
        try:
            loaded = self.load_notes_from_file(fn)
            QtWidgets.QMessageBox.information(self, 'Loaded', f'Successfully loaded {len(loaded)} notes.')
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Load Error', f'Failed to load notes: {e}')

    def _on_export_notes(self):
        if not self._notes:
            return
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export Notes', 'notes.json', 'JSON Files (*.json)')
        if fn:
            try:
                count = self.export_notes_to_file(fn)
                QtWidgets.QMessageBox.information(self, 'Exported', f'Successfully exported {count} notes.')
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, 'Export Error', f'Failed to export notes: {e}')
