"""
Annotation Timeline Dock Widget.
Multi-track timeline with draggable activity masks across Act 0/1/2 tracks,
double-click activation to prevent accidental movement during scrubbing,
mask selection & deletion, horizontal-only zooming, and relative time axis.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import h5py

from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.time_axis_item import RelativeTimeAxisItem
from pysioviz.utils.time_utils import format_relative_time


# ==============================================================================
# SCRUBBER & NEIGHBOR-EDGE SNAPPING CONFIGURATION
# Tune this threshold (in seconds) to adjust how close a dragged edge or window
# must be to snap magnetically to the playback scrubber line or neighboring edges.
# ==============================================================================
SCRUBBER_SNAP_THRESHOLD_S: float = 0.1  # In seconds (e.g. 0.25, 0.5, 1.0)


def _find_closest_snap(
    value: float,
    targets: List[float],
    threshold_s: float,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Return `(snapped_value, distance)` for the nearest valid target within `threshold_s`."""
    if threshold_s <= 0.0:
        return None
    best_target: Optional[float] = None
    best_dist = float('inf')
    for target in targets:
        if not math.isfinite(target):
            continue
        if min_val is not None and target < min_val:
            continue
        if max_val is not None and target > max_val:
            continue
        dist = abs(value - target)
        if dist <= threshold_s and dist < best_dist:
            best_dist = dist
            best_target = target
    if best_target is None:
        return None
    return best_target, best_dist


def _snap_window_bounds(
    start_rel_s: float,
    dur_s: float,
    targets: List[float],
    threshold_s: float,
    max_total_dur: Optional[float] = None,
) -> Tuple[float, float]:
    """Snap either end of a translated window to the nearest target while preserving duration."""
    end_rel_s = start_rel_s + dur_s
    has_cap = max_total_dur is not None and max_total_dur > 0.0
    max_start = max(0.0, max_total_dur - dur_s) if has_cap else None
    max_end = max_total_dur if has_cap else None

    start_snap = _find_closest_snap(start_rel_s, targets, threshold_s, min_val=0.0, max_val=max_start)
    end_snap = _find_closest_snap(end_rel_s, targets, threshold_s, min_val=dur_s, max_val=max_end)

    if start_snap is not None and (end_snap is None or start_snap[1] <= end_snap[1]):
        snapped_start = start_snap[0]
        return snapped_start, snapped_start + dur_s
    if end_snap is not None:
        snapped_end = end_snap[0]
        return snapped_end - dur_s, snapped_end
    return start_rel_s, end_rel_s

TIMELINE_Y_MIN: float = -0.5
TIMELINE_Y_MAX: float = 2.5

NOTE_SPAN_Z_VALUE: float = -10.0
TRACK_DIVIDER_Z_VALUE: float = -2.0
ACTIVITY_MASK_Z_VALUE: float = 10.0
NOTE_HANDLE_Z_VALUE: float = 15.0
SCRUBBER_Z_VALUE: float = 20.0

NOTE_MIN_WINDOW_S: float = 0.05


# Default activity classes from pysioviz
# TODO: replace with a file that specifies all the transitions
DEFAULT_ACTIVITIES = [
    'Transition',
    'Standing',
    'Walking',
    'Sitting',
    'Sitting Down',
    'Standing Up',
    'Stair Ascent',
    'Stair Descent',
    'Slope Ascent',
    'Slope Descent',
    'Step Over',
    'Cross Country',
    'Box Pickup',
    'Box Putdown',
    'Slalom',
    'Slalom Left Turn',
    'Slalom Right Turn',
    'Standing Turn Left',
    'Standing Turn Right',
    'Radius Turn Left',
    'Radius Turn Right',
]

COLOR_PALETTE = [
    '#38bdf8',  # Sky Blue
    '#4ade80',  # Green
    '#fbbf24',  # Amber
    '#f87171',  # Red
    '#c084fc',  # Purple
    '#fb923c',  # Orange
    '#2dd4bf',  # Teal
    '#f472b6',  # Pink
    '#a3e635',  # Lime
    '#818cf8',  # Indigo
]


class ActivityMaskItem(pg.GraphicsObject):
    """Interactive activity segmentation mask confined to GT 0/1/2 tracks.

    Single-click selects and highlights for inspection/deletion.
    Double-click activates dragging (horizontally in time and vertically between tracks GT 0/1/2).
    """

    sigSelected = QtCore.pyqtSignal(object)
    sigChanged = QtCore.pyqtSignal(object)
    sigDeleted = QtCore.pyqtSignal(object)

    def __init__(
        self,
        label: str,
        start_rel_s: float,
        end_rel_s: float,
        row: int = 0,
        color: str = '#38bdf8',
        scrubber_getter: Optional[Callable[[], float]] = None,
        snap_targets_getter: Optional[Callable[['ActivityMaskItem'], List[float]]] = None,
        snap_threshold_s: float = SCRUBBER_SNAP_THRESHOLD_S,
        parent: Optional[QtCore.QObject] = None,
    ):
        super().__init__()
        self.label = label
        self.start_rel_s = max(0.0, float(start_rel_s))
        self.end_rel_s = max(self.start_rel_s + 0.1, float(end_rel_s))
        self.row = max(0, min(2, int(row)))
        self.color = QtGui.QColor(color)
        self.scrubber_getter = scrubber_getter
        self.snap_targets_getter = snap_targets_getter
        self.snap_threshold_s = float(snap_threshold_s)
        self.is_active = False  # True when double-clicked for dragging
        self.is_selected = False  # True when selected for inspection

        self._drag_mode: Optional[str] = None
        self._drag_start_pos: Optional[QtCore.QPointF] = None
        self._orig_start = self.start_rel_s
        self._orig_end = self.end_rel_s
        self._orig_row = self.row
        self.setAcceptHoverEvents(True)
        self.setZValue(ACTIVITY_MASK_Z_VALUE)

    def boundingRect(self) -> QtCore.QRectF:
        """Data coordinates bounding rect."""
        w = max(0.05, self.end_rel_s - self.start_rel_s)
        return QtCore.QRectF(self.start_rel_s, self.row - 0.35, w, 0.70)

    def set_active(self, active: bool):
        if self.is_active != active:
            self.is_active = active
            if active:
                self.is_selected = True
            self.prepareGeometryChange()
            self.update()
            if active:
                self.sigSelected.emit(self)

    def set_selected(self, selected: bool):
        if self.is_selected != selected or (not selected and self.is_active):
            self.is_selected = selected
            if not selected:
                self.is_active = False
            self.prepareGeometryChange()
            self.update()

    def mousePressEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            ev.accept()
            self.set_selected(True)
            self.sigSelected.emit(self)
            if self.is_active:
                rect = self.boundingRect()
                pos = ev.pos()
                margin = max(0.1, rect.width() * 0.10)
                if abs(pos.x() - rect.left()) < margin:
                    self._drag_mode = 'left'
                elif abs(pos.x() - rect.right()) < margin:
                    self._drag_mode = 'right'
                else:
                    self._drag_mode = 'move'
                self._drag_start_pos = pos
                self._orig_start = self.start_rel_s
                self._orig_end = self.end_rel_s
                self._orig_row = self.row
        else:
            super().mousePressEvent(ev)

    def mouseDoubleClickEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            self.set_active(True)
            rect = self.boundingRect()
            pos = ev.pos()
            margin = max(0.1, rect.width() * 0.10)
            if abs(pos.x() - rect.left()) < margin:
                self._drag_mode = 'left'
            elif abs(pos.x() - rect.right()) < margin:
                self._drag_mode = 'right'
            else:
                self._drag_mode = 'move'
            self._drag_start_pos = pos
            self._orig_start = self.start_rel_s
            self._orig_end = self.end_rel_s
            self._orig_row = self.row
            ev.accept()
        else:
            super().mouseDoubleClickEvent(ev)

    def _collect_snap_targets(self) -> List[float]:
        """Collect scrubber and neighboring annotation edge positions in relative seconds."""
        targets: List[float] = []
        if self.scrubber_getter is not None:
            targets.append(float(self.scrubber_getter()))
        if self.snap_targets_getter is not None:
            targets.extend(self.snap_targets_getter(self))
        return targets

    def mouseMoveEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if self.is_active and self._drag_mode is not None and self._drag_start_pos is not None:
            delta = ev.pos() - self._drag_start_pos
            self.prepareGeometryChange()
            targets = self._collect_snap_targets()
            if self._drag_mode == 'move':
                dx = delta.x()
                dy = delta.y()
                dur = max(0.1, self._orig_end - self._orig_start)
                raw_start = max(0.0, self._orig_start + dx)
                self.start_rel_s, self.end_rel_s = _snap_window_bounds(
                    raw_start,
                    dur,
                    targets,
                    self.snap_threshold_s,
                )
                new_row = round(self._orig_row + dy)
                self.row = max(0, min(2, new_row))
            elif self._drag_mode == 'left':
                new_start = self._orig_start + delta.x()
                snap = _find_closest_snap(
                    new_start,
                    targets,
                    self.snap_threshold_s,
                    min_val=0.0,
                    max_val=self.end_rel_s - 0.1,
                )
                if snap is not None:
                    new_start = snap[0]
                self.start_rel_s = min(max(0.0, new_start), self.end_rel_s - 0.1)
            elif self._drag_mode == 'right':
                new_end = self._orig_end + delta.x()
                snap = _find_closest_snap(
                    new_end,
                    targets,
                    self.snap_threshold_s,
                    min_val=self.start_rel_s + 0.1,
                )
                if snap is not None:
                    new_end = snap[0]
                self.end_rel_s = max(new_end, self.start_rel_s + 0.1)
            self.update()
            self.sigChanged.emit(self)
            ev.accept()
        else:
            ev.ignore()

    def mouseReleaseEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if self._drag_mode is not None:
            self._drag_mode = None
            self._drag_start_pos = None
            self.sigChanged.emit(self)
        ev.accept()

    def paint(self, painter: QtGui.QPainter, option, widget):
        rect = self.boundingRect()
        fill_color = QtGui.QColor(self.color)
        fill_color.setAlpha(180 if self.is_active else (135 if self.is_selected else 90))
        painter.fillRect(rect, fill_color)

        pen = QtGui.QPen()
        pen.setCosmetic(True)
        if self.is_active:
            pen.setColor(QtGui.QColor('#ffffff'))
            pen.setWidth(2)
            pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        elif self.is_selected:
            pen.setColor(QtGui.QColor('#ffffff'))
            pen.setWidth(2)
            pen.setStyle(QtCore.Qt.PenStyle.SolidLine)
        else:
            pen.setColor(QtGui.QColor(self.color).lighter(125))
            pen.setWidth(1)
            pen.setStyle(QtCore.Qt.PenStyle.SolidLine)
        painter.setPen(pen)
        painter.drawRect(rect)

        # Draw Label Text in device pixel coordinates to avoid anisotropic scaling artifacts
        painter.save()
        rect_px = painter.transform().mapRect(rect)
        painter.resetTransform()
        if rect_px.width() > 16 and rect_px.height() > 8:
            painter.setPen(QtGui.QColor('#ffffff'))
            font = QtGui.QFont('Segoe UI', 8)
            font.setBold(True)
            painter.setFont(font)
            text_rect = rect_px.adjusted(6, 2, -6, -2)
            if self.is_active:
                time_str = f' [{format_relative_time(self.start_rel_s)} - {format_relative_time(self.end_rel_s)}]'
                full_text = f'{self.label}{time_str}'
            else:
                full_text = self.label
            fm = QtGui.QFontMetrics(font)
            elided = fm.elidedText(full_text, QtCore.Qt.TextElideMode.ElideRight, int(max(10, text_rect.width())))
            painter.drawText(
                text_rect,
                QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                elided,
            )
        painter.restore()


@dataclass
class ActivityInterval:
    label: str
    start_toa_s: float
    end_toa_s: float
    row: int
    mask_item: Optional[ActivityMaskItem] = None


class NoteSpanItem(pg.GraphicsObject):
    """Opaque yellow note highlight spanning vertically across all three tracks behind annotations.

    Window notes render a filled opaque yellow rectangle across [TIMELINE_Y_MIN, TIMELINE_Y_MAX].
    Event notes (end_rel_s is None) render a vertical opaque yellow line across all three tracks.
    When activated (after double-clicking either triangle handle), dragging a Window span body
    translates the entire note horizontally while preserving duration.
    """

    sigMoved = QtCore.pyqtSignal(str, float, float)
    sigMoveFinished = QtCore.pyqtSignal(str, float, float)

    def __init__(
        self,
        note_id: str,
        start_rel_s: float,
        end_rel_s: Optional[float] = None,
        tag: str = '',
        text: str = '',
        duration_getter: Optional[Callable[[], float]] = None,
        scrubber_getter: Optional[Callable[[], float]] = None,
        snap_targets_getter: Optional[Callable[[str], List[float]]] = None,
        snap_threshold_s: float = SCRUBBER_SNAP_THRESHOLD_S,
    ):
        super().__init__()
        self.note_id = note_id
        self.start_rel_s = float(start_rel_s)
        self.end_rel_s = float(end_rel_s) if end_rel_s is not None else None
        self.tag = tag
        self.text = text
        self.duration_getter = duration_getter
        self.scrubber_getter = scrubber_getter
        self.snap_targets_getter = snap_targets_getter
        self.snap_threshold_s = float(snap_threshold_s)
        self.is_selected = False
        self.is_active = False

        self._is_dragging = False
        self._drag_start_x = 0.0
        self._orig_start = self.start_rel_s
        self._orig_end = self.end_rel_s if self.end_rel_s is not None else self.start_rel_s
        self.setZValue(NOTE_SPAN_Z_VALUE)

    def set_span(self, start_rel_s: float, end_rel_s: Optional[float]):
        self.prepareGeometryChange()
        self.start_rel_s = float(start_rel_s)
        self.end_rel_s = float(end_rel_s) if end_rel_s is not None else None
        self.update()

    def set_selected(self, selected: bool):
        if self.is_selected != selected or (not selected and self.is_active):
            self.is_selected = selected
            if not selected:
                self.is_active = False
            self.update()

    def set_active(self, active: bool):
        if self.is_active != active:
            self.is_active = active
            if active:
                self.is_selected = True
            self.update()

    def boundingRect(self) -> QtCore.QRectF:
        height = TIMELINE_Y_MAX - TIMELINE_Y_MIN
        if self.end_rel_s is not None:
            width = max(1e-4, self.end_rel_s - self.start_rel_s)
            return QtCore.QRectF(self.start_rel_s, TIMELINE_Y_MIN, width, height)
        return QtCore.QRectF(self.start_rel_s - 0.05, TIMELINE_Y_MIN, 0.10, height)

    def mousePressEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton and self.is_active and self.end_rel_s is not None:
            self._is_dragging = True
            self._drag_start_x = float(ev.pos().x())
            self._orig_start = self.start_rel_s
            self._orig_end = self.end_rel_s
            ev.accept()
        else:
            ev.ignore()

    def _collect_snap_targets(self) -> List[float]:
        """Collect scrubber and neighboring note edge positions in relative seconds."""
        targets: List[float] = []
        if self.scrubber_getter is not None:
            targets.append(float(self.scrubber_getter()))
        if self.snap_targets_getter is not None:
            targets.extend(self.snap_targets_getter(self.note_id))
        return targets

    def mouseMoveEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if self._is_dragging and self.is_active and self.end_rel_s is not None:
            dx = float(ev.pos().x()) - self._drag_start_x
            dur = max(NOTE_MIN_WINDOW_S, self._orig_end - self._orig_start)
            new_start = max(0.0, self._orig_start + dx)
            max_dur = self.duration_getter() if self.duration_getter is not None else 0.0
            if max_dur > 0.0:
                new_start = min(new_start, max(0.0, max_dur - dur))
            new_start, new_end = _snap_window_bounds(
                new_start,
                dur,
                self._collect_snap_targets(),
                self.snap_threshold_s,
                max_total_dur=max_dur if max_dur > 0.0 else None,
            )
            self.set_span(new_start, new_end)
            self.sigMoved.emit(self.note_id, new_start, new_end)
            ev.accept()
        else:
            ev.ignore()

    def mouseReleaseEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if self._is_dragging:
            self._is_dragging = False
            if self.end_rel_s is not None:
                self.sigMoveFinished.emit(self.note_id, self.start_rel_s, self.end_rel_s)
            ev.accept()
        else:
            ev.ignore()

    def paint(self, painter: QtGui.QPainter, option, widget):
        if self.end_rel_s is not None:
            rect = self.boundingRect()
            # Translucent yellow highlight (~20% opacity) covering all three annotation tracks behind masks
            fill_color = QtGui.QColor('#facc15' if (self.is_active or self.is_selected) else '#eab308')
            fill_color.setAlpha(50 if (self.is_active or self.is_selected) else 25)
            painter.fillRect(rect, fill_color)

            pen = QtGui.QPen()
            pen.setCosmetic(True)
            if self.is_active:
                pen.setColor(QtGui.QColor('#ffffff'))
                pen.setWidth(2)
                pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            elif self.is_selected:
                pen.setColor(QtGui.QColor('#fef08a'))
                pen.setWidth(2)
                pen.setStyle(QtCore.Qt.PenStyle.SolidLine)
            else:
                pen.setColor(QtGui.QColor('#ca8a04'))
                pen.setWidth(1)
                pen.setStyle(QtCore.Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawRect(rect)
        else:
            pen = QtGui.QPen()
            pen.setCosmetic(True)
            if self.is_active:
                pen.setColor(QtGui.QColor('#fef08a'))
                pen.setWidth(3)
                pen.setStyle(QtCore.Qt.PenStyle.DashLine)
            elif self.is_selected:
                pen.setColor(QtGui.QColor('#fef08a'))
                pen.setWidth(3)
                pen.setStyle(QtCore.Qt.PenStyle.SolidLine)
            else:
                pen.setColor(QtGui.QColor('#facc15'))
                pen.setWidth(2)
                pen.setStyle(QtCore.Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawLine(
                QtCore.QPointF(self.start_rel_s, TIMELINE_Y_MIN),
                QtCore.QPointF(self.start_rel_s, TIMELINE_Y_MAX),
            )


class NoteHandleItem(pg.GraphicsObject):
    """Equilateral downward-pointing triangle handle at the top of the timeline widget.

    Uses ItemIgnoresTransformations so the triangle remains a crisp equilateral triangle
    in device pixels regardless of horizontal timeline zoom. Double-clicking either end
    activates horizontal dragging to refine time alignment.
    """

    sigSelected = QtCore.pyqtSignal(str)
    sigActivated = QtCore.pyqtSignal(str, str)
    sigDragged = QtCore.pyqtSignal(str, str, float, bool)
    sigDragFinished = QtCore.pyqtSignal(str)

    BASE_SIDE_PX: float = 12.0
    ACTIVE_SIDE_PX: float = 14.0

    def __init__(
        self,
        note_id: str,
        role: str,
        rel_s: float,
        view_box: pg.ViewBox,
        scrubber_getter: Optional[Callable[[], float]] = None,
        snap_targets_getter: Optional[Callable[[str], List[float]]] = None,
        snap_threshold_s: float = SCRUBBER_SNAP_THRESHOLD_S,
    ):
        super().__init__()
        self.note_id = note_id
        self.role = role  # 'start', 'end', or 'event'
        self.rel_s = float(rel_s)
        self.view_box = view_box
        self.scrubber_getter = scrubber_getter
        self.snap_targets_getter = snap_targets_getter
        self.snap_threshold_s = float(snap_threshold_s)

        self.is_selected = False
        self.is_active = False
        self._is_hovered = False
        self._is_dragging = False

        self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(NOTE_HANDLE_Z_VALUE)
        self.setPos(self.rel_s, TIMELINE_Y_MAX)

    def triangle_polygon(self, side_px: Optional[float] = None) -> QtGui.QPolygonF:
        """Return the downward-pointing equilateral triangle vertices in local pixel coords."""
        s = side_px if side_px is not None else (
            self.ACTIVE_SIDE_PX if (self.is_active or self._is_hovered) else self.BASE_SIDE_PX
        )
        half = s / 2.0
        height = s * math.sqrt(3.0) / 2.0
        return QtGui.QPolygonF(
            [
                QtCore.QPointF(-half, 0.0),
                QtCore.QPointF(half, 0.0),
                QtCore.QPointF(0.0, height),
            ]
        )

    def set_rel_s(self, rel_s: float):
        self.rel_s = float(rel_s)
        self.setPos(self.rel_s, TIMELINE_Y_MAX)

    def set_selected(self, selected: bool):
        if self.is_selected != selected or (not selected and self.is_active):
            self.is_selected = selected
            if not selected:
                self.is_active = False
                self._is_dragging = False
            self.update()

    def set_active(self, active: bool):
        if self.is_active != active:
            self.is_active = active
            if active:
                self.is_selected = True
            else:
                self._is_dragging = False
            self.update()

    def boundingRect(self) -> QtCore.QRectF:
        return QtCore.QRectF(-9.0, -2.0, 18.0, 18.0)

    def hoverEnterEvent(self, ev):
        self._is_hovered = True
        self.setCursor(QtCore.Qt.CursorShape.SizeHorCursor if self.is_active else QtCore.Qt.CursorShape.PointingHandCursor)
        self.update()
        super().hoverEnterEvent(ev)

    def hoverLeaveEvent(self, ev):
        self._is_hovered = False
        self.unsetCursor()
        self.update()
        super().hoverLeaveEvent(ev)

    def mousePressEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            ev.accept()
            self.sigSelected.emit(self.note_id)
            if self.is_active:
                self._is_dragging = True
        else:
            super().mousePressEvent(ev)

    def mouseDoubleClickEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            ev.accept()
            self.sigActivated.emit(self.note_id, self.role)
            self._is_dragging = True
            self.setCursor(QtCore.Qt.CursorShape.SizeHorCursor)
        else:
            super().mouseDoubleClickEvent(ev)

    def drag_to_rel_x(self, target_rel_x: float, move_whole: bool = False):
        """Move this handle to target_rel_x (with scrubber & neighbor snapping) when active."""
        if not self.is_active:
            return
        x = float(target_rel_x)
        if not move_whole and self.snap_threshold_s > 0:
            targets: List[float] = []
            if self.scrubber_getter is not None:
                targets.append(float(self.scrubber_getter()))
            if self.snap_targets_getter is not None:
                targets.extend(self.snap_targets_getter(self.note_id))
            snap = _find_closest_snap(x, targets, self.snap_threshold_s)
            if snap is not None:
                x = snap[0]
        self.sigDragged.emit(self.note_id, self.role, x, move_whole)

    def mouseMoveEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if self.is_active and self._is_dragging:
            view_pos = self.view_box.mapSceneToView(ev.scenePos())
            shift_held = bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
            self.drag_to_rel_x(float(view_pos.x()), move_whole=shift_held)
            ev.accept()
        else:
            ev.ignore()

    def mouseReleaseEvent(self, ev: QtWidgets.QGraphicsSceneMouseEvent):
        if self._is_dragging:
            self._is_dragging = False
            self.sigDragFinished.emit(self.note_id)
            ev.accept()
        else:
            super().mouseReleaseEvent(ev)

    def paint(self, painter: QtGui.QPainter, option, widget):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        poly = self.triangle_polygon()

        if self.is_active:
            fill = QtGui.QColor('#fef08a')
            outline = QtGui.QColor('#ffffff')
            width = 2.0
        elif self.is_selected or self._is_hovered:
            fill = QtGui.QColor('#fde047')
            outline = QtGui.QColor('#ffffff')
            width = 1.5
        else:
            fill = QtGui.QColor('#facc15')
            outline = QtGui.QColor('#1e293b')
            width = 1.2

        painter.setBrush(QtGui.QBrush(fill))
        painter.setPen(QtGui.QPen(outline, width))
        painter.drawPolygon(poly)
        painter.restore()


@dataclass
class NoteTimelineOverlay:
    note_id: str
    tag: str
    text: str
    start_toa_s: float
    end_toa_s: Optional[float]
    span_item: NoteSpanItem
    start_handle: NoteHandleItem
    end_handle: Optional[NoteHandleItem] = None


class AnnotationTimelineDock(QtWidgets.QDockWidget):
    """Spanning bottom timeline dock widget with multi-track masks and controls."""

    note_timing_changed = QtCore.pyqtSignal(str, float, object)
    note_selected = QtCore.pyqtSignal(str)

    def __init__(
        self,
        playback_engine: PlaybackEngine,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__('Annotation Timeline Playback', parent)
        self.setObjectName('AnnotationTimelineDock')
        self.playback_engine = playback_engine
        self.setAllowedAreas(QtCore.Qt.DockWidgetArea.AllDockWidgetAreas)

        self._intervals: List[ActivityInterval] = []
        self._has_unsaved_changes: bool = False
        self._selected_mask: Optional[ActivityMaskItem] = None
        self._note_overlays: Dict[str, NoteTimelineOverlay] = {}
        self._selected_note_id: Optional[str] = None
        self._active_note_id: Optional[str] = None
        self._label_colors: Dict[str, str] = {}
        for i, act in enumerate(DEFAULT_ACTIVITIES):
            self._label_colors[act] = COLOR_PALETTE[i % len(COLOR_PALETTE)]

        self._is_dragging_scrubber = False

        self._build_ui()

        # Connect playback engine signals
        self.playback_engine.time_changed.connect(self._on_time_changed)
        self.playback_engine.range_changed.connect(self._on_range_changed)
        self.playback_engine.playback_state_changed.connect(self._on_playback_state_changed)
        self.playback_engine.speed_changed.connect(self._on_speed_changed)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(1200, 205)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(350, 180)

    def _build_ui(self):
        container = QtWidgets.QWidget()
        container.setStyleSheet("""
            QWidget {
                background-color: #0f1016;
                color: #f1f5f9;
            }
            QPushButton {
                background-color: #1e2230;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #334155;
                border-color: #38bdf8;
            }
            QComboBox {
                background-color: #1e2230;
                color: #f1f5f9;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 2px 6px;
                font-size: 11px;
            }
        """)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)

        # 1. Timeline Canvas (PyQtGraph) with relative time formatting
        self.time_axis = RelativeTimeAxisItem(orientation='bottom')
        self.plot_widget = pg.PlotWidget(axisItems={'bottom': self.time_axis})
        self.plot_widget.setBackground('#12131c')
        self.plot_widget.setMinimumHeight(125)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.18)
        # self.plot_widget.setLabel('bottom', 'Elapsed Experiment Time (HH:MM:SS.mmm)')

        # Lock vertical zooming / scrubbing by default; mouse wheel zooms horizontally only
        self.plot_widget.setMouseEnabled(x=True, y=False)
        self.plot_widget.getViewBox().setMouseEnabled(x=True, y=False)
        self.plot_widget.getAxis('left').setTicks([[(0, 'GT 0'), (1, 'GT 1'), (2, 'GT 2')]])
        self.plot_widget.setYRange(-0.5, 2.5, padding=0.0)  # pyrefly: ignore [bad-keyword-argument]
        self.plot_widget.setLimits(yMin=-0.5, yMax=2.5)

        # Track divider horizontal dashed lines
        line_track1 = pg.InfiniteLine(
            pos=0.5, angle=0, pen=pg.mkPen(color='#334155', width=1, style=QtCore.Qt.PenStyle.DashLine)
        )
        line_track2 = pg.InfiniteLine(
            pos=1.5, angle=0, pen=pg.mkPen(color='#334155', width=1, style=QtCore.Qt.PenStyle.DashLine)
        )
        line_track1.setZValue(TRACK_DIVIDER_Z_VALUE)
        line_track2.setZValue(TRACK_DIVIDER_Z_VALUE)
        self.plot_widget.addItem(line_track1)
        self.plot_widget.addItem(line_track2)

        # Interactive Scrubber Line
        self.scrubber_line = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=True,
            pen=pg.mkPen(color='#38bdf8', width=2.5),
            hoverPen=pg.mkPen(color='#7dd3fc', width=3.5),
        )
        self.scrubber_line.setZValue(SCRUBBER_Z_VALUE)
        self.scrubber_line.sigDragged.connect(self._on_scrubber_dragged)
        self.scrubber_line.sigPositionChangeFinished.connect(self._on_scrubber_released)
        self.plot_widget.addItem(self.scrubber_line)

        # Connect canvas clicks to clear active selection when clicking outside
        self.plot_widget.scene().sigMouseClicked.connect(self._on_scene_clicked)

        layout.addWidget(self.plot_widget, stretch=1)

        # 2. Status banner for selected mask
        self.selection_banner = QtWidgets.QLabel('Double-click any mask to select, drag across tracks, or edit.')
        self.selection_banner.setStyleSheet('color: #94a3b8; font-size: 10px; padding-left: 4px;')
        layout.addWidget(self.selection_banner)

        # 3. Control Toolbar
        controls_layout = QtWidgets.QHBoxLayout()
        controls_layout.setContentsMargins(4, 2, 4, 2)
        controls_layout.setSpacing(6)

        # Play / Pause
        self.btn_play = QtWidgets.QPushButton('▶ Play')
        self.btn_play.setStyleSheet("""
            QPushButton {
                background-color: #0284c7;
                color: white;
                font-weight: 700;
                padding: 4px 14px;
            }
            QPushButton:hover { background-color: #0369a1; }
        """)
        self.btn_play.clicked.connect(self.playback_engine.toggle_play)
        controls_layout.addWidget(self.btn_play)

        # Step Back / Step Forward buttons
        self.btn_step_back_10 = QtWidgets.QPushButton('⏮ -10f')
        self.btn_step_back_10.clicked.connect(lambda: self.playback_engine.step_backward(10))
        controls_layout.addWidget(self.btn_step_back_10)

        self.btn_step_back = QtWidgets.QPushButton('◀ -1f')
        self.btn_step_back.clicked.connect(lambda: self.playback_engine.step_backward(1))
        controls_layout.addWidget(self.btn_step_back)

        self.btn_step_fwd = QtWidgets.QPushButton('+1f ▶')
        self.btn_step_fwd.clicked.connect(lambda: self.playback_engine.step_forward(1))
        controls_layout.addWidget(self.btn_step_fwd)

        self.btn_step_fwd_10 = QtWidgets.QPushButton('+10f ⏭')
        self.btn_step_fwd_10.clicked.connect(lambda: self.playback_engine.step_forward(10))
        controls_layout.addWidget(self.btn_step_fwd_10)

        # Speed Selector
        speed_label = QtWidgets.QLabel('Speed:')
        speed_label.setStyleSheet('color: #94a3b8; font-size: 11px;')
        controls_layout.addWidget(speed_label)

        self.speed_combo = QtWidgets.QComboBox()
        self.speed_combo.addItems(['0.25x', '0.5x', '1.0x', '1.5x', '2.0x', '4.0x'])
        self.speed_combo.setCurrentText('1.0x')
        self.speed_combo.currentTextChanged.connect(self._on_speed_combo_changed)
        controls_layout.addWidget(self.speed_combo)

        # Current Timestamp & Time display
        self.time_display = QtWidgets.QLabel('00:00:00.000')
        self.time_display.setStyleSheet("""
            QLabel {
                font-family: Consolas, monospace;
                font-weight: 700;
                font-size: 11px;
                color: #38bdf8;
                background-color: #161822;
                border: 1px solid #282a36;
                border-radius: 4px;
                padding: 3px 8px;
            }
        """)
        controls_layout.addWidget(self.time_display)

        controls_layout.addStretch()

        # Activity Annotation Creator
        act_label = QtWidgets.QLabel('Activity:')
        act_label.setStyleSheet('color: #94a3b8; font-size: 11px;')
        controls_layout.addWidget(act_label)

        self.activity_combo = QtWidgets.QComboBox()
        self.activity_combo.addItems(DEFAULT_ACTIVITIES)
        controls_layout.addWidget(self.activity_combo)

        track_label = QtWidgets.QLabel('Track:')
        track_label.setStyleSheet('color: #94a3b8; font-size: 11px;')
        controls_layout.addWidget(track_label)

        self.track_combo = QtWidgets.QComboBox()
        self.track_combo.addItems(['GT 0', 'GT 1', 'GT 2'])
        controls_layout.addWidget(self.track_combo)

        self.btn_add_interval = QtWidgets.QPushButton('➕ Add Mask')
        self.btn_add_interval.setStyleSheet("""
            QPushButton {
                background-color: #10b981;
                color: white;
                font-weight: bold;
                padding: 3px 10px;
            }
            QPushButton:hover { background-color: #059669; }
        """)
        self.btn_add_interval.clicked.connect(self._on_add_interval)
        controls_layout.addWidget(self.btn_add_interval)

        # Delete Selected Mask Button
        self.btn_delete_mask = QtWidgets.QPushButton('🗑️ Delete Mask')
        self.btn_delete_mask.setEnabled(False)
        self.btn_delete_mask.setStyleSheet("""
            QPushButton {
                background-color: #7f1d1d;
                color: #fca5a5;
                font-weight: bold;
                padding: 3px 10px;
            }
            QPushButton:hover { background-color: #991b1b; color: white; }
            QPushButton:disabled { background-color: #1e2230; color: #475569; border-color: #334155; }
        """)
        self.btn_delete_mask.clicked.connect(self._on_delete_selected_mask)
        controls_layout.addWidget(self.btn_delete_mask)

        # Save / Load Annotations
        self.btn_save = QtWidgets.QPushButton('💾 Save')
        self.btn_save.clicked.connect(self._on_save_hdf5)
        controls_layout.addWidget(self.btn_save)

        self.btn_load = QtWidgets.QPushButton('📂 Load')
        self.btn_load.clicked.connect(self._on_load_hdf5)
        controls_layout.addWidget(self.btn_load)

        layout.addLayout(controls_layout)
        self.setWidget(container)

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        """Allow deleting selected mask via Delete or Backspace key."""
        if event.key() in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
            if self._selected_mask is not None:
                self._on_delete_selected_mask()
                event.accept()
                return
        super().keyPressEvent(event)

    def _on_scene_clicked(self, event):
        """Deselect active mask/note on empty space click, or jump scrubber on double-click."""
        pos = event.scenePos()
        vb = self.plot_widget.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return

        items = self.plot_widget.scene().items(pos)
        has_mask = any(isinstance(it, ActivityMaskItem) for it in items)
        has_note_handle = any(isinstance(it, NoteHandleItem) for it in items)
        has_active_note_span = any(isinstance(it, NoteSpanItem) and it.is_active for it in items)

        if not has_mask and not has_note_handle and not has_active_note_span:
            # Deselect active mask
            if self._selected_mask is not None:
                self._selected_mask.set_selected(False)
                self._selected_mask.set_active(False)
                self._selected_mask = None
                self.btn_delete_mask.setEnabled(False)
                self.selection_banner.setText('Double-click any mask or note triangle to edit.')

            # Deselect active/selected note
            if self._selected_note_id is not None or self._active_note_id is not None:
                self._clear_note_selection()
                self.selection_banner.setText('Double-click any mask or note triangle to edit.')

            # Jump scrubber on double-clicking empty timeline space
            if event.double() and event.button() == QtCore.Qt.MouseButton.LeftButton:
                view_pos = vb.mapSceneToView(pos)
                target_rel_s = view_pos.x()
                duration_s = max(0.0, self.playback_engine.max_toa_s - self.playback_engine.min_toa_s)
                clamped_rel_s = max(0.0, min(duration_s, float(target_rel_s)))
                target_toa_s = self.playback_engine.min_toa_s + clamped_rel_s

                self.scrubber_line.setValue(clamped_rel_s)
                self.playback_engine.set_time(target_toa_s)
                event.accept()

    def _on_mask_selected(self, mask: ActivityMaskItem):
        """Handle mask activation and display its boundary parameters."""
        if self._selected_note_id is not None or self._active_note_id is not None:
            self._clear_note_selection()

        if self._selected_mask is not None and self._selected_mask != mask:
            self._selected_mask.set_selected(False)
            self._selected_mask.set_active(False)

        self._selected_mask = mask
        mask.set_selected(True)
        self.btn_delete_mask.setEnabled(True)
        dur = mask.end_rel_s - mask.start_rel_s
        edit_tag = ' [ACTIVE DRAG]' if mask.is_active else ''
        self.selection_banner.setText(
            f'Selected: {mask.label} [Track GT {mask.row}]{edit_tag} | '
            f'Start: {format_relative_time(mask.start_rel_s)} | '
            f'End: {format_relative_time(mask.end_rel_s)} | '
            f'Duration: {dur:.3f}s'
        )

    @property
    def has_unsaved_changes(self) -> bool:
        """Return True if annotation masks have been modified since last save/load."""
        return self._has_unsaved_changes and bool(self._intervals)

    def _on_mask_changed(self, mask: ActivityMaskItem):
        """Update synchronized ActivityInterval records when mask moves or changes tracks."""
        for inv in self._intervals:
            if inv.mask_item == mask:
                new_start = self.playback_engine.min_toa_s + mask.start_rel_s
                new_end = self.playback_engine.min_toa_s + mask.end_rel_s
                if inv.start_toa_s != new_start or inv.end_toa_s != new_end or inv.row != mask.row:
                    inv.start_toa_s = new_start
                    inv.end_toa_s = new_end
                    inv.row = mask.row
                    self._has_unsaved_changes = True
                break
        self._on_mask_selected(mask)

    def _on_delete_selected_mask(self):
        """Delete currently active annotation mask."""
        if self._selected_mask is not None:
            mask = self._selected_mask
            self.plot_widget.removeItem(mask)
            self._intervals = [inv for inv in self._intervals if inv.mask_item != mask]
            self._has_unsaved_changes = bool(self._intervals)
            self._selected_mask = None
            self.btn_delete_mask.setEnabled(False)
            self.selection_banner.setText('Annotation mask deleted.')

    def _on_scrubber_dragged(self):
        """Throttled sweeping callback during active mouse scrubbing."""
        if not self._is_dragging_scrubber:
            self._is_dragging_scrubber = True
            self.playback_engine.start_scrubbing()

        rel_pos = self.scrubber_line.value()
        target_toa_s = self.playback_engine.min_toa_s + rel_pos
        self.playback_engine.scrub_to(target_toa_s)

    def _on_scrubber_released(self):
        """Called when user releases scrubber line."""
        self._is_dragging_scrubber = False
        rel_pos = self.scrubber_line.value()
        target_toa_s = self.playback_engine.min_toa_s + rel_pos
        self.playback_engine.finish_scrubbing(target_toa_s)

    def _on_time_changed(self, current_toa_s: float):
        """Update scrubber position and readout with relative time."""
        t0 = self.playback_engine.min_toa_s
        rel_s = max(0.0, current_toa_s - t0) if t0 > 0 else 0.0

        if not self._is_dragging_scrubber:
            self.scrubber_line.setValue(rel_s)

        time_str = format_relative_time(rel_s)
        self.time_display.setText(f'{time_str} (ToA: {current_toa_s:.3f}s)')

    def _on_range_changed(self, min_toa_s: float, max_toa_s: float):
        """Update timeline X limits relative to experiment start time (t0 = 0.0)."""
        duration_s = max(1.0, max_toa_s - min_toa_s)
        self.plot_widget.setXRange(0.0, duration_s, padding=0.01)  # pyrefly: ignore [bad-keyword-argument]
        self.plot_widget.setLimits(xMin=0.0, xMax=duration_s)
        self._refresh_note_positions()

    # ------------------------------------------------------------------
    # Experiment Note Timeline Overlays (opaque yellow spans + top arrows)
    # ------------------------------------------------------------------

    def _timeline_duration_s(self) -> float:
        return max(1.0, self.playback_engine.max_toa_s - self.playback_engine.min_toa_s)

    def _toa_to_render_rel_s(self, toa_s: float, is_end: bool = False) -> float:
        """Map an absolute ToA (including -inf / +inf) to a finite render coordinate on the timeline."""
        val = float(toa_s)
        dur = self._timeline_duration_s()
        if math.isinf(val):
            return 0.0 if val < 0 else dur
        if math.isnan(val):
            return dur if is_end else 0.0
        return val - self.playback_engine.min_toa_s

    def _toa_to_display_rel_s(self, toa_s: float) -> float:
        """Map an absolute ToA to relative seconds for display, preserving -inf / +inf."""
        val = float(toa_s)
        if not math.isfinite(val):
            return val
        return val - self.playback_engine.min_toa_s

    def _note_tooltip(self, tag: str, text: str, start_display_rel: float, end_display_rel: Optional[float]) -> str:
        preview = text if len(text) <= 80 else f'{text[:77]}...'
        if end_display_rel is not None:
            span = f'{format_relative_time(start_display_rel)} – {format_relative_time(end_display_rel)}'
            return f'[{tag}] {span}\n{preview}\n(Double-click triangle to drag; Shift+drag or drag span to move)'
        return f'[{tag}] {format_relative_time(start_display_rel)}\n{preview}\n(Double-click triangle to drag)'

    def _get_mask_snap_targets(self, active_mask: ActivityMaskItem) -> List[float]:
        """Return neighboring activity mask edge positions in relative seconds."""
        targets: List[float] = []
        for inv in self._intervals:
            mask = inv.mask_item
            if mask is not None and mask is not active_mask:
                targets.append(mask.start_rel_s)
                targets.append(mask.end_rel_s)
        return targets

    def _get_note_snap_targets(self, active_note_id: str) -> List[float]:
        """Return neighboring note edge positions in relative seconds."""
        targets: List[float] = []
        for nid, ov in self._note_overlays.items():
            if nid == active_note_id:
                continue
            if math.isfinite(ov.start_toa_s):
                targets.append(ov.span_item.start_rel_s)
            if ov.end_toa_s is not None and math.isfinite(ov.end_toa_s):
                targets.append(ov.span_item.end_rel_s)
        return targets

    def _create_note_handle(self, note_id: str, role: str, rel_s: float, tooltip: str) -> NoteHandleItem:
        handle = NoteHandleItem(
            note_id=note_id,
            role=role,
            rel_s=rel_s,
            view_box=self.plot_widget.getViewBox(),
            scrubber_getter=lambda: float(self.scrubber_line.value()),
            snap_targets_getter=self._get_note_snap_targets,
            snap_threshold_s=SCRUBBER_SNAP_THRESHOLD_S,
        )
        handle.setToolTip(tooltip)
        handle.sigSelected.connect(self._on_note_handle_selected)
        handle.sigActivated.connect(self._on_note_handle_activated)
        handle.sigDragged.connect(self._on_note_handle_dragged)
        handle.sigDragFinished.connect(self._on_note_drag_finished)
        self.plot_widget.addItem(handle)
        return handle

    def _remove_overlay_items(self, ov: NoteTimelineOverlay):
        self.plot_widget.removeItem(ov.span_item)
        self.plot_widget.removeItem(ov.start_handle)
        if ov.end_handle is not None:
            self.plot_widget.removeItem(ov.end_handle)

    def set_notes(self, notes: list):
        """Replace all note timeline overlays with the provided list of NaturalLanguageNote objects."""
        for ov in list(self._note_overlays.values()):
            self._remove_overlay_items(ov)
        self._note_overlays.clear()
        self._selected_note_id = None
        self._active_note_id = None
        for note in notes:
            self.add_or_update_note(note)

    def add_or_update_note(self, note):
        """Add a new note overlay or update an existing one on the timeline."""
        start_toa = float(note.start_toa_s)
        end_toa = float(note.end_toa_s) if note.end_toa_s is not None else None
        start_rel_s = self._toa_to_render_rel_s(start_toa, is_end=False)
        end_rel_s = self._toa_to_render_rel_s(end_toa, is_end=True) if end_toa is not None else None
        start_disp = self._toa_to_display_rel_s(start_toa)
        end_disp = self._toa_to_display_rel_s(end_toa) if end_toa is not None else None
        tooltip = self._note_tooltip(note.tag, note.text, start_disp, end_disp)

        existing = self._note_overlays.get(note.note_id)
        if existing is not None:
            existing.tag = note.tag
            existing.text = note.text
            existing.start_toa_s = start_toa
            existing.end_toa_s = end_toa
            existing.span_item.tag = note.tag
            existing.span_item.text = note.text
            existing.span_item.set_span(start_rel_s, end_rel_s)

            existing.start_handle.role = 'start' if end_rel_s is not None else 'event'
            existing.start_handle.set_rel_s(start_rel_s)
            existing.start_handle.setToolTip(tooltip)

            if end_rel_s is not None:
                if existing.end_handle is None:
                    existing.end_handle = self._create_note_handle(note.note_id, 'end', end_rel_s, tooltip)
                    existing.end_handle.set_selected(existing.start_handle.is_selected)
                    existing.end_handle.set_active(existing.start_handle.is_active)
                else:
                    existing.end_handle.set_rel_s(end_rel_s)
                    existing.end_handle.setToolTip(tooltip)
            elif existing.end_handle is not None:
                self.plot_widget.removeItem(existing.end_handle)
                existing.end_handle = None

            if self._selected_note_id == note.note_id:
                self._update_note_banner(existing)
            return

        span_item = NoteSpanItem(
            note_id=note.note_id,
            start_rel_s=start_rel_s,
            end_rel_s=end_rel_s,
            tag=note.tag,
            text=note.text,
            duration_getter=lambda: max(0.0, self.playback_engine.max_toa_s - self.playback_engine.min_toa_s),
            scrubber_getter=lambda: float(self.scrubber_line.value()),
            snap_targets_getter=self._get_note_snap_targets,
            snap_threshold_s=SCRUBBER_SNAP_THRESHOLD_S,
        )
        span_item.sigMoved.connect(self._on_note_span_moved)
        span_item.sigMoveFinished.connect(self._on_note_span_moved)
        self.plot_widget.addItem(span_item)

        start_role = 'start' if end_rel_s is not None else 'event'
        start_handle = self._create_note_handle(note.note_id, start_role, start_rel_s, tooltip)
        end_handle = (
            self._create_note_handle(note.note_id, 'end', end_rel_s, tooltip)
            if end_rel_s is not None
            else None
        )

        self._note_overlays[note.note_id] = NoteTimelineOverlay(
            note_id=note.note_id,
            tag=note.tag,
            text=note.text,
            start_toa_s=start_toa,
            end_toa_s=end_toa,
            span_item=span_item,
            start_handle=start_handle,
            end_handle=end_handle,
        )

    def remove_note(self, note_id: str):
        """Remove a note overlay from the timeline."""
        ov = self._note_overlays.pop(note_id, None)
        if ov is not None:
            self._remove_overlay_items(ov)
        if self._selected_note_id == note_id:
            self._selected_note_id = None
        if self._active_note_id == note_id:
            self._active_note_id = None

    def _refresh_note_positions(self):
        """Recompute relative coordinates of all note overlays when timeline range changes."""
        for ov in self._note_overlays.values():
            start_rel_s = self._toa_to_render_rel_s(ov.start_toa_s, is_end=False)
            end_rel_s = (
                self._toa_to_render_rel_s(ov.end_toa_s, is_end=True) if ov.end_toa_s is not None else None
            )
            ov.span_item.set_span(start_rel_s, end_rel_s)
            ov.start_handle.set_rel_s(start_rel_s)
            if ov.end_handle is not None and end_rel_s is not None:
                ov.end_handle.set_rel_s(end_rel_s)
            start_disp = self._toa_to_display_rel_s(ov.start_toa_s)
            end_disp = self._toa_to_display_rel_s(ov.end_toa_s) if ov.end_toa_s is not None else None
            tooltip = self._note_tooltip(ov.tag, ov.text, start_disp, end_disp)
            ov.start_handle.setToolTip(tooltip)
            if ov.end_handle is not None:
                ov.end_handle.setToolTip(tooltip)

    def _clear_note_selection(self):
        for ov in self._note_overlays.values():
            ov.span_item.set_selected(False)
            ov.span_item.set_active(False)
            ov.start_handle.set_selected(False)
            ov.start_handle.set_active(False)
            if ov.end_handle is not None:
                ov.end_handle.set_selected(False)
                ov.end_handle.set_active(False)
        self._selected_note_id = None
        self._active_note_id = None

    def _update_note_banner(self, ov: NoteTimelineOverlay):
        start_disp = self._toa_to_display_rel_s(ov.start_toa_s)
        edit_tag = ' [ACTIVE DRAG]' if self._active_note_id == ov.note_id else ''
        preview = ov.text if len(ov.text) <= 45 else f'{ov.text[:42]}...'
        if ov.end_toa_s is not None:
            end_disp = self._toa_to_display_rel_s(ov.end_toa_s)
            dur = ov.end_toa_s - ov.start_toa_s
            dur_str = 'inf' if math.isinf(dur) else f'{dur:.3f}s'
            self.selection_banner.setText(
                f'Selected Note [{ov.tag}]{edit_tag}: "{preview}" | '
                f'Start: {format_relative_time(start_disp)} | End: {format_relative_time(end_disp)} | '
                f'Duration: {dur_str}'
            )
        else:
            self.selection_banner.setText(
                f'Selected Event Note [{ov.tag}]{edit_tag}: "{preview}" | '
                f'Time: {format_relative_time(start_disp)}'
            )

    def select_note(self, note_id: Optional[str]):
        """Select and highlight a note overlay on the timeline (e.g. from NotesEditorDock)."""
        if self._selected_mask is not None:
            self._selected_mask.set_selected(False)
            self._selected_mask.set_active(False)
            self._selected_mask = None
            self.btn_delete_mask.setEnabled(False)

        if note_id is None or note_id not in self._note_overlays:
            self._clear_note_selection()
            return

        for nid, ov in self._note_overlays.items():
            is_target = nid == note_id
            ov.span_item.set_selected(is_target)
            ov.start_handle.set_selected(is_target)
            if ov.end_handle is not None:
                ov.end_handle.set_selected(is_target)
            if not is_target:
                ov.span_item.set_active(False)
                ov.start_handle.set_active(False)
                if ov.end_handle is not None:
                    ov.end_handle.set_active(False)

        self._selected_note_id = note_id
        if self._active_note_id != note_id:
            self._active_note_id = None
        self._update_note_banner(self._note_overlays[note_id])

    def _on_note_handle_selected(self, note_id: str):
        self.select_note(note_id)
        self.note_selected.emit(note_id)

    def _on_note_handle_activated(self, note_id: str, _role: str):
        """Activate a note after double-clicking either triangle handle so its ends are draggable."""
        ov = self._note_overlays.get(note_id)
        if ov is None:
            return
        self.select_note(note_id)
        self._active_note_id = note_id
        ov.span_item.set_active(True)
        ov.start_handle.set_active(True)
        if ov.end_handle is not None:
            ov.end_handle.set_active(True)
        self._update_note_banner(ov)
        self.note_selected.emit(note_id)

    def _on_note_handle_dragged(self, note_id: str, role: str, target_rel_x: float, move_whole: bool):
        ov = self._note_overlays.get(note_id)
        if ov is None:
            return

        t0 = self.playback_engine.min_toa_s
        max_dur = max(0.0, self.playback_engine.max_toa_s - t0)
        clamped_x = max(0.0, float(target_rel_x))
        if max_dur > 0.0:
            clamped_x = min(clamped_x, max_dur)

        if ov.end_toa_s is None or role == 'event':
            new_start_rel = clamped_x
            new_end_rel: Optional[float] = None
            new_start_toa = t0 + new_start_rel
            new_end_toa: Optional[float] = None
        else:
            cur_start_rel = self._toa_to_render_rel_s(ov.start_toa_s, is_end=False)
            cur_end_rel = self._toa_to_render_rel_s(ov.end_toa_s, is_end=True)
            dur = max(NOTE_MIN_WINDOW_S, cur_end_rel - cur_start_rel)
            if move_whole:
                if not (math.isfinite(ov.start_toa_s) and math.isfinite(ov.end_toa_s)):
                    return
                dx = clamped_x - (cur_start_rel if role == 'start' else cur_end_rel)
                new_start_rel = max(0.0, cur_start_rel + dx)
                if max_dur > 0.0:
                    new_start_rel = min(new_start_rel, max(0.0, max_dur - dur))
                new_start_rel, new_end_rel = _snap_window_bounds(
                    new_start_rel,
                    dur,
                    [float(self.scrubber_line.value()), *self._get_note_snap_targets(note_id)],
                    SCRUBBER_SNAP_THRESHOLD_S,
                    max_total_dur=max_dur if max_dur > 0.0 else None,
                )
                new_start_toa = t0 + new_start_rel
                new_end_toa = t0 + new_end_rel
            elif role == 'start':
                new_start_rel = min(clamped_x, cur_end_rel - NOTE_MIN_WINDOW_S)
                new_start_rel = max(0.0, new_start_rel)
                new_end_rel = cur_end_rel
                new_start_toa = t0 + new_start_rel
                new_end_toa = ov.end_toa_s  # Preserve +inf if end was unbounded
            else:  # role == 'end'
                new_start_rel = cur_start_rel
                new_end_rel = max(clamped_x, cur_start_rel + NOTE_MIN_WINDOW_S)
                if max_dur > 0.0:
                    new_end_rel = min(new_end_rel, max_dur)
                new_start_toa = ov.start_toa_s  # Preserve -inf if start was unbounded
                new_end_toa = t0 + new_end_rel

        ov.start_toa_s = new_start_toa
        ov.end_toa_s = new_end_toa
        ov.span_item.set_span(new_start_rel, new_end_rel)
        ov.start_handle.set_rel_s(new_start_rel)
        if ov.end_handle is not None and new_end_rel is not None:
            ov.end_handle.set_rel_s(new_end_rel)

        start_disp = self._toa_to_display_rel_s(ov.start_toa_s)
        end_disp = self._toa_to_display_rel_s(ov.end_toa_s) if ov.end_toa_s is not None else None
        tooltip = self._note_tooltip(ov.tag, ov.text, start_disp, end_disp)
        ov.start_handle.setToolTip(tooltip)
        if ov.end_handle is not None:
            ov.end_handle.setToolTip(tooltip)

        self._update_note_banner(ov)
        self.note_timing_changed.emit(note_id, ov.start_toa_s, ov.end_toa_s)

    def _on_note_span_moved(self, note_id: str, new_start_rel: float, new_end_rel: float):
        ov = self._note_overlays.get(note_id)
        if ov is None or ov.end_toa_s is None:
            return
        if not (math.isfinite(ov.start_toa_s) and math.isfinite(ov.end_toa_s)):
            # Keep unbounded (-inf / +inf) spans pinned until individual ends are dragged
            self._refresh_note_positions()
            return
        t0 = self.playback_engine.min_toa_s
        ov.start_toa_s = t0 + new_start_rel
        ov.end_toa_s = t0 + new_end_rel
        ov.start_handle.set_rel_s(new_start_rel)
        if ov.end_handle is not None:
            ov.end_handle.set_rel_s(new_end_rel)
        tooltip = self._note_tooltip(ov.tag, ov.text, new_start_rel, new_end_rel)
        ov.start_handle.setToolTip(tooltip)
        if ov.end_handle is not None:
            ov.end_handle.setToolTip(tooltip)
        self._update_note_banner(ov)
        self.note_timing_changed.emit(note_id, ov.start_toa_s, ov.end_toa_s)

    def _on_note_drag_finished(self, note_id: str):
        ov = self._note_overlays.get(note_id)
        if ov is not None:
            self.note_timing_changed.emit(note_id, ov.start_toa_s, ov.end_toa_s)

    def _on_playback_state_changed(self, is_playing: bool):
        self.btn_play.setText('⏸ Pause' if is_playing else '▶ Play')
        if is_playing:
            self.btn_play.setStyleSheet("""
                QPushButton { background-color: #f59e0b; color: white; font-weight: 700; padding: 4px 14px; }
                QPushButton:hover { background-color: #d97706; }
            """)
        else:
            self.btn_play.setStyleSheet("""
                QPushButton { background-color: #0284c7; color: white; font-weight: 700; padding: 4px 14px; }
                QPushButton:hover { background-color: #0369a1; }
            """)

    def _on_speed_changed(self, speed: float):
        text = f'{speed:.2f}x'
        self.speed_combo.setCurrentText(text)

    def _on_speed_combo_changed(self, text: str):
        try:
            val = float(text.replace('x', '').strip())
            self.playback_engine.set_speed(val)
        except ValueError:
            pass

    def _on_add_interval(self):
        """Add a draggable, colored activity interval mask at current playback position."""
        label = self.activity_combo.currentText()
        row_str = self.track_combo.currentText()
        row = int(row_str.replace('GT ', '').strip())

        cur_t = self.playback_engine.current_toa_s
        start_toa_s = cur_t
        if self.playback_engine.max_toa_s > cur_t:
            end_toa_s = min(self.playback_engine.max_toa_s, cur_t + 2.0)
        else:
            end_toa_s = cur_t + 2.0

        inv = self.add_activity_interval(label, start_toa_s, end_toa_s, row)
        if inv.mask_item is not None:
            self._on_mask_selected(inv.mask_item)

    def add_activity_interval(
        self,
        label: str,
        start_toa_s: float,
        end_toa_s: float,
        row: int = 0,
    ) -> ActivityInterval:
        """Create and place a track-confined ActivityMaskItem."""
        row = max(0, min(2, int(row)))
        color_hex = self._label_colors.get(label, '#38bdf8')
        t0 = self.playback_engine.min_toa_s
        start_rel_s = max(0.0, start_toa_s - t0) if t0 > 0 else 0.0
        end_rel_s = max(start_rel_s + 0.1, end_toa_s - t0) if t0 > 0 else (start_rel_s + 2.0)

        mask_item = ActivityMaskItem(
            label=label,
            start_rel_s=start_rel_s,
            end_rel_s=end_rel_s,
            row=row,
            color=color_hex,
            scrubber_getter=lambda: float(self.scrubber_line.value()),
            snap_targets_getter=self._get_mask_snap_targets,
            snap_threshold_s=SCRUBBER_SNAP_THRESHOLD_S,
        )
        mask_item.sigSelected.connect(self._on_mask_selected)
        mask_item.sigChanged.connect(self._on_mask_changed)

        interval = ActivityInterval(
            label=label,
            start_toa_s=start_toa_s,
            end_toa_s=end_toa_s,
            row=row,
            mask_item=mask_item,
        )

        self.plot_widget.addItem(mask_item)
        self._intervals.append(interval)
        self._has_unsaved_changes = True
        return interval

    def list_activity_intervals(self) -> List[Dict[str, Any]]:
        """Return all timeline transition/activity intervals as JSON-serializable dicts."""
        t0 = float(self.playback_engine.min_toa_s)
        result: List[Dict[str, Any]] = []
        for idx, inv in enumerate(self._intervals):
            result.append(
                {
                    'index': idx,
                    'label': inv.label,
                    'start_toa_s': float(inv.start_toa_s),
                    'end_toa_s': float(inv.end_toa_s),
                    'start_rel_s': float(inv.start_toa_s - t0) if t0 > 0 else float(inv.start_toa_s),
                    'end_rel_s': float(inv.end_toa_s - t0) if t0 > 0 else float(inv.end_toa_s),
                    'duration_s': float(inv.end_toa_s - inv.start_toa_s),
                    'track': int(inv.row),
                }
            )
        return result

    def remove_activity_interval(self, index: int) -> bool:
        """Delete an activity interval by index."""
        if index < 0 or index >= len(self._intervals):
            return False
        inv = self._intervals.pop(index)
        if inv.mask_item is not None:
            if self._selected_mask is inv.mask_item:
                self._selected_mask = None
                self.btn_delete_mask.setEnabled(False)
            self.plot_widget.removeItem(inv.mask_item)
        self._has_unsaved_changes = True
        return True

    def clear_activity_intervals(self):
        """Remove all activity intervals from the timeline."""
        for inv in self._intervals:
            if inv.mask_item is not None:
                self.plot_widget.removeItem(inv.mask_item)
        self._intervals.clear()
        self._selected_mask = None
        self.btn_delete_mask.setEnabled(False)
        self._has_unsaved_changes = True

    def save_annotations_hdf5(self, file_path: Union[str, Path]) -> int:
        """Programmatically save timeline activity intervals to an HDF5 file."""
        sorted_intervals = sorted(self._intervals, key=lambda x: x.start_toa_s)
        ann_dtype = np.dtype(
            [
                ('label', 'S50'),
                ('task_start', np.float64),
                ('task_end', np.float64),
                ('duration', np.float64),
                ('track', np.int32),
            ]
        )

        ann_array = np.zeros(len(sorted_intervals), dtype=ann_dtype)
        for idx, ann in enumerate(sorted_intervals):
            ann_array[idx]['label'] = ann.label.encode('utf-8')
            ann_array[idx]['task_start'] = float(ann.start_toa_s)
            ann_array[idx]['task_end'] = float(ann.end_toa_s)
            ann_array[idx]['duration'] = float(ann.end_toa_s - ann.start_toa_s)
            ann_array[idx]['track'] = int(ann.row)

        with h5py.File(str(file_path), 'w') as hdf5:
            ds = hdf5.create_dataset('annotations', data=ann_array)
            ds.attrs['total_annotations'] = len(sorted_intervals)
            ds.attrs['saved_timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S')

        self._has_unsaved_changes = False
        return len(sorted_intervals)

    def load_annotations_hdf5(self, file_path: Union[str, Path]) -> int:
        """Programmatically load timeline activity intervals from an HDF5 file."""
        with h5py.File(str(file_path), 'r') as hdf5:
            if 'annotations' not in hdf5:
                raise KeyError("No 'annotations' dataset found.")
            data = hdf5['annotations'][:]

        for inv in self._intervals:
            if inv.mask_item is not None:
                self.plot_widget.removeItem(inv.mask_item)
        self._intervals.clear()
        self._selected_mask = None
        self.btn_delete_mask.setEnabled(False)

        dtype_names = data.dtype.names or ()
        for i, row_data in enumerate(data):
            raw_label = row_data['label']
            label = (
                raw_label.decode('utf-8', errors='replace').rstrip('\x00')
                if isinstance(raw_label, (bytes, np.bytes_))
                else str(raw_label)
            )
            s = float(row_data['task_start'])
            e = float(row_data['task_end'])
            if 'track' in dtype_names:
                raw_track = row_data['track']
            elif 'row' in dtype_names:
                raw_track = row_data['row']
            else:
                raw_track = i % 3
            if isinstance(raw_track, (bytes, np.bytes_)):
                raw_track = raw_track.decode('utf-8', errors='replace').rstrip('\x00')
            if isinstance(raw_track, str):
                raw_track = raw_track.replace('GT ', '').strip()
            r = max(0, min(2, int(raw_track)))
            self.add_activity_interval(label, s, e, row=r)

        self._has_unsaved_changes = False
        return len(data)

    def _on_save_hdf5(self):
        """Save annotations in structured HDF5 format matching HERMES specification."""
        if not self._intervals:
            QtWidgets.QMessageBox.warning(self, 'No Annotations', 'There are no annotation masks to save.')
            return

        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Save Annotations HDF5', 'annotations.hdf5', 'HDF5 Files (*.hdf5)'
        )
        if not file_path:
            return

        try:
            sorted_intervals = sorted(self._intervals, key=lambda x: x.start_toa_s)
            ann_dtype = np.dtype(
                [
                    ('label', 'S50'),
                    ('task_start', np.float64),
                    ('task_end', np.float64),
                    ('duration', np.float64),
                    ('track', np.int32),
                ]
            )

            ann_array = np.zeros(len(sorted_intervals), dtype=ann_dtype)
            for idx, ann in enumerate(sorted_intervals):
                ann_array[idx]['label'] = ann.label.encode('utf-8')
                ann_array[idx]['task_start'] = float(ann.start_toa_s)
                ann_array[idx]['task_end'] = float(ann.end_toa_s)
                ann_array[idx]['duration'] = float(ann.end_toa_s - ann.start_toa_s)
                ann_array[idx]['track'] = int(ann.row)

            with h5py.File(file_path, 'w') as hdf5:
                ds = hdf5.create_dataset('annotations', data=ann_array)
                ds.attrs['total_annotations'] = len(sorted_intervals)
                ds.attrs['saved_timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S')

            self._has_unsaved_changes = False
            QtWidgets.QMessageBox.information(
                self, 'Saved', f'Successfully saved {len(sorted_intervals)} annotations to {file_path}.'
            )
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Save Error', f'Failed to save annotations: {e}')

    def _on_load_hdf5(self):
        """Load annotations from existing HDF5 file."""
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load Annotations HDF5', '', 'HDF5 Files (*.hdf5)')
        if not file_path:
            return

        try:
            with h5py.File(file_path, 'r') as hdf5:
                if 'annotations' not in hdf5:
                    QtWidgets.QMessageBox.warning(self, 'Invalid File', "No 'annotations' dataset found.")
                    return

                data = hdf5['annotations'][:]

                # Clear existing
                for inv in self._intervals:
                    if inv.mask_item is not None:
                        self.plot_widget.removeItem(inv.mask_item)
                self._intervals.clear()
                self._selected_mask = None
                self.btn_delete_mask.setEnabled(False)

                dtype_names = data.dtype.names or ()
                for i, row_data in enumerate(data):
                    raw_label = row_data['label']
                    label = (
                        raw_label.decode('utf-8', errors='replace').rstrip('\x00')
                        if isinstance(raw_label, (bytes, np.bytes_))
                        else str(raw_label)
                    )
                    s = float(row_data['task_start'])
                    e = float(row_data['task_end'])
                    if 'track' in dtype_names:
                        raw_track = row_data['track']
                    elif 'row' in dtype_names:
                        raw_track = row_data['row']
                    else:
                        raw_track = i % 3
                    if isinstance(raw_track, (bytes, np.bytes_)):
                        raw_track = raw_track.decode('utf-8', errors='replace').rstrip('\x00')
                    if isinstance(raw_track, str):
                        raw_track = raw_track.replace('GT ', '').strip()
                    r = max(0, min(2, int(raw_track)))
                    self.add_activity_interval(label, s, e, row=r)

            self._has_unsaved_changes = False
            QtWidgets.QMessageBox.information(self, 'Loaded', f'Successfully loaded {len(data)} annotations.')
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Load Error', f'Failed to load annotations: {e}')
