"""
Keeps a timeline's scrubber (current time marker) on screen when the timeline is zoomed in.

- While the scrubber is dragged near or past the left / right edge of the visible range, the
  view pans in that direction (faster the further out the cursor is), also while the mouse is
  held still, and the scrubber and data views follow the cursor.
- When playback or frame stepping moves the current time out of the visible range, the view
  pages so the marker is back on screen.
"""

from typing import Callable

from PyQt6 import QtCore, QtGui
import pyqtgraph as pg

from pysioviz.qt.playback_engine import PlaybackEngine


class ScrubberEdgeFollower(QtCore.QObject):
    """Auto-pans `plot_widget` so `scrubber_line` (in seconds relative to the range start) stays visible."""

    # Fraction of the visible width at each edge where dragging starts to pan
    EDGE_FRACTION = 0.04
    # Pan per tick, as a fraction of the visible width, at the edge / at full speed
    MIN_STEP_FRACTION = 0.004
    MAX_STEP_FRACTION = 0.04
    TICK_MS = 30
    # Where the marker lands after paging, as a fraction of the visible width from the
    # side it entered (moving forward it lands near the left edge, and vice versa)
    PAGE_LEAD_FRACTION = 0.1

    def __init__(
        self,
        plot_widget: pg.PlotWidget,
        scrubber_line: pg.InfiniteLine,
        playback_engine: PlaybackEngine,
        on_scrub: Callable[[float], None],
        parent: QtCore.QObject = None,
    ):
        """`on_scrub(rel_s)` is called when edge panning moves the scrubber during a drag."""
        super().__init__(parent)
        self._plot = plot_widget
        self._line = scrubber_line
        self._engine = playback_engine
        self._on_scrub = on_scrub
        self._dragging = False
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(self.TICK_MS)
        self._timer.timeout.connect(self._tick)

    def _duration(self) -> float:
        return max(0.0, self._engine.max_toa_s - self._engine.min_toa_s)

    def _view_x_range(self):
        lo, hi = self._plot.getViewBox().viewRange()[0]
        return float(lo), float(hi)

    def _set_view_x_range(self, lo: float, hi: float):
        self._plot.setXRange(lo, hi, padding=0.0)  # pyrefly: ignore [bad-keyword-argument]

    # ----------------------------------------------------------------- dragging

    def drag_started(self):
        if not self._dragging:
            self._dragging = True
            self._timer.start()

    def drag_finished(self):
        self._dragging = False
        self._timer.stop()

    def _cursor_view_x(self) -> float:
        widget_pos = self._plot.mapFromGlobal(QtGui.QCursor.pos())
        scene_pos = self._plot.mapToScene(widget_pos)
        return float(self._plot.getViewBox().mapSceneToView(scene_pos).x())

    def _tick(self):
        if not self._dragging:
            self._timer.stop()
            return
        if not (QtGui.QGuiApplication.mouseButtons() & QtCore.Qt.MouseButton.LeftButton):
            # Release was not reported to us (e.g. the drag was cancelled)
            self.drag_finished()
            return

        lo, hi = self._view_x_range()
        width = hi - lo
        duration = self._duration()
        if width <= 0 or duration <= 0:
            return
        x = self._cursor_view_x()
        margin = width * self.EDGE_FRACTION

        step = 0.0
        if x > hi - margin and hi < duration:
            depth = (x - (hi - margin)) / margin  # 0 at the zone start, 1 at the edge, >1 outside
            step = width * min(self.MAX_STEP_FRACTION, self.MIN_STEP_FRACTION * (1.0 + 4.0 * depth))
            step = min(step, duration - hi)
        elif x < lo + margin and lo > 0.0:
            depth = ((lo + margin) - x) / margin
            step = -width * min(self.MAX_STEP_FRACTION, self.MIN_STEP_FRACTION * (1.0 + 4.0 * depth))
            step = max(step, -lo)
        if step == 0.0:
            return

        self._set_view_x_range(lo + step, hi + step)
        # The cursor stayed put on screen, so in view coordinates it moved with the pan
        new_lo, new_hi = self._view_x_range()
        rel_s = min(max(self._cursor_view_x(), new_lo, 0.0), new_hi, duration)
        self._line.setValue(rel_s)
        self._on_scrub(rel_s)

    # ----------------------------------------------------------------- playback

    def ensure_visible(self, rel_s: float):
        """Page the view so `rel_s` is on screen, unless the scrubber is being dragged."""
        if self._dragging:
            return
        lo, hi = self._view_x_range()
        width = hi - lo
        if width <= 0 or lo <= rel_s <= hi:
            return
        if rel_s > hi:
            new_lo = rel_s - width * self.PAGE_LEAD_FRACTION
        else:
            new_lo = rel_s - width * (1.0 - self.PAGE_LEAD_FRACTION)
        self._set_view_x_range(new_lo, new_lo + width)
