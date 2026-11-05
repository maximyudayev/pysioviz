"""
Video Grid Dock Widget displaying a 2x2 synchronized grid of external camera feeds.
Enforces exact aspect ratio matching video frames with zero margin gaps.
Double-click a camera to enlarge it; the others shrink into a strip beside or below it.
Reset View (or double-clicking the enlarged camera) restores the 2x2 grid.
"""

from typing import Dict, Optional, Tuple
import numpy as np

from PyQt6 import QtCore, QtGui, QtWidgets
from pysioviz.qt.video_seeker import VideoSeekerWorker, height_is_higher, resolve_focus_video_height
from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.utils.time_utils import format_relative_time


class VideoCanvasWidget(QtWidgets.QWidget):
    """Flicker-free responsive video canvas maintaining aspect ratio without forcing large minimum size hints."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self._pixmap: Optional[QtGui.QPixmap] = None
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setMinimumSize(QtCore.QSize(100, 56))

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(320, 180)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(100, 56)

    def set_pixmap(self, pixmap: QtGui.QPixmap):
        self._pixmap = pixmap
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QtGui.QColor('#0b0c10'))

        if self._pixmap and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)


class AspectRatioContainer(QtWidgets.QWidget):
    """Container widget that constrains its child to the exact aspect ratio of the underlying video."""

    def __init__(
        self,
        child: QtWidgets.QWidget,
        aspect_ratio: float = 16.0 / 9.0,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__(parent)
        self.child = child
        self.child.setParent(self)
        self.aspect_ratio = aspect_ratio
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setMinimumSize(QtCore.QSize(100, 56))

    def set_aspect_ratio(self, ratio: float):
        if ratio > 0.1:
            self.aspect_ratio = ratio
            self._update_child_geometry()

    def _update_child_geometry(self):
        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0:
            return
        target_w = w
        target_h = int(w / self.aspect_ratio)
        if target_h > h:
            target_h = h
            target_w = int(h * self.aspect_ratio)
        x = (w - target_w) // 2
        y = (h - target_h) // 2
        self.child.setGeometry(x, y, max(1, target_w), max(1, target_h))

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        self._update_child_geometry()


class CameraViewportWidget(QtWidgets.QFrame):
    """Camera viewport card with border directly hugging the video frame and translucent badge overlays."""

    double_clicked = QtCore.pyqtSignal(str)

    def __init__(self, camera_id: str, label: str, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.camera_id = camera_id
        self.label_name = label
        self._current_pixmap: Optional[QtGui.QPixmap] = None

        self.setStyleSheet("""
            CameraViewportWidget {
                background-color: #0b0c10;
                border: 1px solid #282a36;
                border-radius: 6px;
            }
        """)

        # Edge-to-edge layout with zero margin/padding to prevent white space
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Video Frame Canvas
        self.canvas = VideoCanvasWidget(self)
        layout.addWidget(self.canvas)

        # Translucent Header Overlay
        self.header_badge = QtWidgets.QWidget(self)
        h_layout = QtWidgets.QHBoxLayout(self.header_badge)
        h_layout.setContentsMargins(6, 2, 6, 2)
        h_layout.setSpacing(6)

        self.title_label = QtWidgets.QLabel(f'CAM: {self.label_name}')
        self.title_label.setStyleSheet('font-size: 10px; font-weight: 700; color: #38bdf8; background: transparent;')
        h_layout.addWidget(self.title_label)

        self.status_badge = QtWidgets.QLabel('SYNC')
        self.status_badge.setStyleSheet("""
            font-size: 8px; font-weight: bold; color: #22c55e;
            background-color: rgba(5, 46, 22, 0.85); border: 1px solid #16a34a;
            border-radius: 3px; padding: 1px 4px;
        """)
        h_layout.addWidget(self.status_badge)
        self.header_badge.setStyleSheet("""
            background-color: rgba(18, 19, 28, 0.82);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 4px;
        """)

        # Translucent Footer Overlay for Time and Frame
        self.footer_label = QtWidgets.QLabel('ToA: -- | Frame: --', self)
        self.footer_label.setStyleSheet("""
            background-color: rgba(18, 19, 28, 0.82);
            color: #f1f5f9;
            border: 1px solid rgba(148, 163, 184, 0.3);
            border-radius: 4px;
            padding: 2px 6px;
            font-size: 10px;
            font-family: Consolas, monospace;
        """)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.double_clicked.emit(self.camera_id)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        self.header_badge.adjustSize()
        self.header_badge.move(6, 6)
        self.footer_label.adjustSize()
        self.footer_label.move(6, max(6, self.height() - self.footer_label.height() - 6))

    def set_frame(self, frame_id: int, toa_s: float, image: QtGui.QImage, experiment_start_toa_s: float = 0.0):
        """Update viewport with new decoded video frame and precise modality timestamp."""
        self._current_pixmap = QtGui.QPixmap.fromImage(image)
        self.canvas.set_pixmap(self._current_pixmap)

        rel_time_s = toa_s - experiment_start_toa_s if experiment_start_toa_s > 0 else 0.0
        time_str = format_relative_time(rel_time_s)
        self.footer_label.setText(f'{time_str} | #{frame_id} | ToA: {toa_s:.4f}s')
        self.footer_label.adjustSize()
        self.footer_label.move(6, max(6, self.height() - self.footer_label.height() - 6))


class CameraGridWidget(QtWidgets.QWidget):
    """Places camera containers either in their 2x2 grid cells, or with one focused camera
    as large as fits and the remaining cameras as thumbnails beside or below it."""

    MARGIN = 4
    SPACING = 4

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self._cells: Dict[str, Tuple[int, int]] = {}
        self._containers: Dict[str, AspectRatioContainer] = {}
        self.focused_id: Optional[str] = None

    def add_container(self, cam_id: str, container: AspectRatioContainer, row: int, col: int):
        container.setParent(self)
        container.show()
        self._containers[cam_id] = container
        self._cells[cam_id] = (row, col)
        self.relayout()

    def set_focus_camera(self, cam_id: Optional[str]):
        self.focused_id = cam_id if cam_id in self._containers else None
        self.relayout()

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        self.relayout()

    def _aspect(self) -> float:
        if self.focused_id is not None:
            return self._containers[self.focused_id].aspect_ratio
        return 16.0 / 9.0

    def relayout(self):
        m = self.MARGIN
        area = self.rect().adjusted(m, m, -m, -m)
        if area.width() <= 0 or area.height() <= 0 or not self._containers:
            return
        if self.focused_id is None:
            self._layout_grid(area)
        else:
            self._layout_focused(area)

    def _layout_grid(self, area: QtCore.QRect):
        sp = self.SPACING
        rows = max(r for r, _ in self._cells.values()) + 1
        cols = max(c for _, c in self._cells.values()) + 1
        cw = (area.width() - (cols - 1) * sp) / cols
        ch = (area.height() - (rows - 1) * sp) / rows
        for cam_id, (r, c) in self._cells.items():
            x = area.x() + c * (cw + sp)
            y = area.y() + r * (ch + sp)
            self._containers[cam_id].setGeometry(int(x), int(y), max(1, int(cw)), max(1, int(ch)))

    def _layout_focused(self, area: QtCore.QRect):
        sp = self.SPACING
        ar = self._aspect()
        others = [cid for cid in sorted(self._cells, key=lambda k: self._cells[k]) if cid != self.focused_id]
        n = len(others)
        W, H = area.width(), area.height()
        main = self._containers[self.focused_id]
        if n == 0:
            main.setGeometry(area)
            return

        def fitted_area(w: float, h: float) -> float:
            w, h = max(0.0, w), max(0.0, h)
            return min(w, h * ar) * min(h, w / ar)

        # Option A: thumbnails stacked in a column on the right, together filling the height
        th_a = (H - (n - 1) * sp) / n
        main_w_a = W - th_a * ar - sp
        # Option B: thumbnails in a row along the bottom, together filling the width
        tw_b = (W - (n - 1) * sp) / n
        main_h_b = H - tw_b / ar - sp

        if fitted_area(main_w_a, H) >= fitted_area(W, main_h_b):
            # Shrink the main slot to the fitted video width so the thumbnails get all leftover width
            main_w = max(1, int(min(main_w_a, H * ar)))
            main.setGeometry(area.x(), area.y(), main_w, H)
            rest = QtCore.QRect(area.x() + main_w + sp, area.y(), max(1, W - main_w - sp), H)
        else:
            main_h = max(1, int(min(main_h_b, W / ar)))
            main.setGeometry(area.x(), area.y(), W, main_h)
            rest = QtCore.QRect(area.x(), area.y() + main_h + sp, W, max(1, H - main_h - sp))
        self._layout_thumbnails(others, rest, ar)

    def _layout_thumbnails(self, ids: list, region: QtCore.QRect, ar: float):
        """Tile cameras in the rows x cols grid that gives the largest thumbnails within region."""
        sp = self.SPACING
        n = len(ids)
        best = (0.0, 1, n)
        for rows in range(1, n + 1):
            cols = -(-n // rows)
            cw = (region.width() - (cols - 1) * sp) / cols
            ch = (region.height() - (rows - 1) * sp) / rows
            size = min(cw, ch * ar) * min(ch, cw / ar) if cw > 0 and ch > 0 else 0.0
            if size > best[0]:
                best = (size, rows, cols)
        _, rows, cols = best
        cw = (region.width() - (cols - 1) * sp) / cols
        ch = (region.height() - (rows - 1) * sp) / rows
        for i, cid in enumerate(ids):
            r, c = divmod(i, cols)
            x = region.x() + c * (cw + sp)
            y = region.y() + r * (ch + sp)
            self._containers[cid].setGeometry(int(x), int(y), max(1, int(cw)), max(1, int(ch)))


class VideoGridDock(QtWidgets.QDockWidget):
    """Dockable 2x2 grid displaying synchronized feeds from four external cameras."""

    def __init__(
        self,
        playback_engine: PlaybackEngine,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__('External Video Grid', parent)
        self.setObjectName('VideoGridDock')
        self.playback_engine = playback_engine
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
            | QtCore.Qt.DockWidgetArea.TopDockWidgetArea
            | QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self._workers: Dict[str, VideoSeekerWorker] = {}
        # Normal decode height of each camera, restored when it is no longer enlarged
        self._base_heights: Dict[str, Optional[int]] = {}
        self._viewports: Dict[str, CameraViewportWidget] = {}
        self._containers: Dict[str, AspectRatioContainer] = {}

        container = QtWidgets.QWidget()
        container.setStyleSheet('background-color: #0f1016;')
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Header: hint + reset button
        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(8, 4, 6, 0)
        self.hint_label = QtWidgets.QLabel('Double-click a camera to enlarge it')
        self.hint_label.setStyleSheet('color: #64748b; font-size: 10px;')
        header.addWidget(self.hint_label)
        header.addStretch()
        self.btn_reset_view = QtWidgets.QPushButton('↺ Reset View')
        self.btn_reset_view.setToolTip('Restore the 2x2 camera grid')
        self.btn_reset_view.setEnabled(False)
        self.btn_reset_view.setStyleSheet("""
            QPushButton {
                background-color: #272738;
                color: #cbd5e1;
                border: 1px solid #3b3f54;
                border-radius: 3px;
                padding: 1px 6px;
                font-size: 10px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #35394d; color: #38bdf8; }
            QPushButton:disabled { color: #475569; border-color: #2d3142; }
        """)
        self.btn_reset_view.clicked.connect(self.reset_view)
        header.addWidget(self.btn_reset_view)
        layout.addLayout(header)

        self.grid_widget = CameraGridWidget(container)
        layout.addWidget(self.grid_widget, stretch=1)

        self.setWidget(container)

        self.playback_engine.time_changed.connect(self._on_time_changed)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(1150, 480)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(300, 200)

    def add_camera(
        self,
        camera_id: str,
        label: str,
        video_path: str,
        toas: np.ndarray,
        row: int,
        col: int,
        fps: float = 30.0,
    ):
        """Register and place a camera into the 2x2 layout with exact aspect ratio matching."""
        viewport = CameraViewportWidget(camera_id, label, self)
        self._viewports[camera_id] = viewport

        viewport.double_clicked.connect(self._on_camera_double_clicked)

        aspect_container = AspectRatioContainer(viewport, aspect_ratio=16.0 / 9.0, parent=self)
        self._containers[camera_id] = aspect_container
        self.grid_widget.add_container(camera_id, aspect_container, row, col)

        worker = VideoSeekerWorker(unique_id=camera_id, video_path=video_path, toas=toas, fps=fps, parent=self)
        if worker.aspect_ratio > 0.1:
            aspect_container.set_aspect_ratio(worker.aspect_ratio)
            self.grid_widget.relayout()

        worker.frame_ready.connect(self._on_frame_ready)
        worker.start()
        self._workers[camera_id] = worker

        # Request initial frame
        initial_frame = worker.get_frame_for_toa(self.playback_engine.current_toa_s)
        worker.request_frame(initial_frame, self.playback_engine.current_toa_s)

    def _on_camera_double_clicked(self, cam_id: str):
        """Enlarge the double-clicked camera; double-clicking the enlarged one restores the grid."""
        if self.grid_widget.focused_id == cam_id:
            self.reset_view()
            return
        self.grid_widget.set_focus_camera(cam_id)
        self._apply_focus_quality()
        self.btn_reset_view.setEnabled(True)
        self.hint_label.setText(f'{self._viewports[cam_id].label_name} enlarged · double-click another camera to switch')

    def reset_view(self):
        """Restore the original 2x2 camera grid."""
        self.grid_widget.set_focus_camera(None)
        self._apply_focus_quality()
        self.btn_reset_view.setEnabled(False)
        self.hint_label.setText('Double-click a camera to enlarge it')

    def _apply_focus_quality(self):
        """Decode the enlarged camera at the higher focus resolution, all others at their normal one."""
        focus_height = resolve_focus_video_height()
        for cam_id, worker in self._workers.items():
            base_height = self._base_heights.setdefault(cam_id, worker.decode_height)
            if cam_id == self.grid_widget.focused_id and height_is_higher(focus_height, base_height):
                worker.set_decode_height(focus_height)
            else:
                worker.set_decode_height(base_height)

    def _on_time_changed(self, current_toa_s: float):
        """Request nearest frame for each camera when timeline advances."""
        for cam_id, worker in self._workers.items():
            frame_id = worker.get_frame_for_toa(current_toa_s)
            worker.request_frame(frame_id, current_toa_s)

    def _on_frame_ready(self, cam_id: str, frame_id: int, toa_s: float, image: QtGui.QImage):
        """Slot receiving asynchronously decoded frame with sensor-specific toa_s."""
        viewport = self._viewports.get(cam_id)
        if viewport:
            viewport.set_frame(frame_id, toa_s, image, self.playback_engine.min_toa_s)

    def stop_all(self):
        """Stop all background seeker workers."""
        for worker in self._workers.values():
            worker.stop()

    def closeEvent(self, event: QtGui.QCloseEvent):
        """Stop worker threads cleanly upon dock destruction."""
        self.stop_all()
        super().closeEvent(event)
