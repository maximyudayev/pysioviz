"""
Video Grid Dock Widget displaying a 2x2 synchronized grid of external camera feeds
with real-time overlays for bounding boxes, foreground segmentation masks, and human poses.
Enforces exact aspect ratio matching video frames with zero margin gaps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import zarr

from PyQt6 import QtCore, QtGui, QtWidgets
from pysioviz.qt.pipeline_overlays import (
    FrameOverlayData,
    PipelineOverlayManager,
    XSENS_BONES,
)
from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.qt.video_seeker import VideoSeekerWorker
from pysioviz.utils.time_utils import format_relative_time


COCO_BONES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),      # Head
    (5, 6), (5, 7), (7, 9),              # Left arm
    (6, 8), (8, 10),                     # Right arm
    (5, 11), (6, 12), (11, 12),          # Torso
    (11, 13), (13, 15),                  # Left leg
    (12, 14), (14, 16)                   # Right leg
]

HALPE26_BONES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),      # Face
    (17, 18), (18, 19),                  # Head - Neck - Hip spine
    (18, 5), (18, 6),                    # Clavicles
    (5, 7), (7, 9),                      # Left arm
    (6, 8), (8, 10),                     # Right arm
    (5, 11), (6, 12), (11, 19), (12, 19),# Torso / Pelvis
    (11, 13), (13, 15),                  # Left leg
    (12, 14), (14, 16),                  # Right leg
    (15, 24), (15, 20), (20, 22),        # Left foot (heel, big toe, small toe)
    (16, 25), (16, 21), (21, 23),        # Right foot (heel, big toe, small toe)
]


class VideoCanvasWidget(QtWidgets.QWidget):
    """Flicker-free responsive video canvas with hardware-accelerated computer vision overlays."""

    double_clicked = QtCore.pyqtSignal()
    roi_changed = QtCore.pyqtSignal(tuple)
    roi_trashed = QtCore.pyqtSignal()

    # Pre-allocated drawing primitives for sub-millisecond paintEvent execution
    _BOX_WASH_COLOR = QtGui.QColor(56, 189, 248, 22)
    _BOX_PEN = QtGui.QPen(QtGui.QColor('#38bdf8'), 1.8)
    _CORNER_PEN = QtGui.QPen(QtGui.QColor('#00f5d4'), 2.6)
    _BADGE_FONT = QtGui.QFont('Segoe UI', 6, QtGui.QFont.Weight.Bold)
    _BADGE_FM = QtGui.QFontMetrics(_BADGE_FONT)
    _BADGE_BORDER_PEN = QtGui.QPen(QtGui.QColor('#00f5d4'), 1.0)
    _BADGE_BG_BRUSH = QtGui.QBrush(QtGui.QColor(15, 23, 42, 220))
    _BADGE_TEXT_PEN = QtGui.QPen(QtGui.QColor('#f8fafc'))
    _DET_BOX_PEN = QtGui.QPen(QtGui.QColor('#d4d4d8'), 1.3)
    _DET_TAB_WIDTH_PX = 30.0
    _DET_BADGE_BORDER_PEN = QtGui.QPen(QtGui.QColor('#d4d4d8'), 1.0)
    _DET_BADGE_BG_BRUSH = QtGui.QBrush(QtGui.QColor(15, 23, 42, 220))
    _DET_BADGE_TEXT_PEN = QtGui.QPen(QtGui.QColor('#e2e8f0'))
    _REPROJ_PEN = QtGui.QPen(QtGui.QColor('#38bdf8'), 2.2)
    _BONE_PEN = QtGui.QPen(QtGui.QColor('#a855f7'), 2.0)
    _JOINT_BORDER_PEN = QtGui.QPen(QtGui.QColor('#0b0c10'), 1.0)
    _HEAD_BRUSH = QtGui.QBrush(QtGui.QColor('#00f5d4'))
    _BODY_BRUSH = QtGui.QBrush(QtGui.QColor('#38bdf8'))

    # Interactive pink AOI bounding box primitives
    _ROI_WASH_BRUSH = QtGui.QBrush(QtGui.QColor(244, 114, 182, 36))
    _ROI_BORDER_PEN = QtGui.QPen(QtGui.QColor('#f472b6'), 2.2)
    _ROI_HANDLE_FILL_BRUSH = QtGui.QBrush(QtGui.QColor('#fbcfe8'))
    _ROI_HANDLE_PEN = QtGui.QPen(QtGui.QColor('#db2777'), 1.2)
    _ROI_EDGE_MARGIN_PX = 8.0
    _ROI_MIN_SIZE_PX = 10.0

    # Sticky trash button primitives
    _ROI_TRASH_SIZE_PX = 20.0
    _ROI_TRASH_GAP_PX = 4.0
    _ROI_TRASH_BG_BRUSH = QtGui.QBrush(QtGui.QColor(24, 24, 36, 225))
    _ROI_TRASH_HOVER_BG_BRUSH = QtGui.QBrush(QtGui.QColor(153, 27, 27, 235))
    _ROI_TRASH_BORDER_PEN = QtGui.QPen(QtGui.QColor('#f472b6'), 1.2)
    _ROI_TRASH_HOVER_BORDER_PEN = QtGui.QPen(QtGui.QColor('#f87171'), 1.4)
    _ROI_TRASH_ICON_PEN = QtGui.QPen(QtGui.QColor('#fbcfe8'), 1.5, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin)
    _ROI_TRASH_HOVER_ICON_PEN = QtGui.QPen(QtGui.QColor('#ffffff'), 1.6, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin)

    # Semi-transparent "Decoding" overlay primitives
    _DECODING_SCRIM_BRUSH = QtGui.QBrush(QtGui.QColor(11, 12, 16, 130))
    _DECODING_BADGE_BRUSH = QtGui.QBrush(QtGui.QColor(18, 19, 28, 225))
    _DECODING_BORDER_PEN = QtGui.QPen(QtGui.QColor('#38bdf8'), 1.2)
    _DECODING_FONT = QtGui.QFont('Segoe UI', 10, QtGui.QFont.Weight.Bold)
    _DECODING_FM = QtGui.QFontMetrics(_DECODING_FONT)
    _DECODING_TEXT_PEN = QtGui.QPen(QtGui.QColor('#f1f5f9'))

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setMouseTracking(True)

        self._pixmap: Optional[QtGui.QPixmap] = None
        self._current_overlay: Optional[FrameOverlayData] = None
        self._mask_info: Optional[Tuple[QtGui.QImage, float, float, float]] = None
        self._is_decoding: bool = False

        # Display toggle states
        self.show_bbox: bool = True
        self.show_mask: bool = True
        self.show_pose: bool = True
        self.show_reid_label: bool = True
        self.show_detections: bool = True

        # Interactive pink AOI bounding box state (stored in original video pixel coordinates xyxy)
        self._roi_visible: bool = False
        self._roi_bbox: Optional[Tuple[float, float, float, float]] = None
        self._roi_trash_hovered: bool = False
        self._drag_mode: Optional[str] = None
        self._drag_start_video_pos: Optional[Tuple[float, float]] = None
        self._drag_orig_bbox: Optional[Tuple[float, float, float, float]] = None

        # Reference original video resolution for coordinate normalization
        self.orig_video_width: float = 1920.0
        self.orig_video_height: float = 1080.0

        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setMinimumSize(QtCore.QSize(100, 56))

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(320, 180)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(100, 56)

    def set_pixmap(self, pixmap: QtGui.QPixmap):
        self._pixmap = pixmap
        self.update()

    def set_overlay(
        self,
        overlay_data: Optional[FrameOverlayData] = None,
        mask_info: Optional[Tuple[QtGui.QImage, float, float, float]] = None,
    ):
        self._current_overlay = overlay_data
        self._mask_info = mask_info
        self.update()

    def set_frame_and_overlay(
        self,
        pixmap: QtGui.QPixmap,
        overlay_data: Optional[FrameOverlayData] = None,
        mask_info: Optional[Tuple[QtGui.QImage, float, float, float]] = None,
    ):
        """Atomically update video pixmap and overlays with a single repaint."""
        self._pixmap = pixmap
        self._current_overlay = overlay_data
        self._mask_info = mask_info
        self.update()

    def set_mask(self, mask_info: Optional[Tuple[QtGui.QImage, float, float, float]] = None):
        """Update only the foreground segmentation mask (e.g. upon async background load)."""
        self._mask_info = mask_info
        self.update()

    @property
    def is_decoding(self) -> bool:
        """Return True when the semi-transparent 'Decoding' overlay is active."""
        return self._is_decoding

    def set_decoding(self, decoding: bool):
        """Show or hide the semi-transparent 'Decoding' overlay."""
        state = bool(decoding)
        if state != self._is_decoding:
            self._is_decoding = state
            self.update()

    def set_overlay_visibility(
        self,
        show_bbox: Optional[bool] = None,
        show_mask: Optional[bool] = None,
        show_pose: Optional[bool] = None,
        show_reid_label: Optional[bool] = None,
        show_detections: Optional[bool] = None,
    ):
        if show_bbox is not None:
            self.show_bbox = show_bbox
        if show_mask is not None:
            self.show_mask = show_mask
        if show_pose is not None:
            self.show_pose = show_pose
        if show_reid_label is not None:
            self.show_reid_label = show_reid_label
        if show_detections is not None:
            self.show_detections = show_detections
        self.update()

    def _get_image_transform(
        self,
        w_canvas: Optional[int] = None,
        h_canvas: Optional[int] = None,
    ) -> Optional[Tuple[int, int, int, int, float, float, float, float]]:
        """Compute canvas-to-video transform `(x, y, target_w, target_h, norm_w, norm_h, sx, sy)`."""
        w_canvas = self.width() if w_canvas is None else int(w_canvas)
        h_canvas = self.height() if h_canvas is None else int(h_canvas)
        if w_canvas <= 0 or h_canvas <= 0:
            return None

        has_pix = bool(self._pixmap and not self._pixmap.isNull())
        pix_w = float(self._pixmap.width()) if has_pix else float(self.orig_video_width)
        pix_h = float(self._pixmap.height()) if has_pix else float(self.orig_video_height)
        if pix_w <= 0 or pix_h <= 0:
            return None

        aspect = pix_w / pix_h
        canvas_aspect = w_canvas / h_canvas
        if canvas_aspect > aspect:
            target_h = h_canvas
            target_w = int(h_canvas * aspect)
        else:
            target_w = w_canvas
            target_h = int(w_canvas / aspect)

        if target_w <= 0 or target_h <= 0:
            return None

        x = (w_canvas - target_w) // 2
        y = (h_canvas - target_h) // 2
        norm_w = self.orig_video_width if self.orig_video_width > 0 else pix_w
        norm_h = self.orig_video_height if self.orig_video_height > 0 else pix_h
        sx = target_w / norm_w
        sy = target_h / norm_h
        return x, y, target_w, target_h, norm_w, norm_h, sx, sy

    def _default_roi_bbox(self) -> Tuple[float, float, float, float]:
        transform = self._get_image_transform()
        if transform is not None:
            _, _, _, _, norm_w, norm_h, _, _ = transform
        else:
            norm_w = self.orig_video_width if self.orig_video_width > 0 else 1920.0
            norm_h = self.orig_video_height if self.orig_video_height > 0 else 1080.0
        return (0.25 * norm_w, 0.25 * norm_h, 0.75 * norm_w, 0.75 * norm_h)

    def _clamp_bbox(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        transform = self._get_image_transform()
        if transform is not None:
            _, _, _, _, norm_w, norm_h, _, _ = transform
        else:
            norm_w = self.orig_video_width if self.orig_video_width > 0 else 1920.0
            norm_h = self.orig_video_height if self.orig_video_height > 0 else 1080.0

        min_w = min(self._ROI_MIN_SIZE_PX, norm_w)
        min_h = min(self._ROI_MIN_SIZE_PX, norm_h)
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        x1 = max(0.0, min(x1, norm_w - min_w))
        y1 = max(0.0, min(y1, norm_h - min_h))
        x2 = max(x1 + min_w, min(x2, norm_w))
        y2 = max(y1 + min_h, min(y2, norm_h))
        return (x1, y1, x2, y2)

    def set_roi_visible(self, visible: bool):
        """Show or hide the interactive pink AOI bounding box."""
        self._roi_visible = bool(visible)
        self._roi_trash_hovered = False
        self._drag_mode = None
        self._drag_start_video_pos = None
        self._drag_orig_bbox = None
        if self._roi_visible:
            if self._roi_bbox is None:
                self._roi_bbox = self._default_roi_bbox()
        else:
            self._roi_bbox = None
            self.unsetCursor()
        self.update()

    def _get_roi_trash_rect(self) -> Optional[QtCore.QRectF]:
        """Return the sticky trash button rect in the top-right outer corner of the ROI box."""
        if not self._roi_visible or self._roi_bbox is None:
            return None
        transform = self._get_image_transform()
        if transform is None:
            return None

        x, y, _, _, _, _, sx, sy = transform
        _, vy1, vx2, _ = self._roi_bbox
        rx2 = x + vx2 * sx
        ry1 = y + vy1 * sy

        size = self._ROI_TRASH_SIZE_PX
        gap = self._ROI_TRASH_GAP_PX
        btn_x = rx2 + gap
        btn_y = ry1 - size - gap

        max_x = max(2.0, float(self.width()) - size - 2.0)
        max_y = max(2.0, float(self.height()) - size - 2.0)
        btn_x = max(2.0, min(btn_x, max_x))
        btn_y = max(2.0, min(btn_y, max_y))
        return QtCore.QRectF(btn_x, btn_y, size, size)

    def is_roi_visible(self) -> bool:
        return self._roi_visible

    def get_roi_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        """Return current pink AOI bounding box `(x1, y1, x2, y2)` in video pixel coordinates, or None."""
        if not self._roi_visible or self._roi_bbox is None:
            return None
        return self._roi_bbox

    def set_roi_bbox(self, bbox: Tuple[float, float, float, float]):
        """Programmatically set the pink AOI bounding box in video pixel coordinates."""
        self._roi_bbox = self._clamp_bbox(bbox)
        self.update()
        self.roi_changed.emit(self._roi_bbox)

    def _canvas_to_video(self, pos: QtCore.QPointF) -> Optional[Tuple[float, float]]:
        transform = self._get_image_transform()
        if transform is None:
            return None
        x, y, _, _, _, _, sx, sy = transform
        return ((pos.x() - x) / sx, (pos.y() - y) / sy)

    def _hit_test_roi(self, pos: QtCore.QPointF) -> Optional[str]:
        """Return hit region ('top_left', ..., 'left', ..., 'move', or None) for canvas point."""
        if not self._roi_visible or self._roi_bbox is None:
            return None
        transform = self._get_image_transform()
        if transform is None:
            return None

        x, y, _, _, _, _, sx, sy = transform
        vx1, vy1, vx2, vy2 = self._roi_bbox
        rx1 = x + vx1 * sx
        ry1 = y + vy1 * sy
        rx2 = x + vx2 * sx
        ry2 = y + vy2 * sy
        rw = rx2 - rx1
        rh = ry2 - ry1

        px = pos.x()
        py = pos.y()
        outer_m = self._ROI_EDGE_MARGIN_PX
        inner_m = min(self._ROI_EDGE_MARGIN_PX, rw * 0.25, rh * 0.25)

        near_left = (rx1 - outer_m <= px <= rx1 + inner_m) and (ry1 - outer_m <= py <= ry2 + outer_m)
        near_right = (rx2 - inner_m <= px <= rx2 + outer_m) and (ry1 - outer_m <= py <= ry2 + outer_m)
        near_top = (ry1 - outer_m <= py <= ry1 + inner_m) and (rx1 - outer_m <= px <= rx2 + outer_m)
        near_bottom = (ry2 - inner_m <= py <= ry2 + outer_m) and (rx1 - outer_m <= px <= rx2 + outer_m)

        if near_top and near_left:
            return 'top_left'
        if near_top and near_right:
            return 'top_right'
        if near_bottom and near_left:
            return 'bottom_left'
        if near_bottom and near_right:
            return 'bottom_right'
        if near_left:
            return 'left'
        if near_right:
            return 'right'
        if near_top:
            return 'top'
        if near_bottom:
            return 'bottom'
        if rx1 <= px <= rx2 and ry1 <= py <= ry2:
            return 'move'
        return None

    @staticmethod
    def _cursor_for_hit(hit: Optional[str]) -> QtCore.Qt.CursorShape:
        if hit in ('top_left', 'bottom_right'):
            return QtCore.Qt.CursorShape.SizeFDiagCursor
        if hit in ('top_right', 'bottom_left'):
            return QtCore.Qt.CursorShape.SizeBDiagCursor
        if hit in ('left', 'right'):
            return QtCore.Qt.CursorShape.SizeHorCursor
        if hit in ('top', 'bottom'):
            return QtCore.Qt.CursorShape.SizeVerCursor
        if hit == 'move':
            return QtCore.Qt.CursorShape.SizeAllCursor
        return QtCore.Qt.CursorShape.ArrowCursor

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_mode = None
            self._drag_start_video_pos = None
            self._drag_orig_bbox = None
            event.accept()
            self.double_clicked.emit()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self._roi_visible and self._roi_bbox is not None:
            trash_rect = self._get_roi_trash_rect()
            if trash_rect is not None and trash_rect.contains(event.position()):
                self.set_roi_visible(False)
                self.roi_trashed.emit()
                event.accept()
                return

            hit = self._hit_test_roi(event.position())
            if hit is not None:
                vpos = self._canvas_to_video(event.position())
                if vpos is not None:
                    self._drag_mode = hit
                    self._drag_start_video_pos = vpos
                    self._drag_orig_bbox = self._roi_bbox
                    self.setCursor(self._cursor_for_hit(hit))
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        if (
            self._drag_mode is not None
            and self._drag_start_video_pos is not None
            and self._drag_orig_bbox is not None
            and self._roi_visible
        ):
            transform = self._get_image_transform()
            vpos = self._canvas_to_video(event.position())
            if transform is not None and vpos is not None:
                _, _, _, _, norm_w, norm_h, _, _ = transform
                vx, vy = vpos
                sx0, sy0 = self._drag_start_video_pos
                dvx = vx - sx0
                dvy = vy - sy0
                ox1, oy1, ox2, oy2 = self._drag_orig_bbox

                min_w = min(self._ROI_MIN_SIZE_PX, norm_w)
                min_h = min(self._ROI_MIN_SIZE_PX, norm_h)

                if self._drag_mode == 'move':
                    dvx = max(-ox1, min(dvx, norm_w - ox2))
                    dvy = max(-oy1, min(dvy, norm_h - oy2))
                    new_bbox = (ox1 + dvx, oy1 + dvy, ox2 + dvx, oy2 + dvy)
                else:
                    nx1, ny1, nx2, ny2 = ox1, oy1, ox2, oy2
                    if 'left' in self._drag_mode:
                        nx1 = max(0.0, min(ox1 + dvx, ox2 - min_w))
                    if 'right' in self._drag_mode:
                        nx2 = min(norm_w, max(ox2 + dvx, ox1 + min_w))
                    if 'top' in self._drag_mode:
                        ny1 = max(0.0, min(oy1 + dvy, oy2 - min_h))
                    if 'bottom' in self._drag_mode:
                        ny2 = min(norm_h, max(oy2 + dvy, oy1 + min_h))
                    new_bbox = (nx1, ny1, nx2, ny2)

                self._roi_bbox = new_bbox
                self.update()
                self.roi_changed.emit(new_bbox)
                event.accept()
                return

        if self._roi_visible and self._roi_bbox is not None:
            trash_rect = self._get_roi_trash_rect()
            is_trash_hover = bool(trash_rect is not None and trash_rect.contains(event.position()))
            if is_trash_hover != self._roi_trash_hovered:
                self._roi_trash_hovered = is_trash_hover
                self.update()
            if is_trash_hover:
                self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            else:
                hit = self._hit_test_roi(event.position())
                if hit is not None:
                    self.setCursor(self._cursor_for_hit(hit))
                else:
                    self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self._drag_mode is not None:
            self._drag_mode = None
            self._drag_start_video_pos = None
            self._drag_orig_bbox = None
            if self._roi_visible and self._roi_bbox is not None:
                hit = self._hit_test_roi(event.position())
                if hit is not None:
                    self.setCursor(self._cursor_for_hit(hit))
                else:
                    self.unsetCursor()
            else:
                self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: QtCore.QEvent):
        if self._roi_trash_hovered:
            self._roi_trash_hovered = False
            self.update()
        if self._drag_mode is None:
            self.unsetCursor()
        super().leaveEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        self._paint_to(painter, self.width(), self.height(), include_interactive_chrome=True)

    def render_to_image(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        include_interactive_chrome: bool = False,
    ) -> QtGui.QImage:
        """Render the current video frame and all active overlays into a standalone QImage at any resolution."""
        if width is None or height is None:
            if self._pixmap and not self._pixmap.isNull():
                default_w = self._pixmap.width()
                default_h = self._pixmap.height()
            else:
                default_w = max(1, int(round(self.orig_video_width)))
                default_h = max(1, int(round(self.orig_video_height)))
            if width is None and height is None:
                width, height = default_w, default_h
            elif width is None:
                width = max(1, int(round(height * (default_w / max(1, default_h)))))
            else:
                height = max(1, int(round(width * (default_h / max(1, default_w)))))

        img = QtGui.QImage(max(1, int(width)), max(1, int(height)), QtGui.QImage.Format.Format_ARGB32)
        img.fill(QtGui.QColor('#0b0c10'))
        painter = QtGui.QPainter(img)
        try:
            self._paint_to(
                painter,
                img.width(),
                img.height(),
                include_interactive_chrome=include_interactive_chrome,
            )
        finally:
            painter.end()
        return img

    def _paint_to(
        self,
        painter: QtGui.QPainter,
        w_canvas: int,
        h_canvas: int,
        include_interactive_chrome: bool = True,
    ):
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.fillRect(QtCore.QRect(0, 0, w_canvas, h_canvas), QtGui.QColor('#0b0c10'))

        transform = self._get_image_transform(w_canvas=w_canvas, h_canvas=h_canvas)
        if transform is None:
            if include_interactive_chrome and self._is_decoding:
                self._draw_decoding_overlay(painter, QtCore.QRectF(0, 0, w_canvas, h_canvas))
            return

        x, y, target_w, target_h, _, _, sx, sy = transform

        if self._pixmap and not self._pixmap.isNull():
            target_rect = QtCore.QRect(x, y, target_w, target_h)

            # Direct drawPixmap avoiding CPU-side intermediate QPixmap allocation
            painter.drawPixmap(target_rect, self._pixmap)

            # 1. Overlay Foreground Segmentation Mask (Zarr Format_Indexed8)
            if self.show_mask and self._mask_info is not None:
                mask_qimg, xmin, ymin, side = self._mask_info
                mask_rect = QtCore.QRectF(
                    x + xmin * sx,
                    y + ymin * sy,
                    side * sx,
                    side * sy,
                )
                # Binary segmentation mask does not benefit from expensive bilinear Indexed8 filtering
                painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, False)
                painter.drawImage(mask_rect, mask_qimg)

            # 1b. Overlay Raw Detector Bounding Boxes (detections.parquet)
            if (
                self.show_detections
                and self._current_overlay is not None
                and self._current_overlay.all_detections
            ):
                for det in self._current_overlay.all_detections:
                    bbox = det.get('bbox_xyxy')
                    if not bbox or len(bbox) != 4:
                        continue
                    dx1, dy1, dx2, dy2 = bbox
                    if dx2 <= dx1 or dy2 <= dy1:
                        continue

                    rx = x + dx1 * sx
                    ry = y + dy1 * sy
                    rw = (dx2 - dx1) * sx
                    rh = (dy2 - dy1) * sy
                    det_rect = QtCore.QRectF(rx, ry, rw, rh)

                    painter.setPen(self._DET_BOX_PEN)
                    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                    painter.drawRect(det_rect)

                    det_score = det.get('det_score')
                    if det_score is not None and np.isfinite(det_score):
                        score_text = f'{float(det_score):.2f}'
                        painter.setFont(self._BADGE_FONT)
                        text_h = self._BADGE_FM.height()

                        tab_w = self._DET_TAB_WIDTH_PX
                        tab_h = text_h + 2.0
                        tab_x = rx + rw - tab_w
                        tab_y = ry
                        score_rect = QtCore.QRectF(tab_x, tab_y, tab_w, tab_h)

                        painter.setPen(self._DET_BADGE_BORDER_PEN)
                        painter.setBrush(self._DET_BADGE_BG_BRUSH)
                        painter.drawRect(score_rect)

                        painter.setPen(self._DET_BADGE_TEXT_PEN)
                        painter.drawText(score_rect, QtCore.Qt.AlignmentFlag.AlignCenter, score_text)

            # 2. Overlay Bounding Box (Parquet)
            if (
                self.show_bbox
                and self._current_overlay is not None
                and self._current_overlay.subj_present
                and self._current_overlay.bbox_xyxy is not None
            ):
                bx1, by1, bx2, by2 = self._current_overlay.bbox_xyxy
                if bx2 > bx1 and by2 > by1:
                    rx = x + bx1 * sx
                    ry = y + by1 * sy
                    rw = (bx2 - bx1) * sx
                    rh = (by2 - by1) * sy
                    rect = QtCore.QRectF(rx, ry, rw, rh)

                    # Neon cyan boundary only (no interior fill)
                    painter.setPen(self._BOX_PEN)
                    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                    painter.drawRoundedRect(rect, 3.0, 3.0)

                    # High-tech corner bracket accents (batched drawLines)
                    c_len = min(12.0, rw * 0.25, rh * 0.25)
                    painter.setPen(self._CORNER_PEN)
                    corner_lines = [
                        QtCore.QLineF(rx, ry, rx + c_len, ry),
                        QtCore.QLineF(rx, ry, rx, ry + c_len),
                        QtCore.QLineF(rx + rw, ry, rx + rw - c_len, ry),
                        QtCore.QLineF(rx + rw, ry, rx + rw, ry + c_len),
                        QtCore.QLineF(rx, ry + rh, rx + c_len, ry + rh),
                        QtCore.QLineF(rx, ry + rh, rx, ry + rh - c_len),
                        QtCore.QLineF(rx + rw, ry + rh, rx + rw - c_len, ry + rh),
                        QtCore.QLineF(rx + rw, ry + rh, rx + rw, ry + rh - c_len),
                    ]
                    painter.drawLines(corner_lines)

                    # Re-ID Confidence badge pill
                    if self.show_reid_label:
                        sim = self._current_overlay.reid_cosine_sim
                        label_text = f'RE-ID {sim:.2f}' if sim > 0 else 'TARGET'
                        painter.setFont(self._BADGE_FONT)
                        fm = self._BADGE_FM
                        text_w = fm.horizontalAdvance(label_text)
                        text_h = fm.height()

                        badge_w = text_w + 12
                        badge_h = text_h + 4
                        badge_y = ry - badge_h - 2 if (ry - badge_h - 2) >= y else ry + 4
                        badge_rect = QtCore.QRectF(rx + 2, badge_y, badge_w, badge_h)

                        painter.setPen(self._BADGE_BORDER_PEN)
                        painter.setBrush(self._BADGE_BG_BRUSH)
                        painter.drawRoundedRect(badge_rect, 3.0, 3.0)

                        painter.setPen(self._BADGE_TEXT_PEN)
                        painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, label_text)

            # 3. Overlay Monocular Human Pose / Skeleton
            if self.show_pose and self._current_overlay is not None:
                # Wireframe polylines (Stage 8 reprojection)
                if self._current_overlay.bone_polylines:
                    painter.setPen(self._REPROJ_PEN)
                    reproj_lines = []
                    for poly in self._current_overlay.bone_polylines:
                        for i in range(len(poly) - 1):
                            reproj_lines.append(QtCore.QLineF(
                                x + poly[i][0] * sx,
                                y + poly[i][1] * sy,
                                x + poly[i + 1][0] * sx,
                                y + poly[i + 1][1] * sy,
                            ))
                    if reproj_lines:
                        painter.drawLines(reproj_lines)

                # 2D Keypoints & Skeleton (Stage 4 dense / Stage 1 monocular)
                elif self._current_overlay.keypoints_2d is not None:
                    kps = self._current_overlay.keypoints_2d
                    confs = self._current_overlay.keypoint_confs
                    k_count = len(kps)

                    if k_count == 23:
                        bones = XSENS_BONES
                    elif k_count == 26:
                        bones = HALPE26_BONES
                    elif k_count == 17:
                        bones = COCO_BONES
                    else:
                        bones = []

                    painter.setPen(self._BONE_PEN)
                    bone_lines = []
                    for j1, j2 in bones:
                        if j1 < k_count and j2 < k_count:
                            if confs is None or (confs[j1] > 0.2 and confs[j2] > 0.2):
                                bone_lines.append(QtCore.QLineF(
                                    x + kps[j1, 0] * sx,
                                    y + kps[j1, 1] * sy,
                                    x + kps[j2, 0] * sx,
                                    y + kps[j2, 1] * sy,
                                ))
                    if bone_lines:
                        painter.drawLines(bone_lines)

                    # Joint node markers
                    painter.setPen(self._JOINT_BORDER_PEN)
                    for idx, pt in enumerate(kps):
                        if confs is None or confs[idx] > 0.2:
                            kx = x + pt[0] * sx
                            ky = y + pt[1] * sy
                            painter.setBrush(self._HEAD_BRUSH if idx < 7 else self._BODY_BRUSH)
                            painter.drawEllipse(QtCore.QPointF(kx, ky), 2.5, 2.5)

        # 4. Interactive Pink Area-of-Interest Bounding Box
        if self._roi_visible and self._roi_bbox is not None:
            vx1, vy1, vx2, vy2 = self._roi_bbox
            rx1 = x + vx1 * sx
            ry1 = y + vy1 * sy
            rx2 = x + vx2 * sx
            ry2 = y + vy2 * sy
            roi_rect = QtCore.QRectF(rx1, ry1, rx2 - rx1, ry2 - ry1)

            painter.fillRect(roi_rect, self._ROI_WASH_BRUSH)
            painter.setPen(self._ROI_BORDER_PEN)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawRect(roi_rect)

            # Corner and edge midpoint handles for cropping
            half_h = 3.5
            mx = 0.5 * (rx1 + rx2)
            my = 0.5 * (ry1 + ry2)
            handle_pts = (
                (rx1, ry1), (mx, ry1), (rx2, ry1),
                (rx1, my), (rx2, my),
                (rx1, ry2), (mx, ry2), (rx2, ry2),
            )
            painter.setPen(self._ROI_HANDLE_PEN)
            painter.setBrush(self._ROI_HANDLE_FILL_BRUSH)
            for hx, hy in handle_pts:
                painter.drawRect(QtCore.QRectF(hx - half_h, hy - half_h, half_h * 2.0, half_h * 2.0))

            # Sticky trash icon button in the top-right outer corner (live widget only)
            trash_rect = self._get_roi_trash_rect() if include_interactive_chrome else None
            if trash_rect is not None:
                bg_brush = self._ROI_TRASH_HOVER_BG_BRUSH if self._roi_trash_hovered else self._ROI_TRASH_BG_BRUSH
                border_pen = self._ROI_TRASH_HOVER_BORDER_PEN if self._roi_trash_hovered else self._ROI_TRASH_BORDER_PEN
                icon_pen = self._ROI_TRASH_HOVER_ICON_PEN if self._roi_trash_hovered else self._ROI_TRASH_ICON_PEN

                painter.setPen(border_pen)
                painter.setBrush(bg_brush)
                painter.drawRoundedRect(trash_rect, 4.0, 4.0)

                cx = trash_rect.center().x()
                cy = trash_rect.center().y()
                painter.setPen(icon_pen)
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                # Lid handle + lid bar
                painter.drawLine(QtCore.QLineF(cx - 2.2, cy - 5.2, cx + 2.2, cy - 5.2))
                painter.drawLine(QtCore.QLineF(cx - 5.0, cy - 3.4, cx + 5.0, cy - 3.4))
                # Bin body
                painter.drawRect(QtCore.QRectF(cx - 3.6, cy - 3.4, 7.2, 8.2))
                # Inner vertical slats
                painter.drawLine(QtCore.QLineF(cx - 1.3, cy - 1.2, cx - 1.3, cy + 3.0))
                painter.drawLine(QtCore.QLineF(cx + 1.3, cy - 1.2, cx + 1.3, cy + 3.0))

        # 5. Semi-transparent "Decoding" overlay when background decoding lags navigation
        if include_interactive_chrome and self._is_decoding:
            self._draw_decoding_overlay(painter, QtCore.QRectF(x, y, target_w, target_h))

    def _draw_decoding_overlay(self, painter: QtGui.QPainter, rect: QtCore.QRectF):
        """Paint a semi-transparent dark scrim and centered 'Decoding' badge over `rect`."""
        painter.fillRect(rect, self._DECODING_SCRIM_BRUSH)

        text = 'Decoding'
        text_rect = self._DECODING_FM.boundingRect(text)
        pill_w = text_rect.width() + 28.0
        pill_h = text_rect.height() + 12.0
        pill_rect = QtCore.QRectF(
            rect.center().x() - pill_w * 0.5,
            rect.center().y() - pill_h * 0.5,
            pill_w,
            pill_h,
        )

        painter.setPen(self._DECODING_BORDER_PEN)
        painter.setBrush(self._DECODING_BADGE_BRUSH)
        painter.drawRoundedRect(pill_rect, 6.0, 6.0)

        painter.setFont(self._DECODING_FONT)
        painter.setPen(self._DECODING_TEXT_PEN)
        painter.drawText(pill_rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)


class AspectRatioContainer(QtWidgets.QWidget):
    """Container widget that constrains its child to the exact aspect ratio of the underlying video."""

    def __init__(
        self,
        child: Optional[QtWidgets.QWidget] = None,
        aspect_ratio: float = 16.0 / 9.0,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__(parent)
        self.child: Optional[QtWidgets.QWidget] = None
        self.aspect_ratio = aspect_ratio
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.setMinimumSize(QtCore.QSize(100, 56))
        if child is not None:
            self.set_child(child)

    def set_child(self, child: Optional[QtWidgets.QWidget]):
        """Attach or detach the managed child widget and update its aspect-locked geometry."""
        self.child = child
        if child is not None:
            if child.parentWidget() is not self:
                child.setParent(self)
            child.show()
            self._update_child_geometry()

    def set_aspect_ratio(self, ratio: float):
        if ratio > 0.1:
            self.aspect_ratio = ratio
            self._update_child_geometry()

    def _update_child_geometry(self):
        if self.child is None or self.child.parentWidget() is not self:
            return
        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0:
            return
        top_bar = getattr(self.child, 'top_bar', None)
        extra_h = top_bar.sizeHint().height() if top_bar is not None and top_bar.isVisible() else 0
        avail_h = max(1, h - extra_h)

        target_w = w
        video_h = int(w / self.aspect_ratio)
        if video_h > avail_h:
            video_h = avail_h
            target_w = int(avail_h * self.aspect_ratio)
        target_h = min(h, video_h + extra_h)
        x = (w - target_w) // 2
        y = (h - target_h) // 2
        self.child.setGeometry(x, y, max(1, target_w), max(1, target_h))

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        self._update_child_geometry()


class _ExpandToggleButton(QtWidgets.QToolButton):
    """Crisp vector expand/collapse icon button for CameraViewportWidget top bars."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self._expanded: bool = False
        self._hovered: bool = False
        self.setFixedSize(20, 20)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setAutoRaise(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._sync_tooltip()

    def set_expanded(self, expanded: bool):
        expanded = bool(expanded)
        if self._expanded != expanded:
            self._expanded = expanded
            self._sync_tooltip()
            self.update()

    def is_expanded(self) -> bool:
        return self._expanded

    def _sync_tooltip(self):
        self.setToolTip('Restore 2x2 grid view (Esc)' if self._expanded else 'Expand camera view')

    def enterEvent(self, event: QtCore.QEvent):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        rect = QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        if self._hovered:
            bg = QtGui.QColor(56, 189, 248, 48)
            border = QtGui.QColor('#38bdf8')
            icon_color = QtGui.QColor('#ffffff')
        elif self._expanded:
            bg = QtGui.QColor(56, 189, 248, 34)
            border = QtGui.QColor('#38bdf8')
            icon_color = QtGui.QColor('#38bdf8')
        else:
            bg = QtGui.QColor(30, 41, 59, 175)
            border = QtGui.QColor('#334155')
            icon_color = QtGui.QColor('#cbd5e1')

        painter.setPen(QtGui.QPen(border, 1.0))
        painter.setBrush(QtGui.QBrush(bg))
        painter.drawRoundedRect(rect, 3.5, 3.5)

        pen = QtGui.QPen(
            icon_color,
            1.5,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
            QtCore.Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

        w = float(self.width())
        h = float(self.height())
        if not self._expanded:
            # Outward diagonal arrows (expand)
            # Top-right arrow
            painter.drawLine(QtCore.QLineF(w - 5.2, 5.2, w - 9.0, 5.2))
            painter.drawLine(QtCore.QLineF(w - 5.2, 5.2, w - 5.2, 9.0))
            painter.drawLine(QtCore.QLineF(w - 5.4, 5.4, w - 9.3, 9.3))
            # Bottom-left arrow
            painter.drawLine(QtCore.QLineF(5.2, h - 5.2, 9.0, h - 5.2))
            painter.drawLine(QtCore.QLineF(5.2, h - 5.2, 5.2, h - 9.0))
            painter.drawLine(QtCore.QLineF(5.4, h - 5.4, 9.3, h - 9.3))
        else:
            # Inward diagonal arrows (collapse / restore)
            # Top-right inward arrow
            painter.drawLine(QtCore.QLineF(w - 9.0, 9.0, w - 5.4, 9.0))
            painter.drawLine(QtCore.QLineF(w - 9.0, 9.0, w - 9.0, 5.4))
            painter.drawLine(QtCore.QLineF(w - 8.8, 8.8, w - 5.0, 5.0))
            # Bottom-left inward arrow
            painter.drawLine(QtCore.QLineF(9.0, h - 9.0, 5.4, h - 9.0))
            painter.drawLine(QtCore.QLineF(9.0, h - 9.0, 9.0, h - 5.4))
            painter.drawLine(QtCore.QLineF(8.8, h - 8.8, 5.0, h - 5.0))


class _VideoGridStage(QtWidgets.QWidget):
    """Hosts the 2x2 camera grid with an opaque full-area overlay for an expanded camera view."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.grid_layout = QtWidgets.QGridLayout(self)
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_layout.setSpacing(4)

        self.expanded_overlay = QtWidgets.QWidget(self)
        self.expanded_overlay.setStyleSheet('background-color: #0f1016;')
        self.expanded_overlay.hide()

        overlay_layout = QtWidgets.QVBoxLayout(self.expanded_overlay)
        overlay_layout.setContentsMargins(0, 0, 0, 0)
        overlay_layout.setSpacing(0)

        self.expanded_container = AspectRatioContainer(
            child=None,
            aspect_ratio=16.0 / 9.0,
            parent=self.expanded_overlay,
        )
        overlay_layout.addWidget(self.expanded_container, stretch=1)

    def sync_overlay_geometry(self):
        self.expanded_overlay.setGeometry(self.rect())
        if self.expanded_overlay.isVisible():
            self.expanded_overlay.raise_()
            layout = self.expanded_overlay.layout()
            if layout is not None:
                layout.activate()
            self.expanded_container._update_child_geometry()

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        self.sync_overlay_geometry()


class CameraViewportWidget(QtWidgets.QFrame):
    """Camera viewport card with border directly hugging the video frame and translucent badge overlays."""

    expand_toggled = QtCore.pyqtSignal(str)

    _TARGET_PRESENT_STYLE = """
        background-color: rgba(4, 47, 46, 0.90);
        color: #00f5d4;
        border: 1px solid #0d9488;
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 9px;
        font-weight: bold;
        font-family: Consolas, monospace;
    """
    _TARGET_ABSENT_STYLE = """
        background-color: rgba(30, 41, 59, 0.90);
        color: #94a3b8;
        border: 1px solid #475569;
        border-radius: 4px;
        padding: 2px 7px;
        font-size: 9px;
        font-weight: bold;
        font-family: Consolas, monospace;
    """

    def __init__(self, camera_id: str, label: str, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.camera_id = camera_id
        self.label_name = label
        self.current_frame_id: Optional[int] = None
        self._current_pixmap: Optional[QtGui.QPixmap] = None
        self._target_present_state: Optional[bool] = None
        self._last_badge_text: str = ''
        self._last_footer_text: str = ''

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

        # Top Header Bar (outside video canvas so badges never occlude video content)
        self.top_bar = QtWidgets.QWidget(self)
        self.top_bar.setStyleSheet('background-color: #12131c; border-bottom: 1px solid #282a36;')
        top_layout = QtWidgets.QHBoxLayout(self.top_bar)
        top_layout.setContentsMargins(6, 3, 6, 3)
        top_layout.setSpacing(6)

        self.header_badge = QtWidgets.QWidget(self.top_bar)
        h_layout = QtWidgets.QHBoxLayout(self.header_badge)
        h_layout.setContentsMargins(6, 2, 6, 2)
        h_layout.setSpacing(6)

        self.title_label = QtWidgets.QLabel(f'CAM: {self.label_name}')
        self.title_label.setStyleSheet('font-size: 10px; font-weight: 700; color: #38bdf8; background: transparent; border: none;')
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
        top_layout.addWidget(self.header_badge)
        top_layout.addStretch(1)

        # Target Badge (Top-Right of Header Bar)
        self.target_badge = QtWidgets.QLabel('TARGET', self.top_bar)
        self.target_badge.setStyleSheet("""
            background-color: rgba(18, 19, 28, 0.85);
            color: #00f5d4;
            border: 1px solid rgba(0, 245, 212, 0.4);
            border-radius: 4px;
            padding: 2px 7px;
            font-size: 9px;
            font-weight: bold;
            font-family: Consolas, monospace;
        """)
        self.target_badge.hide()
        top_layout.addWidget(self.target_badge)

        # Expand / Restore toggle icon button (Top-Right of Header Bar)
        self.expand_btn = _ExpandToggleButton(self.top_bar)
        self.expand_btn.clicked.connect(lambda: self.expand_toggled.emit(self.camera_id))
        top_layout.addWidget(self.expand_btn)

        layout.addWidget(self.top_bar)

        # Video Frame Canvas with Live Overlay Rendering
        self.canvas = VideoCanvasWidget(self)
        layout.addWidget(self.canvas, stretch=1)

        # Translucent Footer Overlay for Time and Frame
        self.footer_label = QtWidgets.QLabel('ToA: -- | Frame: --', self)
        self.footer_label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.footer_label.setStyleSheet("""
            background-color: rgba(18, 19, 28, 0.82);
            color: #f1f5f9;
            border: 1px solid rgba(148, 163, 184, 0.3);
            border-radius: 4px;
            padding: 2px 6px;
            font-size: 10px;
            font-family: Consolas, monospace;
        """)

    def set_expanded(self, expanded: bool):
        """Update expand/collapse icon state on this camera viewport."""
        self.expand_btn.set_expanded(expanded)

    def set_decoding(self, decoding: bool):
        """Show or hide the semi-transparent 'Decoding' overlay on this camera canvas."""
        self.canvas.set_decoding(decoding)

    def is_expanded(self) -> bool:
        """Return True if this camera viewport is currently expanded."""
        return self.expand_btn.is_expanded()

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        self.footer_label.adjustSize()
        self.footer_label.move(6, max(6, self.height() - self.footer_label.height() - 6))
        self.footer_label.raise_()

    def set_frame(
        self,
        frame_id: int,
        toa_s: float,
        image: QtGui.QImage,
        experiment_start_toa_s: float = 0.0,
        overlay_data: Optional[FrameOverlayData] = None,
        mask_info: Optional[Tuple[QtGui.QImage, float, float, float]] = None,
    ):
        """Update viewport with new decoded video frame, timestamp, and computer vision overlays."""
        self.current_frame_id = int(frame_id)
        self._current_pixmap = QtGui.QPixmap.fromImage(image)
        self.canvas.set_frame_and_overlay(
            self._current_pixmap,
            overlay_data=overlay_data,
            mask_info=mask_info,
        )

        # Update target badge status in top bar without reparsing stylesheets every frame
        if overlay_data is not None:
            is_present = overlay_data.subj_present
            sim = overlay_data.reid_cosine_sim
            badge_text = f'TARGET: RE-ID {sim:.2f}' if is_present else 'TARGET: ABSENT'
            if badge_text != self._last_badge_text:
                self._last_badge_text = badge_text
                self.target_badge.setText(badge_text)
                self.target_badge.adjustSize()

            if is_present != self._target_present_state:
                self._target_present_state = is_present
                self.target_badge.setStyleSheet(
                    self._TARGET_PRESENT_STYLE if is_present else self._TARGET_ABSENT_STYLE
                )

            if not self.target_badge.isVisible():
                self.target_badge.show()
        else:
            if self.target_badge.isVisible():
                self.target_badge.hide()

        rel_time_s = toa_s - experiment_start_toa_s if experiment_start_toa_s > 0 else 0.0
        time_str = format_relative_time(rel_time_s)
        footer_text = f'{time_str} | #{frame_id} | ToA: {toa_s:.4f}s'
        if footer_text != self._last_footer_text:
            self._last_footer_text = footer_text
            self.footer_label.setText(footer_text)
            self.footer_label.adjustSize()


class VideoGridDock(QtWidgets.QDockWidget):
    """Dockable 2x2 grid displaying synchronized feeds from four external cameras with CV overlays."""

    mask_chunk_ready = QtCore.pyqtSignal(str, int, int)

    def __init__(
        self,
        playback_engine: PlaybackEngine,
        parent: Optional[QtWidgets.QWidget] = None,
        hwaccel: Optional[str] = None,
        target_height: Optional[int] = 720,
    ):
        super().__init__('External Video Grid', parent)
        self.setObjectName('VideoGridDock')
        self.playback_engine = playback_engine
        self.hwaccel: Optional[str] = hwaccel
        self.target_height: Optional[int] = target_height
        self.overlay_manager: Optional[PipelineOverlayManager] = None

        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
            | QtCore.Qt.DockWidgetArea.TopDockWidgetArea
            | QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self._workers: Dict[str, VideoSeekerWorker] = {}
        self._viewports: Dict[str, CameraViewportWidget] = {}
        self._containers: Dict[str, AspectRatioContainer] = {}
        self._camera_order: List[str] = []
        self._expanded_camera_id: Optional[str] = None
        self._last_rendered_frames: Dict[str, Tuple[int, float]] = {}

        # Synchronized multi-view AOI bounding box staging buffers (per camera)
        self._roi_active: bool = False
        self._bbox_buffers: Dict[str, np.ndarray] = {}
        self._frame_idx_buffers: Dict[str, np.ndarray] = {}
        self._valid_buffers: Dict[str, np.ndarray] = {}
        self._toa_buffers: np.ndarray = np.empty((0,), dtype=np.float64)
        self._current_aoi_idx: Optional[int] = None
        self._editing_aoi_idx: Optional[int] = None
        self._syncing_aoi_jump: bool = False
        self._has_unsaved_changes: bool = False

        container = QtWidgets.QWidget()
        container.setStyleSheet('background-color: #0f1016;')
        root_layout = QtWidgets.QVBoxLayout(container)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(4)

        self.aoi_toolbar = self._build_aoi_toolbar()
        root_layout.addWidget(self.aoi_toolbar)

        self._grid_stage = _VideoGridStage(container)
        self.grid_layout = self._grid_stage.grid_layout
        root_layout.addWidget(self._grid_stage, stretch=1)

        self.setWidget(container)
        self._update_aoi_controls()

        self.playback_engine.time_changed.connect(self._on_time_changed)
        self.mask_chunk_ready.connect(
            self._on_mask_chunk_ready,
            QtCore.Qt.ConnectionType.QueuedConnection,
        )

    def _build_aoi_toolbar(self) -> QtWidgets.QWidget:
        """Construct the top bar for synchronized multi-view AOI capture and Zarr v3 export."""
        bar = QtWidgets.QWidget()
        bar.setStyleSheet("""
            QWidget {
                background-color: #161822;
                border: 1px solid #282a36;
                border-radius: 4px;
            }
            QLabel {
                border: none;
                background: transparent;
                color: #94a3b8;
                font-size: 11px;
            }
            QPushButton {
                background-color: #272738;
                color: #e2e8f0;
                border: 1px solid #3b3f54;
                border-radius: 4px;
                padding: 3px 10px;
                font-weight: 600;
                font-size: 11px;
            }
            QPushButton:hover:enabled {
                background-color: #35394d;
                border-color: #f472b6;
                color: #ffffff;
            }
            QPushButton:disabled {
                background-color: #1a1b26;
                color: #475569;
                border-color: #262938;
            }
            QLineEdit {
                background-color: #1e2030;
                color: #f1f5f9;
                border: 1px solid #3b3f54;
                border-radius: 4px;
                padding: 2px 4px;
                font-weight: 700;
                font-family: Consolas, monospace;
                font-size: 11px;
            }
            QLineEdit:focus {
                border-color: #f472b6;
                background-color: #272738;
            }
            QLineEdit:disabled {
                background-color: #1a1b26;
                color: #475569;
                border-color: #262938;
            }
        """)

        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(8, 3, 8, 3)
        layout.setSpacing(8)

        self.aoi_status_label = QtWidgets.QLabel('AOI Box: Inactive (double-click any view)')
        layout.addWidget(self.aoi_status_label)

        layout.addStretch(1)

        self.prev_aoi_btn = QtWidgets.QPushButton('Previous')
        self.prev_aoi_btn.setToolTip('Jump to previous AOI bounding box and sync timeline')
        self.prev_aoi_btn.clicked.connect(self.prev_aoi)
        layout.addWidget(self.prev_aoi_btn)

        self.aoi_index_input = QtWidgets.QLineEdit('0')
        self.aoi_index_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.aoi_index_input.setFixedWidth(44)
        self.aoi_index_input.setToolTip('Enter AOI seed box number (1-based) and press Enter to jump')
        self._aoi_index_validator = QtGui.QIntValidator(0, 0, self.aoi_index_input)
        self.aoi_index_input.setValidator(self._aoi_index_validator)
        self.aoi_index_input.returnPressed.connect(self._on_aoi_index_return_pressed)
        self.aoi_index_input.editingFinished.connect(self._on_aoi_index_entered)
        layout.addWidget(self.aoi_index_input)

        self.aoi_count_label = QtWidgets.QLabel('/ 0')
        self.aoi_count_label.setStyleSheet(
            'color: #f1f5f9; font-weight: 700; font-family: Consolas, monospace; border: none; background: transparent;'
        )
        layout.addWidget(self.aoi_count_label)

        self.next_aoi_btn = QtWidgets.QPushButton('Next')
        self.next_aoi_btn.setToolTip('Jump to next AOI bounding box and sync timeline')
        self.next_aoi_btn.clicked.connect(self.next_aoi)
        layout.addWidget(self.next_aoi_btn)

        self.add_aoi_btn = QtWidgets.QPushButton('Add')
        self.add_aoi_btn.setToolTip('Append current 4-view pink bounding boxes and frame IDs to staging buffers')
        self.add_aoi_btn.clicked.connect(self.add_current_aoi)
        layout.addWidget(self.add_aoi_btn)

        self.load_aoi_btn = QtWidgets.QPushButton('Load')
        self.load_aoi_btn.setToolTip('Load an existing .zarr AOI collection to inspect or extend with new adds')
        self.load_aoi_btn.clicked.connect(self._on_load_aoi_clicked)
        layout.addWidget(self.load_aoi_btn)

        self.export_aoi_btn = QtWidgets.QPushButton('Export')
        self.export_aoi_btn.setToolTip('Export staged bounding boxes and frame IDs to a single .zarr (v3) store')
        self.export_aoi_btn.clicked.connect(self._on_export_aoi_clicked)
        layout.addWidget(self.export_aoi_btn)

        self.clear_aoi_btn = QtWidgets.QPushButton('Clear')
        self.clear_aoi_btn.setToolTip('Clear staged AOI bounding box and frame ID buffers')
        self.clear_aoi_btn.clicked.connect(self.clear_aoi_buffers)
        layout.addWidget(self.clear_aoi_btn)

        return bar

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(1150, 480)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(300, 200)

    @property
    def added_aoi_count(self) -> int:
        if not self._frame_idx_buffers:
            return 0
        return min(len(arr) for arr in self._frame_idx_buffers.values())

    @property
    def has_unsaved_changes(self) -> bool:
        """Return True if staged AOI boxes have been added or edited since last export/load."""
        return self._has_unsaved_changes and self.added_aoi_count > 0

    def _update_aoi_controls(self):
        count = self.added_aoi_count
        has_cameras = len(self._camera_order) > 0
        any_roi_visible = self._roi_active and any(
            vp.canvas.is_roi_visible() for vp in self._viewports.values()
        )
        with QtCore.QSignalBlocker(self.aoi_index_input):
            if count > 0:
                self._aoi_index_validator.setRange(1, count)
                self.aoi_index_input.setEnabled(True)
                if self._current_aoi_idx is not None:
                    self.aoi_index_input.setText(str(self._current_aoi_idx + 1))
                else:
                    self.aoi_index_input.setText('')
            else:
                self._aoi_index_validator.setRange(0, 0)
                self.aoi_index_input.setEnabled(False)
                self.aoi_index_input.setText('0')
        self.aoi_count_label.setText(f'/ {count}')

        self.add_aoi_btn.setEnabled(any_roi_visible and has_cameras)
        self.export_aoi_btn.setEnabled(count > 0)
        self.clear_aoi_btn.setEnabled(count > 0)
        self.prev_aoi_btn.setEnabled(count > 0 and (self._current_aoi_idx is None or self._current_aoi_idx > 0))
        self.next_aoi_btn.setEnabled(count > 0 and (self._current_aoi_idx is None or self._current_aoi_idx < count - 1))

        if self._roi_active:
            self.aoi_status_label.setText('AOI Box: Active (drag edges to crop, drag box to move, double-click to hide)')
            self.aoi_status_label.setStyleSheet(
                'color: #f472b6; font-weight: 600; font-size: 11px; border: none; background: transparent;'
            )
        else:
            self.aoi_status_label.setText('AOI Box: Inactive (double-click any view)')
            self.aoi_status_label.setStyleSheet(
                'color: #94a3b8; font-size: 11px; border: none; background: transparent;'
            )

    def set_roi_active(self, active: bool):
        """Show or hide synchronized pink AOI bounding boxes across all camera views."""
        self._roi_active = bool(active)
        if not self._roi_active:
            self._editing_aoi_idx = None
        for viewport in self._viewports.values():
            viewport.canvas.set_roi_visible(self._roi_active)
        self._update_aoi_controls()

    def _on_canvas_double_clicked(self):
        self.set_roi_active(not self._roi_active)

    def _on_canvas_roi_trashed(self, cam_id: str):
        """Handle trash icon click on one camera: keep other views and mark row absent if editing."""
        if self._editing_aoi_idx is not None and 0 <= self._editing_aoi_idx < self.added_aoi_count:
            idx = self._editing_aoi_idx
            self._bbox_buffers[cam_id][idx] = np.array([np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
            self._frame_idx_buffers[cam_id][idx] = np.int64(-1)
            self._valid_buffers[cam_id][idx] = False
            self._has_unsaved_changes = True
        self._update_aoi_controls()

    def _register_viewport(
        self,
        camera_id: str,
        viewport: CameraViewportWidget,
        row: int,
        col: int,
        aspect_ratio: float = 16.0 / 9.0,
    ) -> AspectRatioContainer:
        """Register a camera viewport in the grid and connect synchronized AOI signals."""
        self._viewports[camera_id] = viewport
        if camera_id not in self._camera_order:
            self._camera_order.append(camera_id)
        if camera_id not in self._bbox_buffers:
            self._bbox_buffers[camera_id] = np.empty((0, 4), dtype=np.float32)
        if camera_id not in self._frame_idx_buffers:
            self._frame_idx_buffers[camera_id] = np.empty((0,), dtype=np.int64)
        if camera_id not in self._valid_buffers:
            self._valid_buffers[camera_id] = np.empty((0,), dtype=bool)

        viewport.canvas.double_clicked.connect(self._on_canvas_double_clicked)
        viewport.canvas.roi_trashed.connect(lambda cid=camera_id: self._on_canvas_roi_trashed(cid))
        viewport.expand_toggled.connect(self.toggle_expand_camera)
        if self._roi_active:
            viewport.canvas.set_roi_visible(True)

        aspect_container = AspectRatioContainer(viewport, aspect_ratio=aspect_ratio, parent=self._grid_stage)
        self._containers[camera_id] = aspect_container
        self.grid_layout.addWidget(aspect_container, row, col)
        self._update_aoi_controls()
        return aspect_container

    @property
    def expanded_camera_id(self) -> Optional[str]:
        """Return the camera_id currently expanded to fill the 2x2 grid, or None."""
        return self._expanded_camera_id

    def expand_camera(self, camera_id: str) -> bool:
        """Expand the selected camera viewport over the 2x2 grid while other views keep rendering underneath."""
        if camera_id not in self._viewports or camera_id not in self._containers:
            return False
        if self._expanded_camera_id == camera_id:
            return True
        if self._expanded_camera_id is not None:
            self.collapse_camera()

        viewport = self._viewports[camera_id]
        orig_container = self._containers[camera_id]

        self._expanded_camera_id = camera_id
        self._grid_stage.expanded_container.aspect_ratio = orig_container.aspect_ratio
        self._grid_stage.expanded_container.set_child(viewport)
        viewport.set_expanded(True)

        self._grid_stage.expanded_overlay.show()
        self._grid_stage.sync_overlay_geometry()
        viewport.canvas.update()
        return True

    def collapse_camera(self) -> bool:
        """Restore the expanded camera viewport back into its 2x2 grid cell."""
        if self._expanded_camera_id is None:
            return False

        cam_id = self._expanded_camera_id
        self._expanded_camera_id = None

        viewport = self._viewports.get(cam_id)
        orig_container = self._containers.get(cam_id)

        self._grid_stage.expanded_container.child = None
        self._grid_stage.expanded_overlay.hide()

        if viewport is not None:
            viewport.set_expanded(False)
            if orig_container is not None:
                orig_container.set_child(viewport)
            viewport.canvas.update()
        return True

    def toggle_expand_camera(self, camera_id: str):
        """Toggle expanded full-grid view for the given camera."""
        if self._expanded_camera_id == camera_id:
            self.collapse_camera()
        else:
            self.expand_camera(camera_id)

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        if event.key() == QtCore.Qt.Key.Key_Escape and self._expanded_camera_id is not None:
            self.collapse_camera()
            event.accept()
            return
        super().keyPressEvent(event)

    def add_current_aoi(self) -> int:
        """Append each camera's current pink bounding box and frame index to its numpy staging buffer."""
        if not self._roi_active or not self._camera_order:
            return self.added_aoi_count
        if not any(vp.canvas.is_roi_visible() for vp in self._viewports.values()):
            return self.added_aoi_count

        current_toa_s = float(self.playback_engine.current_toa_s)
        for cam_id in self._camera_order:
            viewport = self._viewports[cam_id]
            bbox = viewport.canvas.get_roi_bbox()
            if bbox is None:
                bbox_row = np.array([[np.nan, np.nan, np.nan, np.nan]], dtype=np.float32)
                frame_val = np.int64(-1)
                valid_val = False
            else:
                frame_id = viewport.current_frame_id
                if frame_id is None and cam_id in self._workers:
                    frame_id = self._workers[cam_id].get_frame_for_toa(current_toa_s)
                if frame_id is None:
                    frame_id = 0
                bbox_row = np.array([bbox], dtype=np.float32)
                frame_val = np.int64(frame_id)
                valid_val = True

            self._bbox_buffers[cam_id] = np.vstack([self._bbox_buffers[cam_id], bbox_row])
            self._frame_idx_buffers[cam_id] = np.append(self._frame_idx_buffers[cam_id], frame_val)
            self._valid_buffers[cam_id] = np.append(self._valid_buffers[cam_id], valid_val)

        self._toa_buffers = np.append(self._toa_buffers, np.float64(current_toa_s))
        self._current_aoi_idx = self.added_aoi_count - 1
        self._editing_aoi_idx = None
        self._has_unsaved_changes = True
        self._update_aoi_controls()
        return self.added_aoi_count

    def clear_aoi_buffers(self):
        """Clear all staged AOI bounding boxes and frame indices."""
        for cam_id in self._camera_order:
            self._bbox_buffers[cam_id] = np.empty((0, 4), dtype=np.float32)
            self._frame_idx_buffers[cam_id] = np.empty((0,), dtype=np.int64)
            self._valid_buffers[cam_id] = np.empty((0,), dtype=bool)
        self._toa_buffers = np.empty((0,), dtype=np.float64)
        self._current_aoi_idx = None
        self._editing_aoi_idx = None
        self._has_unsaved_changes = False
        self._update_aoi_controls()

    def _resolve_toa_for_aoi_index(self, index: int) -> Optional[float]:
        """Resolve the synchronized `toa_s` timestamp for staged AOI entry `index`."""
        cam_toas: List[float] = []
        for cam_id in self._camera_order:
            worker = self._workers.get(cam_id)
            frame_arr = self._frame_idx_buffers.get(cam_id)
            valid_arr = self._valid_buffers.get(cam_id)
            is_valid = True if valid_arr is None or index >= len(valid_arr) else bool(valid_arr[index])
            if is_valid and worker is not None and frame_arr is not None and index < len(frame_arr):
                fid = int(frame_arr[index])
                if 0 <= fid < len(worker.toas):
                    cam_toas.append(float(worker.toas[fid]))
        if cam_toas:
            return float(np.median(cam_toas))
        if 0 <= index < len(self._toa_buffers):
            toa = float(self._toa_buffers[index])
            if np.isfinite(toa):
                return toa
        return None

    def jump_to_aoi(self, index: int) -> bool:
        """Jump to staged AOI entry `index`, showing its valid bboxes and syncing timeline & modalities."""
        count = self.added_aoi_count
        if count <= 0 or index < 0 or index >= count:
            return False

        self._current_aoi_idx = int(index)
        self._roi_active = True

        for cam_id in self._camera_order:
            viewport = self._viewports.get(cam_id)
            bbox_arr = self._bbox_buffers.get(cam_id)
            valid_arr = self._valid_buffers.get(cam_id)
            if viewport is None or bbox_arr is None or index >= len(bbox_arr):
                continue
            is_valid = True if valid_arr is None or index >= len(valid_arr) else bool(valid_arr[index])
            if is_valid and not np.isnan(bbox_arr[index]).any():
                x1, y1, x2, y2 = (float(v) for v in bbox_arr[index])
                viewport.canvas.set_roi_visible(True)
                viewport.canvas.set_roi_bbox((x1, y1, x2, y2))
            else:
                viewport.canvas.set_roi_visible(False)

        target_toa_s = self._resolve_toa_for_aoi_index(index)
        self._syncing_aoi_jump = True
        try:
            if target_toa_s is not None:
                self.playback_engine.pause()
                self.playback_engine.set_time(target_toa_s)
        finally:
            self._syncing_aoi_jump = False

        self._editing_aoi_idx = int(index)
        self._update_aoi_controls()
        return True

    def prev_aoi(self) -> bool:
        """Jump to the previous selected AOI bounding box entry."""
        count = self.added_aoi_count
        if count <= 0:
            return False
        if self._current_aoi_idx is None:
            target = count - 1
        else:
            target = max(0, self._current_aoi_idx - 1)
        return self.jump_to_aoi(target)

    def next_aoi(self) -> bool:
        """Jump to the next selected AOI bounding box entry."""
        count = self.added_aoi_count
        if count <= 0:
            return False
        if self._current_aoi_idx is None:
            target = 0
        else:
            target = min(count - 1, self._current_aoi_idx + 1)
        return self.jump_to_aoi(target)

    def _on_aoi_index_entered(self):
        """Jump to the 1-based AOI index entered by the user in the editable counter field."""
        count = self.added_aoi_count
        if count <= 0:
            self._update_aoi_controls()
            return
        text = self.aoi_index_input.text().strip()
        if not text:
            self._update_aoi_controls()
            return
        try:
            entered = int(text)
        except ValueError:
            self._update_aoi_controls()
            return
        target_idx = max(0, min(count - 1, entered - 1))
        if target_idx != self._current_aoi_idx or not self._roi_active:
            self.jump_to_aoi(target_idx)
        else:
            self._update_aoi_controls()

    def _on_aoi_index_return_pressed(self):
        """Commit the typed AOI index on Enter and release focus back to the main window."""
        self._on_aoi_index_entered()
        self.aoi_index_input.clearFocus()

    def load_aoi_zarr(self, input_path: str | Path) -> int:
        """Load an existing `.zarr` AOI collection into the staging buffers for inspection or extension."""
        src = Path(input_path)
        if not src.exists():
            raise FileNotFoundError(f'Zarr store not found: {src}')

        root = zarr.open_group(store=str(src), mode='r')
        if 'bboxes' not in root or 'frame_ids' not in root:
            raise ValueError('Invalid AOI Zarr store: missing "bboxes" or "frame_ids" groups.')

        bboxes_group = root['bboxes']
        frame_ids_group = root['frame_ids']

        if self._camera_order:
            target_cameras = list(self._camera_order)
        else:
            attr_cams = root.attrs.get('camera_ids')
            if attr_cams:
                target_cameras = [str(c) for c in attr_cams]
            else:
                target_cameras = [
                    k[4:] if k.startswith('cam_') else k
                    for k in sorted(bboxes_group.keys())
                ]

        if not target_cameras:
            raise ValueError('No camera datasets found in AOI Zarr store.')

        loaded_bboxes: Dict[str, np.ndarray] = {}
        loaded_frames: Dict[str, np.ndarray] = {}
        loaded_valid: Dict[str, np.ndarray] = {}
        valid_group = root['valid'] if 'valid' in root else None
        expected_len: Optional[int] = None

        for cam_id in target_cameras:
            cam_key = cam_id if cam_id.startswith('cam_') else f'cam_{cam_id}'
            if cam_key not in bboxes_group or cam_key not in frame_ids_group:
                raise ValueError(f'Missing dataset "{cam_key}" in AOI Zarr store.')

            b_arr = np.asarray(bboxes_group[cam_key][:], dtype=np.float32)
            f_arr = np.asarray(frame_ids_group[cam_key][:], dtype=np.int64)
            if b_arr.ndim != 2 or b_arr.shape[1] != 4:
                raise ValueError(f'Unexpected bbox shape {b_arr.shape} for "{cam_key}" (expected (N, 4)).')
            if f_arr.ndim != 1 or f_arr.shape[0] != b_arr.shape[0]:
                raise ValueError(f'Frame ID length {f_arr.shape} does not match bboxes {b_arr.shape} for "{cam_key}".')

            if expected_len is None:
                expected_len = int(b_arr.shape[0])
            elif int(b_arr.shape[0]) != expected_len:
                raise ValueError(f'Inconsistent number of timesteps across cameras for "{cam_key}".')

            if valid_group is not None and cam_key in valid_group:
                v_arr = np.asarray(valid_group[cam_key][:], dtype=bool)
                if v_arr.shape != (expected_len,):
                    raise ValueError(f'Unexpected valid mask shape {v_arr.shape} for "{cam_key}".')
            else:
                v_arr = (~np.isnan(b_arr).any(axis=1)) & (f_arr >= 0)

            loaded_bboxes[cam_id] = b_arr
            loaded_frames[cam_id] = f_arr
            loaded_valid[cam_id] = v_arr

        n_entries = expected_len or 0
        if 'toa_s' in root:
            loaded_toas = np.asarray(root['toa_s'][:], dtype=np.float64)
            if loaded_toas.shape != (n_entries,):
                loaded_toas = np.full((n_entries,), np.nan, dtype=np.float64)
        else:
            loaded_toas = np.full((n_entries,), np.nan, dtype=np.float64)

        if not self._camera_order:
            self._camera_order = list(target_cameras)
        self._bbox_buffers = loaded_bboxes
        self._frame_idx_buffers = loaded_frames
        self._valid_buffers = loaded_valid
        self._toa_buffers = loaded_toas
        self._has_unsaved_changes = False

        if n_entries > 0:
            self.jump_to_aoi(0)
        else:
            self._current_aoi_idx = None
            self._editing_aoi_idx = None
            self._update_aoi_controls()

        return n_entries

    def _on_load_aoi_clicked(self):
        dir_path = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            'Load Existing AOI Zarr Collection',
            '',
        )
        if not dir_path:
            return

        try:
            n_loaded = self.load_aoi_zarr(dir_path)
            QtWidgets.QMessageBox.information(
                self,
                'Load Complete',
                f'Loaded {n_loaded} multi-view AOI entries from:\n{dir_path}',
            )
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self,
                'Load Failed',
                f'Failed to load Zarr store:\n{e}',
            )

    def _compute_aoi_export_sort_order(self) -> np.ndarray:
        """Return a stable permutation sorting staged AOI samples by ascending frame ID."""
        n_entries = int(self.added_aoi_count)
        if n_entries <= 1 or not self._camera_order:
            return np.arange(n_entries, dtype=np.intp)

        # Prefer the first camera that is valid for every sample so per-camera
        # frame-index offsets cannot skew ordering when another camera is absent.
        for cam_id in self._camera_order:
            frame_arr = np.asarray(self._frame_idx_buffers[cam_id], dtype=np.int64)
            valid_arr = np.asarray(
                self._valid_buffers.get(cam_id, np.ones((n_entries,), dtype=bool)),
                dtype=bool,
            )
            if np.all(valid_arr & (frame_arr >= 0)):
                return np.argsort(frame_arr, kind='stable')

        # Fallback when every camera has at least one absent/invalid entry:
        # sort each sample by its minimum valid frame ID across cameras.
        max_int64 = np.iinfo(np.int64).max
        sort_keys = np.full((n_entries,), max_int64, dtype=np.int64)
        for cam_id in self._camera_order:
            frame_arr = np.asarray(self._frame_idx_buffers[cam_id], dtype=np.int64)
            valid_arr = np.asarray(
                self._valid_buffers.get(cam_id, np.ones((n_entries,), dtype=bool)),
                dtype=bool,
            )
            is_valid = valid_arr & (frame_arr >= 0)
            sort_keys = np.where(is_valid, np.minimum(sort_keys, frame_arr), sort_keys)

        return np.argsort(sort_keys, kind='stable')

    def export_aoi_zarr(self, output_path: str | Path) -> Path:
        """Export staged per-camera bounding boxes and frame IDs into a single Zarr v3 store."""
        if self.added_aoi_count <= 0:
            raise ValueError('No AOI frames have been added to export.')

        dest = Path(output_path)
        if dest.suffix.lower() != '.zarr':
            dest = dest.with_suffix('.zarr')

        sort_order = self._compute_aoi_export_sort_order()

        root = zarr.open_group(store=str(dest), mode='w', zarr_format=3)
        root.attrs['camera_ids'] = list(self._camera_order)
        root.attrs['num_frames'] = int(self.added_aoi_count)
        root.attrs['bbox_format'] = 'xyxy'

        bboxes_group = root.create_group('bboxes')
        frame_ids_group = root.create_group('frame_ids')
        valid_group = root.create_group('valid')

        for cam_id in self._camera_order:
            cam_key = cam_id if cam_id.startswith('cam_') else f'cam_{cam_id}'
            bbox_arr = np.asarray(self._bbox_buffers[cam_id], dtype=np.float32)[sort_order]
            frame_arr = np.asarray(self._frame_idx_buffers[cam_id], dtype=np.int64)[sort_order]
            valid_arr = np.asarray(
                self._valid_buffers.get(cam_id, np.ones((len(frame_arr),), dtype=bool)),
                dtype=bool,
            )[sort_order]

            b_ds = bboxes_group.create_array(cam_key, data=bbox_arr)
            b_ds.attrs['camera_id'] = cam_id
            b_ds.attrs['format'] = 'xyxy'
            b_ds.attrs['units'] = 'pixels'
            viewport = self._viewports.get(cam_id)
            if viewport is not None:
                b_ds.attrs['image_width'] = float(viewport.canvas.orig_video_width)
                b_ds.attrs['image_height'] = float(viewport.canvas.orig_video_height)

            f_ds = frame_ids_group.create_array(cam_key, data=frame_arr)
            f_ds.attrs['camera_id'] = cam_id

            v_ds = valid_group.create_array(cam_key, data=valid_arr)
            v_ds.attrs['camera_id'] = cam_id

        if len(self._toa_buffers) == self.added_aoi_count and np.all(np.isfinite(self._toa_buffers)):
            toa_arr = np.asarray(self._toa_buffers, dtype=np.float64)[sort_order]
            root.create_array('toa_s', data=toa_arr)

        self._has_unsaved_changes = False
        return dest

    def _on_export_aoi_clicked(self):
        if self.added_aoi_count <= 0:
            return

        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            'Export Multi-View AOI Bounding Boxes (Zarr v3)',
            'aoi_bboxes.zarr',
            'Zarr Store (*.zarr);;All Files (*)',
        )
        if not file_path:
            return

        try:
            dest = self.export_aoi_zarr(file_path)
            QtWidgets.QMessageBox.information(
                self,
                'Export Complete',
                f'Exported {self.added_aoi_count} multi-view frame entries ({len(self._camera_order)} cameras) to:\n{dest}',
            )
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self,
                'Export Failed',
                f'Failed to export Zarr v3 store:\n{e}',
            )

    def set_overlay_manager(self, manager: Optional[PipelineOverlayManager]):
        """Attach or detach the pipeline overlay manager for real-time overlay queries."""
        if self.overlay_manager is not None:
            self.overlay_manager.set_mask_ready_callback(None)
        self.overlay_manager = manager
        if self.overlay_manager is not None:
            self.overlay_manager.set_mask_ready_callback(self._emit_mask_chunk_ready)
        # Refresh current frames and kick off mask prefetch immediately
        for cam_id, worker in self._workers.items():
            frame_id = worker.get_frame_for_toa(self.playback_engine.current_toa_s)
            if self.overlay_manager is not None and self.overlay_manager.show_masks:
                self.overlay_manager.prefetch_for_frame(cam_id, frame_id)
            worker.request_frame(frame_id, self.playback_engine.current_toa_s)

    def _emit_mask_chunk_ready(self, cam_str: str, chunk_start: int, chunk_end: int):
        """Thread-safe bridge from background mask prefetch workers to the Qt GUI thread."""
        try:
            self.mask_chunk_ready.emit(cam_str, chunk_start, chunk_end)
        except RuntimeError:
            # Dock may already be destroyed during shutdown
            pass

    def _on_mask_chunk_ready(self, cam_str: str, chunk_start: int, chunk_end: int):
        """Apply a newly loaded mask chunk to any viewport currently displaying a frame in range."""
        if self.overlay_manager is None or not self.overlay_manager.show_masks:
            return
        for cam_id, viewport in self._viewports.items():
            if self.overlay_manager._normalize_cam_id(cam_id) != cam_str:
                continue
            ov = viewport.canvas._current_overlay
            if ov is not None and ov.v_idx is not None and chunk_start <= ov.v_idx < chunk_end:
                mask_info = self.overlay_manager.get_mask_and_bounds(cam_id, ov.v_idx, blocking=False)
                if mask_info is not None:
                    viewport.canvas.set_mask(mask_info)

    def set_overlay_visibility(
        self,
        show_bbox: Optional[bool] = None,
        show_mask: Optional[bool] = None,
        show_pose: Optional[bool] = None,
        show_reid_label: Optional[bool] = None,
        show_detections: Optional[bool] = None,
    ):
        """Update overlay visibility across all registered camera viewports."""
        if self.overlay_manager:
            if show_bbox is not None:
                self.overlay_manager.show_bboxes = show_bbox
            if show_mask is not None:
                self.overlay_manager.show_masks = show_mask
            if show_pose is not None:
                self.overlay_manager.show_poses = show_pose
            if show_reid_label is not None:
                self.overlay_manager.show_reid_labels = show_reid_label
            if show_detections is not None:
                self.overlay_manager.show_detections = show_detections

        for cam_id, viewport in self._viewports.items():
            viewport.canvas.set_overlay_visibility(
                show_bbox=show_bbox,
                show_mask=show_mask,
                show_pose=show_pose,
                show_reid_label=show_reid_label,
                show_detections=show_detections,
            )
            if (
                show_mask is True
                and self.overlay_manager is not None
                and viewport.canvas._mask_info is None
                and viewport.canvas._current_overlay is not None
                and viewport.canvas._current_overlay.v_idx is not None
            ):
                mask_info = self.overlay_manager.get_mask_and_bounds(
                    cam_id,
                    viewport.canvas._current_overlay.v_idx,
                    blocking=False,
                )
                if mask_info is not None:
                    viewport.canvas.set_mask(mask_info)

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
        aspect_container = self._register_viewport(camera_id, viewport, row, col)

        worker = VideoSeekerWorker(
            unique_id=camera_id,
            video_path=video_path,
            toas=toas,
            fps=fps,
            hwaccel=self.hwaccel,
            target_height=self.target_height,
            parent=self,
        )
        if worker.aspect_ratio > 0.1:
            aspect_container.set_aspect_ratio(worker.aspect_ratio)
            if self._expanded_camera_id == camera_id:
                self._grid_stage.expanded_container.set_aspect_ratio(worker.aspect_ratio)

        # Pass true video resolution to canvas for pixel-perfect overlay alignment
        if worker._orig_width > 0 and worker._orig_height > 0:
            viewport.canvas.orig_video_width = float(worker._orig_width)
            viewport.canvas.orig_video_height = float(worker._orig_height)

        worker.frame_ready.connect(self._on_frame_ready)
        worker.decoding_state_changed.connect(self._on_decoding_state_changed)
        worker.start()
        self._workers[camera_id] = worker

        # Request initial frame
        initial_frame = worker.get_frame_for_toa(self.playback_engine.current_toa_s)
        worker.request_frame(initial_frame, self.playback_engine.current_toa_s)

    def _on_time_changed(self, current_toa_s: float):
        """Request nearest frame for each camera when timeline advances."""
        if not self._syncing_aoi_jump:
            self._editing_aoi_idx = None
        for cam_id, worker in self._workers.items():
            frame_id = worker.get_frame_for_toa(current_toa_s)
            if self.overlay_manager is not None and self.overlay_manager.show_masks:
                self.overlay_manager.prefetch_for_frame(cam_id, frame_id)
            worker.request_frame(frame_id, current_toa_s)

    def _on_decoding_state_changed(self, cam_id: str, is_decoding: bool):
        """Show or hide the per-camera 'Decoding' overlay while guarding against stale queued False."""
        viewport = self._viewports.get(cam_id)
        worker = self._workers.get(cam_id)
        if not viewport:
            return
        if worker is not None and not is_decoding and worker.is_decoding:
            return
        viewport.set_decoding(is_decoding)

    def _on_frame_ready(self, cam_id: str, frame_id: int, toa_s: float, image: QtGui.QImage):
        """Slot receiving asynchronously decoded frame with sensor-specific toa_s."""
        viewport = self._viewports.get(cam_id)
        if not viewport:
            return

        worker = self._workers.get(cam_id)
        if worker is None or not worker.is_decoding:
            viewport.set_decoding(False)

        overlay_data: Optional[FrameOverlayData] = None
        mask_info: Optional[Tuple[QtGui.QImage, float, float, float]] = None

        if self.overlay_manager is not None:
            overlay_data = self.overlay_manager.get_overlay_data(cam_id, frame_id)
            if overlay_data is not None and overlay_data.v_idx is not None and self.overlay_manager.show_masks:
                # Never stall the Qt GUI thread on mask disk I/O; cache misses load
                # asynchronously in background workers and deliver via mask_chunk_ready.
                mask_info = self.overlay_manager.get_mask_and_bounds(
                    cam_id,
                    overlay_data.v_idx,
                    blocking=False,
                )

        viewport.set_frame(
            frame_id=frame_id,
            toa_s=toa_s,
            image=image,
            experiment_start_toa_s=self.playback_engine.min_toa_s,
            overlay_data=overlay_data,
            mask_info=mask_info,
        )
        self._last_rendered_frames[cam_id] = (int(frame_id), float(toa_s))

    def wait_for_frames_settled(
        self,
        target_toa_s: Optional[float] = None,
        timeout_s: float = 3.0,
        resolve_masks: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Wait until all cameras have rendered the target frame for `target_toa_s` and resolve masks."""
        toa_s = float(self.playback_engine.current_toa_s if target_toa_s is None else target_toa_s)
        expected_frames: Dict[str, int] = {
            cam_id: worker.get_frame_for_toa(toa_s) for cam_id, worker in self._workers.items()
        }

        def _all_settled() -> bool:
            for cam_id, expected_fid in expected_frames.items():
                rendered = self._last_rendered_frames.get(cam_id)
                if rendered is None or rendered[0] != expected_fid:
                    return False
            return True

        if expected_frames and not _all_settled():
            loop = QtCore.QEventLoop()
            timer = QtCore.QTimer()
            timer.setSingleShot(True)

            def _check_settled(*_args):
                if _all_settled() and loop.isRunning():
                    loop.quit()

            connected_workers: List[VideoSeekerWorker] = []
            for worker in self._workers.values():
                worker.frame_ready.connect(_check_settled)
                connected_workers.append(worker)

            timer.timeout.connect(loop.quit)
            timer.start(max(1, int(timeout_s * 1000)))
            if not _all_settled():
                loop.exec()
            timer.stop()
            for worker in connected_workers:
                try:
                    worker.frame_ready.disconnect(_check_settled)
                except (RuntimeError, TypeError):
                    pass

        status: Dict[str, Dict[str, Any]] = {}
        for cam_id in self._camera_order:
            viewport = self._viewports.get(cam_id)
            expected_fid = expected_frames.get(cam_id)
            rendered = self._last_rendered_frames.get(cam_id)
            if rendered is None and viewport is not None and viewport.current_frame_id is not None:
                rendered = (int(viewport.current_frame_id), float(toa_s))

            mask_loaded = False
            if (
                resolve_masks
                and viewport is not None
                and self.overlay_manager is not None
                and self.overlay_manager.show_masks
            ):
                ov = viewport.canvas._current_overlay
                if ov is None and rendered is not None:
                    ov = self.overlay_manager.get_overlay_data(cam_id, rendered[0])
                if ov is not None and ov.v_idx is not None:
                    mask_info = self.overlay_manager.get_mask_and_bounds(
                        cam_id,
                        ov.v_idx,
                        blocking=True,
                    )
                    if mask_info is not None:
                        viewport.canvas.set_mask(mask_info)
                        mask_loaded = True
            elif viewport is not None and viewport.canvas._mask_info is not None:
                mask_loaded = True

            status[cam_id] = {
                'expected_frame_id': expected_fid,
                'rendered_frame_id': rendered[0] if rendered is not None else None,
                'rendered_toa_s': rendered[1] if rendered is not None else None,
                'settled': (
                    True
                    if expected_fid is None
                    else (rendered is not None and rendered[0] == expected_fid)
                ),
                'mask_loaded': mask_loaded,
            }

        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.processEvents()
        return status

    def capture_camera_images(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Dict[str, QtGui.QImage]:
        """Render each registered camera viewport (with overlays) to a QImage at optional custom resolution."""
        images: Dict[str, QtGui.QImage] = {}
        for cam_id in self._camera_order:
            viewport = self._viewports.get(cam_id)
            if viewport is None:
                continue
            images[cam_id] = viewport.canvas.render_to_image(
                width=width,
                height=height,
                include_interactive_chrome=False,
            )
        return images

    def capture_grid_image(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> QtGui.QImage:
        """Capture the 2x2 external camera grid.

        When `width` and `height` are omitted and the grid widget is visible with a non-trivial size,
        captures the live widget directly; when custom dimensions are provided (or in headless/offscreen
        high-resolution capture), composites crisp offscreen-rendered camera tiles at the exact target size.
        """
        if width is None and height is None and self._grid_stage.width() > 32 and self._grid_stage.height() > 32:
            return self._grid_stage.grab().toImage()

        if self._expanded_camera_id and self._expanded_camera_id in self._viewports:
            vp = self._viewports[self._expanded_camera_id]
            return vp.canvas.render_to_image(
                width=width or 1920,
                height=height or 1080,
                include_interactive_chrome=False,
            )

        out_w = int(width or 1920)
        out_h = int(height or 1080)
        composite = QtGui.QImage(max(2, out_w), max(2, out_h), QtGui.QImage.Format.Format_ARGB32)
        composite.fill(QtGui.QColor('#0b0c10'))

        cams = list(self._camera_order)
        if not cams:
            return composite

        cols = 2 if len(cams) > 1 else 1
        rows = max(1, (len(cams) + cols - 1) // cols)
        gap = 4
        cell_w = max(1, (out_w - gap * (cols + 1)) // cols)
        cell_h = max(1, (out_h - gap * (rows + 1)) // rows)

        painter = QtGui.QPainter(composite)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            header_font = QtGui.QFont('Segoe UI', max(9, min(14, cell_h // 28)), QtGui.QFont.Weight.Bold)
            painter.setFont(header_font)
            for idx, cam_id in enumerate(cams):
                viewport = self._viewports.get(cam_id)
                if viewport is None:
                    continue
                r, c = divmod(idx, cols)
                x0 = gap + c * (cell_w + gap)
                y0 = gap + r * (cell_h + gap)
                tile = viewport.canvas.render_to_image(
                    width=cell_w,
                    height=cell_h,
                    include_interactive_chrome=False,
                )
                painter.drawImage(x0, y0, tile)

                # Subtle camera ID + frame badge in top-left corner of each tile
                fid = viewport.current_frame_id
                label_txt = f'Cam {cam_id}' + (f' | F#{fid}' if fid is not None else '')
                fm = QtGui.QFontMetrics(header_font)
                tw = fm.horizontalAdvance(label_txt) + 14
                th = fm.height() + 6
                badge_rect = QtCore.QRectF(x0 + 6, y0 + 6, tw, th)
                painter.setPen(QtGui.QPen(QtGui.QColor('#38bdf8'), 1.0))
                painter.setBrush(QtGui.QBrush(QtGui.QColor(15, 23, 42, 210)))
                painter.drawRoundedRect(badge_rect, 4.0, 4.0)
                painter.setPen(QtGui.QPen(QtGui.QColor('#f8fafc')))
                painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, label_txt)
        finally:
            painter.end()
        return composite

    def get_current_telemetry(self) -> Dict[str, Dict[str, Any]]:
        """Return JSON-serializable telemetry for each camera at its currently displayed frame."""
        telemetry: Dict[str, Dict[str, Any]] = {}
        for cam_id in self._camera_order:
            viewport = self._viewports.get(cam_id)
            if viewport is None:
                continue
            rendered = self._last_rendered_frames.get(cam_id)
            ov = viewport.canvas._current_overlay
            ov_dict: Optional[Dict[str, Any]] = None
            if ov is not None:
                kp_summary: Optional[Dict[str, Any]] = None
                if ov.keypoints_2d is not None:
                    confs = ov.keypoint_confs
                    kp_summary = {
                        'count': int(len(ov.keypoints_2d)),
                        'mean_conf': float(np.nanmean(confs)) if confs is not None and len(confs) > 0 else None,
                        'min_conf': float(np.nanmin(confs)) if confs is not None and len(confs) > 0 else None,
                        'valid_gt_0_2': int(np.sum(confs > 0.2)) if confs is not None else int(len(ov.keypoints_2d)),
                    }
                ov_dict = {
                    'cam_id': ov.cam_id,
                    'frame_idx': int(ov.frame_idx),
                    't_mid_sec': float(ov.t_mid_sec),
                    'subj_present': bool(ov.subj_present),
                    'reid_cosine_sim': float(ov.reid_cosine_sim),
                    'reid_margin': float(ov.reid_margin),
                    'target_prob': float(ov.target_prob),
                    'det_score': float(ov.det_score),
                    'track_id': int(ov.track_id),
                    'assoc_state': int(ov.assoc_state),
                    'bbox_xyxy': [float(v) for v in ov.bbox_xyxy] if ov.bbox_xyxy is not None else None,
                    'v_idx': int(ov.v_idx) if ov.v_idx is not None else None,
                    'num_detections': len(ov.all_detections) if ov.all_detections else 0,
                    'all_detections': [
                        {
                            'det_id': int(d.get('det_id', 0)),
                            'track_id': int(d.get('track_id', -1)),
                            'bbox_xyxy': [float(x) for x in d.get('bbox_xyxy', (0.0, 0.0, 0.0, 0.0))],
                            'det_score': float(d.get('det_score', 0.0)),
                            'reid_sim_anchor': float(d.get('reid_sim_anchor', 0.0)),
                            'reid_margin': float(d.get('reid_margin', 0.0)),
                            'target_prob': float(d.get('target_prob', 0.0)),
                            'is_target': bool(d.get('is_target', False)),
                            'assoc_state': int(d.get('assoc_state', 0)),
                        }
                        for d in (ov.all_detections or [])
                    ],
                    'keypoints_summary': kp_summary,
                    'has_bone_polylines': bool(ov.bone_polylines),
                }

            roi_bbox = viewport.canvas.get_roi_bbox()
            telemetry[cam_id] = {
                'frame_id': rendered[0] if rendered is not None else viewport.current_frame_id,
                'toa_s': rendered[1] if rendered is not None else None,
                'orig_resolution': [
                    int(round(viewport.canvas.orig_video_width)),
                    int(round(viewport.canvas.orig_video_height)),
                ],
                'has_mask': viewport.canvas._mask_info is not None,
                'roi_visible': viewport.canvas.is_roi_visible(),
                'roi_bbox_xyxy': [float(v) for v in roi_bbox] if roi_bbox is not None else None,
                'overlay': ov_dict,
            }
        return telemetry

    def list_aois(self) -> List[Dict[str, Any]]:
        """Return all staged multi-view AOI entries as JSON-serializable dicts."""
        entries: List[Dict[str, Any]] = []
        n = self.added_aoi_count
        t0 = float(self.playback_engine.min_toa_s)
        for idx in range(n):
            toa_s = float(self._toa_buffers[idx]) if idx < len(self._toa_buffers) else float('nan')
            cams_data: Dict[str, Any] = {}
            for cam_id in self._camera_order:
                b_arr = self._bbox_buffers.get(cam_id)
                f_arr = self._frame_idx_buffers.get(cam_id)
                v_arr = self._valid_buffers.get(cam_id)
                is_valid = bool(v_arr[idx]) if v_arr is not None and idx < len(v_arr) else False
                bbox = (
                    [float(x) for x in b_arr[idx]]
                    if is_valid and b_arr is not None and idx < len(b_arr) and not np.isnan(b_arr[idx]).any()
                    else None
                )
                fid = int(f_arr[idx]) if f_arr is not None and idx < len(f_arr) else -1
                cams_data[cam_id] = {'valid': is_valid, 'frame_id': fid, 'bbox_xyxy': bbox}
            entries.append(
                {
                    'index': idx,
                    'toa_s': toa_s if np.isfinite(toa_s) else None,
                    'rel_s': (toa_s - t0) if np.isfinite(toa_s) and t0 > 0 else None,
                    'cameras': cams_data,
                }
            )
        return entries

    def set_aoi_bboxes(
        self,
        bboxes_by_cam: Dict[str, Optional[Tuple[float, float, float, float]]],
        commit: bool = True,
    ) -> int:
        """Programmatically set per-camera AOI bounding boxes at the current timestamp and optionally commit."""
        self.set_roi_active(True)
        for cam_id in self._camera_order:
            viewport = self._viewports.get(cam_id)
            if viewport is None:
                continue
            bbox = bboxes_by_cam.get(cam_id)
            if bbox is None:
                viewport.canvas.set_roi_visible(False)
            else:
                viewport.canvas.set_roi_visible(True)
                viewport.canvas.set_roi_bbox(tuple(float(v) for v in bbox))
        if commit:
            return self.add_current_aoi()
        return self.added_aoi_count

    def delete_aoi(self, index: int) -> bool:
        """Remove staged AOI entry `index` across all camera buffers."""
        count = self.added_aoi_count
        if index < 0 or index >= count:
            return False
        for cam_id in self._camera_order:
            self._bbox_buffers[cam_id] = np.delete(self._bbox_buffers[cam_id], index, axis=0)
            self._frame_idx_buffers[cam_id] = np.delete(self._frame_idx_buffers[cam_id], index, axis=0)
            self._valid_buffers[cam_id] = np.delete(self._valid_buffers[cam_id], index, axis=0)
        if index < len(self._toa_buffers):
            self._toa_buffers = np.delete(self._toa_buffers, index, axis=0)
        new_count = self.added_aoi_count
        if new_count == 0:
            self._current_aoi_idx = None
            self._editing_aoi_idx = None
        else:
            self._current_aoi_idx = min(index, new_count - 1)
            self._editing_aoi_idx = None
        self._has_unsaved_changes = True
        self._update_aoi_controls()
        return True

    def stop_all(self):
        """Stop all background seeker workers and overlay manager prefetcher."""
        for worker in self._workers.values():
            worker.stop()
        if self.overlay_manager is not None:
            self.overlay_manager.set_mask_ready_callback(None)
            self.overlay_manager.stop()

    def closeEvent(self, event: QtGui.QCloseEvent):
        """Stop worker threads cleanly upon dock destruction."""
        self.stop_all()
        super().closeEvent(event)
