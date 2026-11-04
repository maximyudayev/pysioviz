"""
3D Reconstructed Kinematic Pose Skeleton Dock Widget (Xsens MVN).
Independently dockable and tileable 3D OpenGL viewport.
"""

import ast
from typing import Optional
import numpy as np
import h5py

from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph.opengl as gl

from pysioviz.qt.playback_engine import PlaybackEngine
from pysioviz.utils.time_utils import format_relative_time


# Standard Xsens 23-segment kinematic kinematic connectivity definition
XSENS_BONES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),  # Spine / Pelvis / Torso / Neck / Head
    (4, 7),
    (7, 8),
    (8, 9),
    (9, 10),  # Right Shoulder -> Hand
    (4, 11),
    (11, 12),
    (12, 13),
    (13, 14),  # Left Shoulder -> Hand
    (0, 15),
    (15, 16),
    (16, 17),
    (17, 18),  # Right Hip -> Foot
    (0, 19),
    (19, 20),
    (20, 21),
    (21, 22),  # Left Hip -> Foot
]


# Xsens MVN segment hierarchy (segment -> parent). Used to wire bones for recordings that
# only contain a subset of the 23 segments (e.g. lower-body configurations).
XSENS_SEGMENT_PARENTS = {
    'Pelvis': None,
    'L5': 'Pelvis',
    'L3': 'L5',
    'T12': 'L3',
    'T8': 'T12',
    'Neck': 'T8',
    'Head': 'Neck',
    'Right Shoulder': 'T8',
    'Right Upper Arm': 'Right Shoulder',
    'Right Forearm': 'Right Upper Arm',
    'Right Hand': 'Right Forearm',
    'Left Shoulder': 'T8',
    'Left Upper Arm': 'Left Shoulder',
    'Left Forearm': 'Left Upper Arm',
    'Left Hand': 'Left Forearm',
    'Right Upper Leg': 'Pelvis',
    'Right Lower Leg': 'Right Upper Leg',
    'Right Foot': 'Right Lower Leg',
    'Right Toe': 'Right Foot',
    'Left Upper Leg': 'Pelvis',
    'Left Lower Leg': 'Left Upper Leg',
    'Left Foot': 'Left Lower Leg',
    'Left Toe': 'Left Foot',
}


def bones_from_segment_names(names) -> list:
    """Connect each listed segment to its nearest ancestor that is also present.
    `names` may be a sequence or a string repr of a list (as HERMES writes 'Data headings')."""
    if isinstance(names, bytes):
        names = names.decode()
    if isinstance(names, str):
        try:
            names = ast.literal_eval(names)
        except (ValueError, SyntaxError):
            names = [s.strip(" '\"") for s in names.strip('[]').split(',')]
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
    index = {n: i for i, n in enumerate(names)}
    bones = []
    for i, name in enumerate(names):
        parent = XSENS_SEGMENT_PARENTS.get(name)
        while parent is not None and parent not in index:
            parent = XSENS_SEGMENT_PARENTS.get(parent)
        if parent is not None:
            bones.append((index[parent], i))
    return bones


class Pose3DDock(QtWidgets.QDockWidget):
    """Dockable 3D OpenGL skeleton viewport displaying reconstructed human movement."""

    def __init__(
        self,
        playback_engine: PlaybackEngine,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__('3D Pose Skeleton', parent)
        self.setObjectName('Pose3DDock')
        self.playback_engine = playback_engine
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
            | QtCore.Qt.DockWidgetArea.TopDockWidgetArea
            | QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self._pose_hdf5_path: Optional[str] = None
        self._pose_toas: np.ndarray = np.empty(0, dtype=np.float64)
        self._pose_positions: Optional[h5py.Dataset] = None
        self._pose_h5_file: Optional[h5py.File] = None
        self._bones = list(XSENS_BONES)

        # Camera framing settings: aim at skeleton mid-torso, minimal floor, full height
        self._target_pos = QtGui.QVector3D(0.0, 0.0, 0.85)
        self._target_distance = 1.70
        self._target_elevation = 6.0
        self._target_azimuth = -60.0

        self._build_ui()
        self.playback_engine.time_changed.connect(self._on_time_changed)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(360, 480)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(180, 160)

    def _build_ui(self):
        container = QtWidgets.QWidget()
        container.setStyleSheet('background-color: #0f1016;')
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        card = QtWidgets.QFrame()
        card.setStyleSheet("""
            QFrame {
                background-color: #0b0c10;
                border: 1px solid #282a36;
                border-radius: 6px;
            }
        """)
        card_layout = QtWidgets.QVBoxLayout(card)
        card_layout.setContentsMargins(6, 6, 6, 6)
        card_layout.setSpacing(4)

        # Header Title & Status
        header_row = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel('3D POSE SKELETON')
        title.setStyleSheet('font-size: 11px; font-weight: 700; color: #38bdf8;')
        header_row.addWidget(title)
        header_row.addStretch()

        self.pose_status_badge = QtWidgets.QLabel('STANDBY')
        self.pose_status_badge.setStyleSheet('color: #64748b; font-size: 9px; font-weight: bold;')
        header_row.addWidget(self.pose_status_badge)
        card_layout.addLayout(header_row)

        # Controls row
        ctrls_row = QtWidgets.QHBoxLayout()
        self.pose_center_checkbox = QtWidgets.QCheckBox('Center Root')
        self.pose_center_checkbox.setChecked(True)
        self.pose_center_checkbox.setStyleSheet('color: #94a3b8; font-size: 10px;')
        ctrls_row.addWidget(self.pose_center_checkbox)
        ctrls_row.addStretch()

        self.pose_reset_btn = QtWidgets.QPushButton('↺ Reset View')
        self.pose_reset_btn.setStyleSheet("""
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
        """)
        self.pose_reset_btn.clicked.connect(self._reset_camera)
        ctrls_row.addWidget(self.pose_reset_btn)
        card_layout.addLayout(ctrls_row)

        # 3D GL Viewport
        self.pose_view = gl.GLViewWidget()
        self.pose_view.setBackgroundColor('#10121a')
        self.pose_view.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self._reset_camera()

        # Minimal subtle floor reference directly under the feet
        self.grid = gl.GLGridItem()
        self.grid.setSize(x=1.8, y=1.8, z=0)
        self.grid.setSpacing(x=0.3, y=0.3, z=0.3)
        self.grid.setColor((45, 50, 70, 192))
        self.pose_view.addItem(self.grid)

        # Skeleton joint mesh & bone lines
        self.skeleton_lines = gl.GLLinePlotItem(
            pos=np.zeros((len(XSENS_BONES) * 2, 3), dtype=np.float32),
            color=QtGui.QColor('#38bdf8'),
            width=2.5,
            mode='lines',
        )
        self.pose_view.addItem(self.skeleton_lines)

        self.joints_scatter = gl.GLScatterPlotItem(
            pos=np.zeros((23, 3), dtype=np.float32),
            color=QtGui.QColor('#a855f7'),
            size=6.0,
        )
        self.pose_view.addItem(self.joints_scatter)

        card_layout.addWidget(self.pose_view, stretch=1)

        # Timestamp footer
        self.footer_label = QtWidgets.QLabel('ToA: -- | Sample: --')
        self.footer_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.footer_label.setStyleSheet('font-size: 10px; color: #94a3b8; font-family: Consolas, monospace;')
        card_layout.addWidget(self.footer_label)

        layout.addWidget(card)
        self.setWidget(container)

    def _reset_camera(self):
        """Set default camera distance and viewpoint angles framing the skeleton in full height."""
        self.pose_view.setCameraPosition(
            pos=self._target_pos,
            distance=self._target_distance,
            elevation=self._target_elevation,
            azimuth=self._target_azimuth,
        )

    def set_pose_dataset(
        self,
        hdf5_path: str,
        pos_ds_path: str = 'mvn-analyze/xsens_pose/position',
        toa_ds_path: str = 'mvn-analyze/xsens_pose/toa_s',
    ):
        """Link 3D pose HDF5 dataset and auto-frame the skeleton in full height."""
        self._pose_hdf5_path = hdf5_path
        try:
            self._pose_h5_file = h5py.File(hdf5_path, 'r')
            pos_ds_path, toa_ds_path = self._resolve_pose_paths(self._pose_h5_file, pos_ds_path, toa_ds_path)
            if pos_ds_path is None:
                print(f'3D pose: no pose position/time datasets found in {hdf5_path}', flush=True)
            else:
                print(f'3D pose: using {pos_ds_path} with timestamps {toa_ds_path}', flush=True)
                self._pose_positions = self._pose_h5_file[pos_ds_path]
                self._pose_toas = np.asarray(self._pose_h5_file[toa_ds_path]).ravel().astype(np.float64)

                headings = self._pose_positions.attrs.get('Data headings')
                self._bones = bones_from_segment_names(headings) if headings is not None else list(XSENS_BONES)

                # Compute skeleton height and center to frame the skeleton in full height with minimal ground
                if len(self._pose_positions) > 0:
                    first_sample = np.asarray(self._pose_positions[0], dtype=np.float32)
                    if first_sample.ndim == 1:
                        first_sample = first_sample.reshape(-1, 3)
                    z_min = float(np.nanmin(first_sample[:, 2]))
                    z_max = float(np.nanmax(first_sample[:, 2]))
                    skeleton_height = max(0.8, z_max - z_min)
                    center_z = float((z_min + z_max) / 2.0)
                    self._target_pos = QtGui.QVector3D(0.0, 0.0, center_z)
                    # Distance of ~1.15 * height frames the skeleton in full vertical height with minimal margins
                    self._target_distance = float(skeleton_height * 1.15)
                    self._reset_camera()

                self.pose_status_badge.setText('TRACKING')
                self.pose_status_badge.setStyleSheet('color: #22c55e; font-size: 9px; font-weight: bold;')
                self._on_time_changed(self.playback_engine.current_toa_s)
        except Exception as e:
            print(f'Error initializing 3D pose viewer: {e}', flush=True)

    @staticmethod
    def _resolve_pose_paths(h5: h5py.File, pos_ds_path: str, toa_ds_path: str):
        """Prefer the requested (preprocessed) datasets; otherwise fall back to the raw
        'xsens-pose' group, using 'toa_s' or 'process_time_s' as timestamps."""
        if pos_ds_path in h5 and toa_ds_path in h5:
            return pos_ds_path, toa_ds_path
        for group in ('mvn-analyze/xsens_pose', 'mvn-analyze/xsens-pose'):
            if f'{group}/position' not in h5:
                continue
            for toa_name in ('toa_s', 'process_time_s'):
                if f'{group}/{toa_name}' in h5:
                    return f'{group}/position', f'{group}/{toa_name}'
        return None, None

    def _on_time_changed(self, current_toa_s: float):
        """Render 3D skeleton for nearest timestamp from Xsens pose dataset."""
        if self._pose_positions is not None and self._pose_toas.size > 0:
            # Outside the pose recording: hide the skeleton instead of freezing on the first/last sample
            margin_s = 0.5
            in_range = self._pose_toas[0] - margin_s <= current_toa_s <= self._pose_toas[-1] + margin_s
            self.skeleton_lines.setVisible(in_range)
            self.joints_scatter.setVisible(in_range)
            if not in_range:
                start_rel = self._pose_toas[0] - self.playback_engine.min_toa_s
                end_rel = self._pose_toas[-1] - self.playback_engine.min_toa_s
                self.pose_status_badge.setText('NO DATA')
                self.pose_status_badge.setStyleSheet('color: #f59e0b; font-size: 9px; font-weight: bold;')
                self.footer_label.setText(
                    f'Pose recorded {format_relative_time(max(0.0, start_rel))} – {format_relative_time(max(0.0, end_rel))}'
                )
                return
            self.pose_status_badge.setText('TRACKING')
            self.pose_status_badge.setStyleSheet('color: #22c55e; font-size: 9px; font-weight: bold;')

            idx = int(np.searchsorted(self._pose_toas, current_toa_s))
            if idx >= len(self._pose_toas):
                idx = len(self._pose_toas) - 1
            if idx > 0 and abs(self._pose_toas[idx - 1] - current_toa_s) < abs(self._pose_toas[idx] - current_toa_s):
                idx = idx - 1

            pos = np.asarray(self._pose_positions[idx]).astype(np.float32)
            actual_toa_s = float(self._pose_toas[idx])
            self._render_pose(pos)

            rel_time_s = actual_toa_s - self.playback_engine.min_toa_s if self.playback_engine.min_toa_s > 0 else 0.0
            time_str = format_relative_time(rel_time_s)
            self.footer_label.setText(f'{time_str} | Sample #{idx} | ToA: {actual_toa_s:.4f}s')

    def _render_pose(self, positions_3d: np.ndarray):
        """Update 3D OpenGL joints and bone segments."""
        if positions_3d.ndim == 1:
            positions_3d = positions_3d.reshape(-1, 3)

        num_joints = positions_3d.shape[0]
        if num_joints == 0:
            return

        pts = positions_3d.copy()
        if self.pose_center_checkbox.isChecked():
            root_xy = pts[0, :2].copy()
            pts[:, 0] -= root_xy[0]
            pts[:, 1] -= root_xy[1]

        self.joints_scatter.setData(pos=pts)

        line_pts = []
        for i_start, i_end in self._bones:
            if i_start < num_joints and i_end < num_joints:
                line_pts.append(pts[i_start])
                line_pts.append(pts[i_end])

        if line_pts:
            self.skeleton_lines.setData(pos=np.asarray(line_pts, dtype=np.float32))

    def stop_all(self):
        if self._pose_h5_file is not None:
            try:
                self._pose_h5_file.close()
            except Exception:
                pass
            self._pose_h5_file = None

    def closeEvent(self, event: QtGui.QCloseEvent):
        self.stop_all()
        super().closeEvent(event)
