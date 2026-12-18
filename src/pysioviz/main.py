"""Interactive graphical user interface for HERMES data annotation and visualization."""

from __future__ import annotations

import ctypes
import argparse
import os
import signal
import sys
from pathlib import Path

try:
    # For Python 3.8+
    from importlib.metadata import PackageNotFoundError, version
except ImportError:
    # For Python < 3.8
    # pyrefly: ignore [missing-import]
    from importlib_metadata import PackageNotFoundError, version
try:
    __version__ = version('pysioviz')
except PackageNotFoundError:
    __version__ = 'NA'

from PyQt6 import QtCore, QtGui, QtWidgets
from pysioviz.qt.main_window import PysiovizMainWindow
from pysioviz.utils.types import HwAccelEnum

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
IMAGES_DIR = PACKAGE_DIR / 'assets' if (PACKAGE_DIR / 'assets').exists() else REPO_ROOT / 'assets'


def _get_icon(
    app: QtWidgets.QApplication,
) -> QtGui.QIcon:
    is_dark = app.styleHints().colorScheme() == QtCore.Qt.ColorScheme.Dark
    icon_path = IMAGES_DIR / f'icon_{"dark" if is_dark else "light"}.png'
    return QtGui.QIcon(str(icon_path))


def _update_icons(
    app: QtWidgets.QApplication,
    window: QtWidgets.QMainWindow,
) -> None:
    icon = _get_icon(app)
    app.setWindowIcon(icon)
    window.setWindowIcon(icon)


def _install_sigint_handler(window: PysiovizMainWindow) -> QtCore.QTimer:
    """Route terminal Ctrl+C (SIGINT) into the Qt event loop so exit confirmation runs cleanly."""
    pending_sigint = {'triggered': False}

    def _handle_sigint(_signum, _frame):
        pending_sigint['triggered'] = True

    signal.signal(signal.SIGINT, _handle_sigint)

    timer = QtCore.QTimer(window)
    timer.setInterval(150)

    def _poll_sigint():
        if pending_sigint['triggered']:
            pending_sigint['triggered'] = False
            window.request_close_from_signal()

    timer.timeout.connect(_poll_sigint)
    timer.start()
    return timer


def _positive_int(value: str) -> int:
    """Parse a strictly positive integer CLI argument."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'invalid integer value: {value!r}') from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f'must be a positive integer, got {value}')
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='PysioViz - Native Qt Desktop Multimodal Replay & Annotation Environment'
    )
    parser.add_argument(
        '--base-path',
        '-p',
        type=str,
        default=None,
        help='Path to multimodal recording session directory (containing HDF5 and MKV files)',
    )
    parser.add_argument(
        '--pipeline-dir',
        type=str,
        default=None,
        help='Optional path to gait analysis pipeline data directory containing stage artifacts (01_ingestion/, 04_landmarks/, 08_gui_telemetry/)',
    )
    parser.add_argument(
        '--overlay-parquet',
        type=str,
        default=None,
        help='Optional explicit path to Stage 1 frame_index.parquet artifact',
    )
    parser.add_argument(
        '--overlay-zarr',
        type=str,
        default=None,
        help='Optional explicit path to Stage 1 masks_and_kp2d.zarr store',
    )
    parser.add_argument(
        '--no-masks',
        action='store_true',
        help='Disable segmentation mask overlays by default for minimum CPU overhead',
    )
    parser.add_argument(
        '--hwaccel',
        type=str,
        choices=[e.value for e in HwAccelEnum],
        default=None,
        help='Optional FFmpeg hardware acceleration backend for video decoding (default: software decoding)',
    )
    parser.add_argument(
        '--target-height',
        type=_positive_int,
        default=720,
        help='Desired decoded video target height in pixels (default: 720)',
    )
    return parser


def main(argv: list[str] | None = None):
    # Decouple from python.exe so Windows taskbar shows custom icon
    if sys.platform == 'win32':
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                f'kuleuven.emedia.pysioviz.v{__version__.replace(".", "_")}'
            )
        except (AttributeError, OSError):
            pass

    args = _build_parser().parse_args(argv)

    # Native Qt PysiovizMainWindow Desktop App
    # Enable High DPI scaling
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts)

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName('PysioViz - HERMES')
    app.setOrganizationName('KU Leuven eMedia Lab')
    app.setApplicationVersion(__version__)

    # Set application font
    font = QtGui.QFont('Segoe UI', 10)
    app.setFont(font)

    session_path = args.base_path if args.base_path is not None and os.path.isdir(args.base_path) else None
    window = PysiovizMainWindow(
        session_path=session_path,
        pipeline_dir=args.pipeline_dir,
        overlay_parquet=args.overlay_parquet,
        overlay_zarr=args.overlay_zarr,
        hwaccel=args.hwaccel,
        target_height=args.target_height,
    )

    if args.no_masks:
        if hasattr(window, 'video_grid_dock'):
            window.video_grid_dock.set_overlay_visibility(show_mask=False)
        if hasattr(window, 'show_mask_action'):
            window.show_mask_action.setChecked(False)

    # Force creation of native Win32 HWND and apply window icon
    window.winId()
    _update_icons(app, window)

    # React to OS theme changes
    app.styleHints().colorSchemeChanged.connect(lambda _: _update_icons(app, window))

    window.showMaximized()

    # Route terminal Ctrl+C (SIGINT) through window.close() so unsaved-progress confirmation runs
    _sigint_timer = _install_sigint_handler(window)  # noqa: F841

    # Re-send WM_SETICON after startup once the event loop has settled
    #   to force Windows Taskbar to redraw and replace any fallback python.exe icon
    QtCore.QTimer.singleShot(150, lambda: _update_icons(app, window))

    sys.exit(app.exec())


if __name__ == '__main__':
    main()
