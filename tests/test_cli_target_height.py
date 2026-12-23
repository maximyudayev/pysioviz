"""Unit tests for the --target-height CLI argument and decoder plumbing."""

import os
import unittest
from unittest import mock
import numpy as np

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtCore, QtWidgets

from pysioviz import main as main_module
from pysioviz.qt.main_window import PysiovizMainWindow


class TestCliTargetHeight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def test_cli_parser_default_and_custom_target_height(self):
        parser = main_module._build_parser()
        self.assertEqual(parser.parse_args([]).target_height, 720)
        self.assertEqual(parser.parse_args(['--target-height', '1080']).target_height, 1080)

    def test_cli_parser_rejects_non_positive_target_height(self):
        parser = main_module._build_parser()
        for bad_val in ('0', '-480', 'abc'):
            with self.assertRaises(SystemExit):
                parser.parse_args(['--target-height', bad_val])

    def test_main_and_docks_propagate_target_height(self):
        created_windows = []
        fake_window = mock.MagicMock()

        def _make_window(**kw):
            created_windows.append(kw)
            return fake_window

        with (
            mock.patch.object(main_module.QtWidgets, 'QApplication', return_value=self.app)
        ), mock.patch.object(main_module, '_update_icons'), mock.patch.object(
            main_module, '_install_sigint_handler'
        ), mock.patch.object(
            main_module,
            'PysiovizMainWindow',
            side_effect=_make_window,
        ) as mock_win, mock.patch.object(self.app, 'exec', return_value=0), self.assertRaises(
            SystemExit
        ) as exit_ctx:
            main_module.main(['--target-height', '540'])

        self.assertEqual(exit_ctx.exception.code, 0)
        mock_win.assert_called_once()
        self.assertEqual(created_windows[0]['target_height'], 540)
        fake_window.showMaximized.assert_called_once_with()

    def test_main_window_propagates_target_height_to_video_workers(self):
        window = PysiovizMainWindow(target_height=540)
        try:
            self.assertFalse(window.isVisible())
            self.assertTrue(window.isMaximized())
            window.show()
            self.app.processEvents()
            self.assertTrue(window.isMaximized())
            self.assertEqual(window.target_height, 540)
            self.assertEqual(window.video_grid_dock.target_height, 540)
            self.assertEqual(window.ego_video_dock.target_height, 540)

            class _FakeWorker(QtCore.QObject):
                frame_ready = QtCore.pyqtSignal(str, int, float, object)
                decoding_state_changed = QtCore.pyqtSignal(str, bool)

                def __init__(self, **kwargs):
                    super().__init__()
                    self.kwargs = kwargs
                    self.aspect_ratio = 16.0 / 9.0
                    self._orig_width = 1920
                    self._orig_height = 1080
                    self.is_decoding = False

                def start(self):
                    pass

                def get_frame_for_toa(self, _toa_s: float) -> int:
                    return 0

                def request_frame(self, _frame_id: int, _toa_s: float):
                    pass

                def stop(self):
                    pass

            toas = np.array([0.0, 0.033], dtype=np.float64)
            with mock.patch(
                'pysioviz.qt.widgets.video_grid_dock.VideoSeekerWorker',
                side_effect=lambda **kw: _FakeWorker(**kw),
            ), mock.patch(
                'pysioviz.qt.widgets.egocentric_video_dock.VideoSeekerWorker',
                side_effect=lambda **kw: _FakeWorker(**kw),
            ):
                window.video_grid_dock.add_camera('40478064', 'Cam 40478064', 'cam.mkv', toas, 0, 0)
                window.ego_video_dock.set_egocentric_video('ego.mkv', toas)

            self.assertEqual(window.video_grid_dock._workers['40478064'].kwargs['target_height'], 540)
            self.assertEqual(window.ego_video_dock._ego_worker.kwargs['target_height'], 540)
        finally:
            window.close()


if __name__ == '__main__':
    unittest.main()
