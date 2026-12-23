"""Unit tests for the PysioViz in-process agent bridge, headless snapshot capture, and CLI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.request

import h5py
import numpy as np

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PyQt6 import QtCore, QtGui, QtWidgets

from pysioviz import main as main_module
from pysioviz.agent import AgentBridgeServer, AgentController
from pysioviz.agent import cli as agent_cli
from pysioviz.qt.main_window import PysiovizMainWindow
from pysioviz.qt.pipeline_overlays import FrameOverlayData, PipelineOverlayManager


class _FakeVideoWorker(QtCore.QObject):
    """Deterministic in-memory video worker emitting synthetic RGB frames immediately."""

    frame_ready = QtCore.pyqtSignal(str, int, float, QtGui.QImage)
    decoding_state_changed = QtCore.pyqtSignal(str, bool)

    def __init__(self, unique_id: str, toas: np.ndarray, width: int = 1280, height: int = 720, **_kwargs):
        super().__init__()
        self.unique_id = unique_id
        self.toas = np.asarray(toas, dtype=np.float64)
        self._orig_width = width
        self._orig_height = height
        self.aspect_ratio = width / float(height)
        self.is_decoding = False

    def start(self):
        return

    def get_frame_for_toa(self, toa_s: float) -> int:
        if len(self.toas) == 0:
            return 0
        idx = int(np.searchsorted(self.toas, toa_s))
        if idx >= len(self.toas):
            return len(self.toas) - 1
        if idx > 0 and abs(self.toas[idx - 1] - toa_s) < abs(self.toas[idx] - toa_s):
            return idx - 1
        return idx

    def request_frame(self, frame_id: int, toa_s: float):
        img = QtGui.QImage(self._orig_width, self._orig_height, QtGui.QImage.Format.Format_RGB888)
        img.fill(QtGui.QColor(30, 40, 60))
        actual_toa = float(self.toas[frame_id]) if 0 <= frame_id < len(self.toas) else float(toa_s)
        self.frame_ready.emit(self.unique_id, int(frame_id), actual_toa, img)

    def stop(self):
        return


def _http_json(url: str, method: str = 'GET', payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _build_synthetic_overlay_manager() -> PipelineOverlayManager:
    """Create a lightweight in-memory PipelineOverlayManager without touching disk."""
    mgr = PipelineOverlayManager(num_prefetch_workers=1)
    cam = '40478064'
    frames = list(range(10))
    mgr._cam_frames[cam] = np.array(frames, dtype=np.int64)
    for f in frames:
        subj_present = f not in (3, 4)
        reid_sim = 0.92 if f not in (6, 7) else 0.41
        reid_margin = 0.25 if f not in (6, 7) else 0.01
        track_id = 1 if f < 7 else 2
        dets = [
            {
                'det_id': 0,
                'track_id': track_id,
                'bbox_xyxy': (300.0, 150.0, 700.0, 650.0),
                'det_score': 0.95,
                'reid_sim_anchor': reid_sim,
                'reid_margin': reid_margin,
                'target_prob': 0.90 if f not in (6, 7) else 0.30,
                'is_target': subj_present,
                'assoc_state': 1,
                'emb_row': -1,
            }
        ]
        if f in (6, 7):
            dets.append(
                {
                    'det_id': 1,
                    'track_id': 9,
                    'bbox_xyxy': (750.0, 160.0, 1050.0, 660.0),
                    'det_score': 0.89,
                    'reid_sim_anchor': 0.40,
                    'reid_margin': -0.01,
                    'target_prob': 0.28,
                    'is_target': False,
                    'assoc_state': 0,
                    'emb_row': -1,
                }
            )
        mgr._frame_data[(cam, f)] = FrameOverlayData(
            cam_id=cam,
            frame_idx=f,
            t_mid_sec=1000.0 + f * 0.1,
            subj_present=subj_present,
            reid_cosine_sim=reid_sim,
            bbox_xyxy=(300.0, 150.0, 700.0, 650.0) if subj_present else None,
            v_idx=f,
            keypoints_2d=np.array([[500.0, 200.0], [500.0, 400.0]], dtype=np.float32) if subj_present else None,
            keypoint_confs=np.array([0.92, 0.88], dtype=np.float32) if subj_present else None,
            track_id=track_id if subj_present else -1,
            target_prob=0.90 if f not in (6, 7) else 0.30,
            reid_margin=reid_margin,
            det_score=0.95,
            assoc_state=1,
            all_detections=dets,
        )
    return mgr


class TestAgentBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance()
        if cls.app is None:
            cls.app = QtWidgets.QApplication(['unittest'])

    def _create_window_with_bridge(self, tmp_dir: Path):
        window = PysiovizMainWindow(target_height=720)
        window.resize(1280, 720)
        window.apply_proportional_layout()

        toas = np.array([1000.0 + i * 0.1 for i in range(10)], dtype=np.float64)
        with mock.patch(
            'pysioviz.qt.widgets.video_grid_dock.VideoSeekerWorker',
            side_effect=lambda **kw: _FakeVideoWorker(**kw),
        ):
            window.video_grid_dock.add_camera('40478064', 'Cam 40478064', 'cam0.mkv', toas, 0, 0)
            window.video_grid_dock.add_camera('40549960', 'Cam 40549960', 'cam1.mkv', toas, 0, 1)

        # Synthetic 3D Xsens pose HDF5
        pose_h5 = tmp_dir / 'mvn_analyze.hdf5'
        with h5py.File(pose_h5, 'w') as hf:
            grp = hf.create_group('mvn-analyze/xsens_pose')
            positions = np.zeros((10, 23, 3), dtype=np.float32)
            for t in range(10):
                for j in range(23):
                    positions[t, j] = [0.05 * t, 0.02 * j, 0.07 * j]
            grp.create_dataset('position', data=positions)
            grp.create_dataset('toa_s', data=toas)
        window.pose_3d_dock.set_pose_dataset(str(pose_h5))

        mgr = _build_synthetic_overlay_manager()
        window.overlay_manager = mgr
        window.video_grid_dock.set_overlay_manager(mgr)
        window.playback_engine.set_range(float(toas[0]), float(toas[-1]), float(toas[0]))
        self.app.processEvents()

        controller = AgentController(window)
        disc_path = tmp_dir / 'agent_server.json'
        server = AgentBridgeServer(controller, port=0, discovery_path=disc_path, write_discovery=True)
        url = server.start()
        window.attach_agent_server(server)
        return window, controller, server, url, disc_path

    def _run_http_in_background(self, fn):
        """Run a blocking HTTP call in a thread while pumping Qt events on the main thread."""
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(fn)
            while not fut.done():
                self.app.processEvents()
                QtCore.QThread.msleep(5)
            return fut.result()

    def test_status_seek_step_overlays_and_highres_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            window, _ctrl, server, url, disc_path = self._create_window_with_bridge(tmp)
            try:
                self.assertTrue(disc_path.exists())
                st = self._run_http_in_background(lambda: _http_json(f'{url}/status'))
                self.assertTrue(st['ok'])
                self.assertEqual(st['data']['cameras'], ['40478064', '40549960'])
                self.assertTrue(st['data']['overlays_loaded'])
                self.assertTrue(st['data']['pose_3d_available'])

                # Seek by relative time
                sk = self._run_http_in_background(
                    lambda: _http_json(f'{url}/seek', 'POST', {'rel_s': 0.6, 'wait': True})
                )
                self.assertTrue(sk['ok'])
                self.assertAlmostEqual(sk['data']['elapsed_s'], 0.6, places=4)
                self.assertTrue(sk['data']['settlement']['40478064']['settled'])

                # Step forward 1 frame
                step_res = self._run_http_in_background(
                    lambda: _http_json(f'{url}/step', 'POST', {'frames': 1, 'wait': True})
                )
                self.assertTrue(step_res['ok'])
                self.assertGreater(step_res['data']['elapsed_s'], 0.6)

                # Toggle overlays and confirm menu actions stay synced
                ov_res = self._run_http_in_background(
                    lambda: _http_json(
                        f'{url}/overlays',
                        'POST',
                        {'show_mask': False, 'show_detections': True},
                    )
                )
                self.assertTrue(ov_res['ok'])
                self.assertFalse(window.show_mask_action.isChecked())
                self.assertTrue(window.show_detections_action.isChecked())

                # High-resolution multimodal snapshot (custom grid + per-camera + 3D pose)
                snap_dir = tmp / 'snaps'
                snap = self._run_http_in_background(
                    lambda: _http_json(
                        f'{url}/snapshot',
                        'POST',
                        {
                            'rel_s': 0.6,
                            'out_dir': str(snap_dir),
                            'prefix': 't06',
                            'modalities': ['video_grid', 'video_cameras', 'pose_3d'],
                            'grid_width': 1600,
                            'grid_height': 900,
                            'camera_width': 1280,
                            'camera_height': 720,
                            'pose_width': 400,
                            'pose_height': 400,
                        },
                    )
                )
                self.assertTrue(snap['ok'])
                data = snap['data']
                self.assertEqual(data['files']['video_grid']['width'], 1600)
                self.assertEqual(data['files']['video_grid']['height'], 900)
                self.assertTrue(Path(data['files']['video_grid']['path']).exists())
                self.assertEqual(data['files']['video_cameras']['40478064']['width'], 1280)
                self.assertEqual(data['files']['video_cameras']['40478064']['height'], 720)
                self.assertEqual(data['files']['pose_3d']['width'], 400)
                self.assertEqual(data['files']['pose_3d']['height'], 400)
                self.assertTrue(Path(data['files']['pose_3d']['path']).exists())
                self.assertTrue(Path(data['manifest_path']).exists())

                cam_telem = data['telemetry']['cameras']['40478064']
                self.assertEqual(cam_telem['frame_id'], 6)
                self.assertEqual(cam_telem['overlay']['num_detections'], 2)
                self.assertAlmostEqual(cam_telem['overlay']['reid_margin'], 0.01, places=4)
                self.assertEqual(data['telemetry']['pose_3d']['num_joints'], 23)
            finally:
                server.stop()
                window.close()
                self.assertFalse(disc_path.exists())

    def test_anomalies_notes_transitions_and_aois_endpoints_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            window, _ctrl, server, url, _disc = self._create_window_with_bridge(tmp)
            try:
                # 1. Anomalies
                anom = self._run_http_in_background(
                    lambda: _http_json(
                        f'{url}/anomalies',
                        'POST',
                        {'reasons': ['missing_target', 'low_reid_margin', 'track_switch'], 'limit': 20},
                    )
                )
                self.assertTrue(anom['ok'])
                reasons_found = {item['reason'] for item in anom['data']['anomalies']}
                self.assertIn('missing_target', reasons_found)
                self.assertIn('low_reid_margin', reasons_found)
                self.assertIn('track_switch', reasons_found)
                for item in anom['data']['anomalies']:
                    self.assertIn('peak_toa_s', item)
                    self.assertIn('peak_rel_s', item)

                # 2. Notes
                n_add = self._run_http_in_background(
                    lambda: _http_json(
                        f'{url}/notes',
                        'POST',
                        {'text': 'Re-ID margin drop during crossover', 'tag': 'Failure', 'start_rel_s': 0.6, 'end_rel_s': 0.7},
                    )
                )
                self.assertTrue(n_add['ok'])
                note_id = n_add['data']['note']['note_id']
                n_list = self._run_http_in_background(lambda: _http_json(f'{url}/notes'))
                self.assertEqual(n_list['data']['count'], 1)

                # 3. Transitions (action segmentation)
                tr_add = self._run_http_in_background(
                    lambda: _http_json(
                        f'{url}/transitions',
                        'POST',
                        {'label': 'Walking', 'start_rel_s': 0.1, 'end_rel_s': 0.5, 'track': 0},
                    )
                )
                self.assertTrue(tr_add['ok'])
                tr_list = self._run_http_in_background(lambda: _http_json(f'{url}/transitions'))
                self.assertEqual(tr_list['data']['count'], 1)
                self.assertEqual(tr_list['data']['transitions'][0]['label'], 'Walking')

                tr_h5 = tmp / 'ann.hdf5'
                tr_save = self._run_http_in_background(
                    lambda: _http_json(f'{url}/transitions/save', 'POST', {'path': str(tr_h5)})
                )
                self.assertEqual(tr_save['data']['saved'], 1)
                self.assertTrue(tr_h5.exists())

                # 4. AOIs
                aoi_add = self._run_http_in_background(
                    lambda: _http_json(
                        f'{url}/aois',
                        'POST',
                        {
                            'rel_s': 0.2,
                            'bboxes': {
                                '40478064': [100.0, 80.0, 420.0, 520.0],
                                '40549960': [120.0, 90.0, 460.0, 540.0],
                            },
                        },
                    )
                )
                self.assertTrue(aoi_add['ok'])
                self.assertEqual(aoi_add['data']['count'], 1)

                aoi_zarr = tmp / 'aois.zarr'
                aoi_exp = self._run_http_in_background(
                    lambda: _http_json(f'{url}/aois/export', 'POST', {'path': str(aoi_zarr)})
                )
                self.assertEqual(aoi_exp['data']['exported'], 1)
                self.assertTrue(aoi_zarr.exists())

                # 5. CLI end-to-end smoke check (status + transitions list + aois list + notes delete)
                def _run_cli(argv):
                    buf = io.StringIO()
                    with mock.patch('sys.stdout', buf):
                        rc = agent_cli.main(['--url', url, *argv])
                    return rc, json.loads(buf.getvalue())

                rc, out = self._run_http_in_background(lambda: _run_cli(['status']))
                self.assertEqual(rc, 0)
                self.assertEqual(out['data']['notes_count'], 1)
                self.assertEqual(out['data']['transitions_count'], 1)
                self.assertEqual(out['data']['aois_count'], 1)

                rc, out = self._run_http_in_background(lambda: _run_cli(['transitions', 'list']))
                self.assertEqual(rc, 0)
                self.assertEqual(out['data']['count'], 1)

                rc, out = self._run_http_in_background(lambda: _run_cli(['aois', 'list']))
                self.assertEqual(rc, 0)
                self.assertEqual(out['data']['count'], 1)

                rc, out = self._run_http_in_background(lambda: _run_cli(['notes', 'delete', note_id]))
                self.assertEqual(rc, 0)
                self.assertTrue(out['data']['deleted'])
            finally:
                # Clear unsaved flags so close() doesn't pop a confirmation dialog in unittest
                window.timeline_dock._has_unsaved_changes = False
                window.notes_dock._has_unsaved_changes = False
                window.video_grid_dock._has_unsaved_changes = False
                server.stop()
                window.close()

    def test_play_pause_toggle_speed_and_auto_stop(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            window, _ctrl, server, url, _disc = self._create_window_with_bridge(tmp)
            try:
                # Set speed via HTTP
                sp = self._run_http_in_background(
                    lambda: _http_json(f'{url}/speed', 'POST', {'speed': 2.0})
                )
                self.assertTrue(sp['ok'])
                self.assertAlmostEqual(sp['data']['speed'], 2.0, places=4)
                self.assertFalse(sp['data']['is_playing'])

                # Start continuous playback
                pl = self._run_http_in_background(
                    lambda: _http_json(f'{url}/play', 'POST', {})
                )
                self.assertTrue(pl['ok'])
                self.assertTrue(pl['data']['is_playing'])
                self.assertTrue(window.playback_engine.is_playing)

                # Pause playback
                ps = self._run_http_in_background(
                    lambda: _http_json(f'{url}/pause', 'POST', {'wait': True})
                )
                self.assertTrue(ps['ok'])
                self.assertFalse(ps['data']['is_playing'])
                self.assertFalse(window.playback_engine.is_playing)

                # Toggle play -> playing, toggle again -> paused
                tg1 = self._run_http_in_background(
                    lambda: _http_json(f'{url}/toggle-play', 'POST', {})
                )
                self.assertTrue(tg1['data']['is_playing'])
                tg2 = self._run_http_in_background(
                    lambda: _http_json(f'{url}/toggle-play', 'POST', {})
                )
                self.assertFalse(tg2['data']['is_playing'])

                # Play with --until-rel-s + --wait via CLI auto-pauses cleanly at target
                def _run_cli(argv):
                    buf = io.StringIO()
                    with mock.patch('sys.stdout', buf):
                        rc = agent_cli.main(['--url', url, *argv])
                    return rc, json.loads(buf.getvalue())

                rc, out = self._run_http_in_background(
                    lambda: _run_cli(['play', '--rel-s', '0.0', '--until-rel-s', '0.25', '--speed', '4.0', '--wait'])
                )
                self.assertEqual(rc, 0)
                self.assertTrue(out['ok'])
                self.assertFalse(out['data']['is_playing'])
                self.assertAlmostEqual(out['data']['elapsed_s'], 0.25, places=3)

                # Regression: `play` with start frame_idx and NO until_* plays continuously (does not pause immediately)
                pl_frame = self._run_http_in_background(
                    lambda: _http_json(f'{url}/play', 'POST', {'frame_idx': 1, 'cam_id': '40478064', 'speed': 1.0})
                )
                self.assertTrue(pl_frame['ok'])
                self.assertTrue(pl_frame['data']['is_playing'])
                self.assertIsNone(pl_frame['data']['stop_target_toa_s'])
                self._run_http_in_background(lambda: _http_json(f'{url}/pause', 'POST', {}))

                # Dedicated /play-to by camera frame_idx with wait=True
                pt = self._run_http_in_background(
                    lambda: _http_json(
                        f'{url}/play-to',
                        'POST',
                        {
                            'start_frame_idx': 0,
                            'start_cam_id': '40478064',
                            'frame_idx': 3,
                            'cam_id': '40478064',
                            'speed': 4.0,
                            'wait': True,
                        },
                    )
                )
                self.assertTrue(pt['ok'])
                self.assertTrue(pt['data']['reached'])
                self.assertEqual(pt['data']['wait_status'], 'reached')
                self.assertFalse(pt['data']['is_playing'])
                self.assertAlmostEqual(pt['data']['elapsed_s'], 0.3, places=3)

                # Backward /play-to automatically seeks backward to target
                pt_back = self._run_http_in_background(
                    lambda: _http_json(
                        f'{url}/play-to',
                        'POST',
                        {'rel_s': 0.1, 'wait': True},
                    )
                )
                self.assertTrue(pt_back['ok'])
                self.assertFalse(pt_back['data']['is_playing'])
                self.assertAlmostEqual(pt_back['data']['elapsed_s'], 0.1, places=3)

                # Direct internal PysiovizMainWindow.play_to without HTTP
                target_toa = window.play_to(frame_idx=4, cam_id='40478064', speed=4.0)
                self.assertAlmostEqual(target_toa, 1000.4, places=4)
                reached, status, final_toa = window.wait_for_play_target(timeout_s=5.0)
                self.assertTrue(reached)
                self.assertEqual(status, 'reached')
                self.assertAlmostEqual(final_toa, 1000.4, places=4)
            finally:
                server.stop()
                window.close()

    def test_mode_reporting_and_cli_mode_enforcement(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            window, _ctrl, server, url, disc_path = self._create_window_with_bridge(tmp)
            try:
                disc_data = json.loads(disc_path.read_text(encoding='utf-8'))
                self.assertEqual(disc_data['mode'], 'live')
                self.assertEqual(disc_data['pid'], os.getpid())

                def _run_cli(argv):
                    buf_out = io.StringIO()
                    buf_err = io.StringIO()
                    with mock.patch('sys.stdout', buf_out), mock.patch('sys.stderr', buf_err):
                        rc = agent_cli.main(['--url', url, *argv])
                    return rc, json.loads(buf_out.getvalue())

                # Live mode matches --mode live
                rc, out = self._run_http_in_background(lambda: _run_cli(['--mode', 'live', 'status']))
                self.assertEqual(rc, 0)
                self.assertEqual(out['data']['mode'], 'live')

                # Live mode fails fast on --mode headless
                with self.assertRaises(SystemExit) as ctx:
                    self._run_http_in_background(lambda: _run_cli(['--mode', 'headless', 'status']))
                self.assertEqual(ctx.exception.code, 2)

                # Flip to headless and verify reverse
                window._is_headless = True
                rc, out = self._run_http_in_background(lambda: _run_cli(['--mode', 'headless', 'status']))
                self.assertEqual(rc, 0)
                self.assertEqual(out['data']['mode'], 'headless')

                with self.assertRaises(SystemExit) as ctx:
                    self._run_http_in_background(lambda: _run_cli(['--mode', 'live', 'status']))
                self.assertEqual(ctx.exception.code, 2)
            finally:
                server.stop()
                window.close()

    def test_main_cli_parser_headless_and_agent_port(self):
        parser = main_module._build_parser()
        args = parser.parse_args(
            ['--headless', '--agent-port', '8765', '--headless-width', '2560', '--headless-height', '1440']
        )
        self.assertTrue(args.headless)
        self.assertEqual(args.agent_port, 8765)
        self.assertEqual(args.headless_width, 2560)
        self.assertEqual(args.headless_height, 1440)


if __name__ == '__main__':
    unittest.main()
