"""Qt main-thread semantic controller for agentic navigation, snapshot capture, and annotation."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from PyQt6 import QtCore

from pysioviz.qt.widgets.annotation_timeline_dock import DEFAULT_ACTIVITIES

if TYPE_CHECKING:
    from pysioviz.qt.main_window import PysiovizMainWindow


class AgentController(QtCore.QObject):
    """Dispatches thread-safe semantic commands onto the Qt main thread owning `PysiovizMainWindow`."""

    _dispatch_signal = QtCore.pyqtSignal(object, object, object)

    def __init__(self, window: PysiovizMainWindow, parent: Optional[QtCore.QObject] = None):
        super().__init__(parent or window)
        self.window = window
        self._dispatch_signal.connect(
            self._execute_on_gui_thread,
            QtCore.Qt.ConnectionType.QueuedConnection,
        )
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            'status': self._handle_status,
            'seek': self._handle_seek,
            'step': self._handle_step,
            'overlays': self._handle_overlays,
            'snapshot': self._handle_snapshot,
            'anomalies': self._handle_anomalies,
            'notes_list': self._handle_notes_list,
            'notes_add': self._handle_notes_add,
            'notes_delete': self._handle_notes_delete,
            'notes_export': self._handle_notes_export,
            'notes_load': self._handle_notes_load,
            'transitions_list': self._handle_transitions_list,
            'transitions_add': self._handle_transitions_add,
            'transitions_delete': self._handle_transitions_delete,
            'transitions_clear': self._handle_transitions_clear,
            'transitions_save': self._handle_transitions_save,
            'transitions_load': self._handle_transitions_load,
            'aois_list': self._handle_aois_list,
            'aois_jump': self._handle_aois_jump,
            'aois_add': self._handle_aois_add,
            'aois_delete': self._handle_aois_delete,
            'aois_clear': self._handle_aois_clear,
            'aois_load': self._handle_aois_load,
            'aois_export': self._handle_aois_export,
        }

    def dispatch(self, action: str, params: Optional[Dict[str, Any]] = None, timeout_s: float = 30.0) -> Dict[str, Any]:
        """Invoke an action on the Qt GUI thread and block the caller thread until completion."""
        if action not in self._handlers:
            raise KeyError(f'Unknown action: {action}')
        payload = dict(params or {})

        # Fast-path when already on the GUI thread
        if QtCore.QThread.currentThread() == self.thread():
            return self._handlers[action](payload)

        fut: Future[Dict[str, Any]] = Future()
        self._dispatch_signal.emit(action, payload, fut)
        return fut.result(timeout=timeout_s)

    @QtCore.pyqtSlot(object, object, object)
    def _execute_on_gui_thread(self, action: str, params: Dict[str, Any], fut: Future):
        try:
            res = self._handlers[action](params)
            fut.set_result(res)
        except Exception as exc:
            fut.set_exception(exc)

    # ------------------------------------------------------------------
    # Timebase resolution helpers
    # ------------------------------------------------------------------
    def _resolve_toa(self, params: Dict[str, Any], toa_key: str = 'toa_s', rel_key: str = 'rel_s') -> Optional[float]:
        pe = self.window.playback_engine
        if params.get(toa_key) is not None:
            return float(params[toa_key])
        if params.get(rel_key) is not None:
            return float(pe.min_toa_s + float(params[rel_key]))
        if params.get('frame_idx') is not None:
            fid = int(params['frame_idx'])
            cam_id = params.get('cam_id')
            workers = self.window.video_grid_dock._workers
            if not workers:
                raise ValueError('No cameras loaded to resolve frame_idx.')
            target_cam = str(cam_id) if cam_id is not None else self.window.video_grid_dock._camera_order[0]
            worker = workers.get(target_cam)
            if worker is None:
                raise ValueError(f'Unknown camera_id {target_cam!r}; available: {list(workers.keys())}')
            if len(worker.toas) == 0:
                raise ValueError(f'Camera {target_cam!r} has no toa_s timestamps.')
            clamped = max(0, min(len(worker.toas) - 1, fid))
            return float(worker.toas[clamped])
        return None

    def _overlay_flags(self) -> Dict[str, bool]:
        mgr = self.window.overlay_manager
        if mgr is not None:
            return {
                'show_bbox': bool(mgr.show_bboxes),
                'show_mask': bool(mgr.show_masks),
                'show_pose': bool(mgr.show_poses),
                'show_reid_label': bool(mgr.show_reid_labels),
                'show_detections': bool(mgr.show_detections),
            }
        return {
            'show_bbox': bool(self.window.show_bbox_action.isChecked()),
            'show_mask': bool(self.window.show_mask_action.isChecked()),
            'show_pose': bool(self.window.show_pose_action.isChecked()),
            'show_reid_label': bool(self.window.show_reid_label_action.isChecked()),
            'show_detections': bool(self.window.show_detections_action.isChecked()),
        }

    # ------------------------------------------------------------------
    # Core navigation & inspection handlers
    # ------------------------------------------------------------------
    def _handle_status(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        pe = self.window.playback_engine
        vgd = self.window.video_grid_dock
        p3d = self.window.pose_3d_dock
        return {
            'session_path': getattr(self.window, 'session_path', None),
            'min_toa_s': float(pe.min_toa_s),
            'max_toa_s': float(pe.max_toa_s),
            'current_toa_s': float(pe.current_toa_s),
            'elapsed_s': float(pe.elapsed_s),
            'duration_s': float(pe.duration_s),
            'is_playing': bool(pe.is_playing),
            'speed': float(pe.speed),
            'target_height': self.window.target_height,
            'cameras': list(vgd._camera_order),
            'expanded_camera_id': vgd.expanded_camera_id,
            'overlays_loaded': self.window.overlay_manager is not None,
            'overlay_frame_count': len(self.window.overlay_manager._frame_data) if self.window.overlay_manager else 0,
            'overlays': self._overlay_flags(),
            'pose_3d_available': p3d._pose_positions is not None and p3d._pose_toas.size > 0,
            'notes_count': len(self.window.notes_dock.get_notes()),
            'transitions_count': len(self.window.timeline_dock._intervals),
            'aois_count': vgd.added_aoi_count,
        }

    def _handle_seek(self, params: Dict[str, Any]) -> Dict[str, Any]:
        target_toa = self._resolve_toa(params)
        if target_toa is None:
            raise ValueError('seek requires one of: toa_s, rel_s, or frame_idx')

        pe = self.window.playback_engine
        pe.pause()
        pe.set_time(target_toa)

        wait = bool(params.get('wait', True))
        timeout_s = float(params.get('timeout_s', 3.0))
        resolve_masks = bool(params.get('resolve_masks', True))
        settlement = (
            self.window.video_grid_dock.wait_for_frames_settled(
                target_toa_s=pe.current_toa_s,
                timeout_s=timeout_s,
                resolve_masks=resolve_masks,
            )
            if wait
            else None
        )
        return {
            'current_toa_s': float(pe.current_toa_s),
            'elapsed_s': float(pe.elapsed_s),
            'settlement': settlement,
        }

    def _handle_step(self, params: Dict[str, Any]) -> Dict[str, Any]:
        frames = int(params.get('frames', 1))
        pe = self.window.playback_engine
        if frames >= 0:
            pe.step_forward(frames)
        else:
            pe.step_backward(-frames)

        wait = bool(params.get('wait', True))
        timeout_s = float(params.get('timeout_s', 3.0))
        resolve_masks = bool(params.get('resolve_masks', True))
        settlement = (
            self.window.video_grid_dock.wait_for_frames_settled(
                target_toa_s=pe.current_toa_s,
                timeout_s=timeout_s,
                resolve_masks=resolve_masks,
            )
            if wait
            else None
        )
        return {
            'frames': frames,
            'current_toa_s': float(pe.current_toa_s),
            'elapsed_s': float(pe.elapsed_s),
            'settlement': settlement,
        }

    def _handle_overlays(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self.window.set_overlay_visibility(
            show_bbox=params.get('show_bbox'),
            show_mask=params.get('show_mask'),
            show_pose=params.get('show_pose'),
            show_reid_label=params.get('show_reid_label'),
            show_detections=params.get('show_detections'),
        )
        if 'expand_camera' in params:
            cam = params['expand_camera']
            if cam in (None, '', False):
                self.window.video_grid_dock.collapse_camera()
            else:
                self.window.video_grid_dock.expand_camera(str(cam))
        return {
            'overlays': self._overlay_flags(),
            'expanded_camera_id': self.window.video_grid_dock.expanded_camera_id,
        }

    def _handle_snapshot(self, params: Dict[str, Any]) -> Dict[str, Any]:
        pe = self.window.playback_engine
        target_toa = self._resolve_toa(params)
        if target_toa is not None:
            pe.pause()
            pe.set_time(target_toa)

        timeout_s = float(params.get('timeout_s', 3.0))
        resolve_masks = bool(params.get('resolve_masks', True))
        settlement = self.window.video_grid_dock.wait_for_frames_settled(
            target_toa_s=pe.current_toa_s,
            timeout_s=timeout_s,
            resolve_masks=resolve_masks,
        )

        modalities = params.get('modalities') or ['video_grid', 'pose_3d']
        if isinstance(modalities, str):
            modalities = [m.strip() for m in modalities.split(',') if m.strip()]

        out_dir_raw = params.get('out_dir')
        if out_dir_raw:
            out_dir = Path(str(out_dir_raw)).resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = Path(tempfile.mkdtemp(prefix='pysioviz_snap_'))

        prefix = str(params.get('prefix') or f'snap_{pe.elapsed_s:08.3f}s').replace(':', '_')
        grid_width = int(params['grid_width']) if params.get('grid_width') is not None else None
        grid_height = int(params['grid_height']) if params.get('grid_height') is not None else None
        camera_width = int(params['camera_width']) if params.get('camera_width') is not None else None
        camera_height = int(params['camera_height']) if params.get('camera_height') is not None else None
        pose_width = int(params.get('pose_width', 480))
        pose_height = int(params.get('pose_height', 480))

        files: Dict[str, Any] = {}
        if 'video_grid' in modalities:
            grid_img = self.window.video_grid_dock.capture_grid_image(
                width=grid_width,
                height=grid_height,
            )
            grid_path = out_dir / f'{prefix}_video_grid.png'
            grid_img.save(str(grid_path), 'PNG')
            files['video_grid'] = {
                'path': str(grid_path),
                'width': int(grid_img.width()),
                'height': int(grid_img.height()),
            }

        if 'video_cameras' in modalities:
            cam_imgs = self.window.video_grid_dock.capture_camera_images(
                width=camera_width,
                height=camera_height,
            )
            cam_files: Dict[str, Any] = {}
            for cam_id, img in cam_imgs.items():
                cam_path = out_dir / f'{prefix}_cam_{cam_id}.png'
                img.save(str(cam_path), 'PNG')
                cam_files[cam_id] = {
                    'path': str(cam_path),
                    'width': int(img.width()),
                    'height': int(img.height()),
                }
            files['video_cameras'] = cam_files

        if 'pose_3d' in modalities:
            pose_img = self.window.pose_3d_dock.capture_pose_image(
                width=pose_width,
                height=pose_height,
            )
            pose_path = out_dir / f'{prefix}_pose_3d.png'
            pose_img.save(str(pose_path), 'PNG')
            files['pose_3d'] = {
                'path': str(pose_path),
                'width': int(pose_img.width()),
                'height': int(pose_img.height()),
            }

        cur_toa = float(pe.current_toa_s)
        active_transitions = [
            inv
            for inv in self.window.timeline_dock.list_activity_intervals()
            if inv['start_toa_s'] <= cur_toa <= inv['end_toa_s']
        ]
        active_notes = [
            asdict(n)
            for n in self.window.notes_dock.get_notes()
            if (
                (n.end_toa_s is not None and n.start_toa_s <= cur_toa <= n.end_toa_s)
                or (n.end_toa_s is None and abs(n.start_toa_s - cur_toa) <= 0.5)
            )
        ]

        manifest = {
            'captured_at_unix': time.time(),
            'current_toa_s': cur_toa,
            'elapsed_s': float(pe.elapsed_s),
            'min_toa_s': float(pe.min_toa_s),
            'max_toa_s': float(pe.max_toa_s),
            'overlays': self._overlay_flags(),
            'settlement': settlement,
            'files': files,
            'telemetry': {
                'cameras': self.window.video_grid_dock.get_current_telemetry(),
                'pose_3d': self.window.pose_3d_dock.get_current_telemetry(),
                'active_transitions': active_transitions,
                'active_notes': active_notes,
                'aois_count': self.window.video_grid_dock.added_aoi_count,
            },
        }

        manifest_path = out_dir / f'{prefix}_manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        manifest['manifest_path'] = str(manifest_path)
        return manifest

    def _handle_anomalies(self, params: Dict[str, Any]) -> Dict[str, Any]:
        mgr = self.window.overlay_manager
        if mgr is None:
            return {'anomalies': [], 'overlays_loaded': False}

        reasons = params.get('reasons')
        if isinstance(reasons, str):
            reasons = [r.strip() for r in reasons.split(',') if r.strip()]

        anomalies = mgr.query_anomalies(
            cam_id=params.get('cam_id'),
            reasons=reasons,
            min_reid_sim=params.get('min_reid_sim'),
            min_reid_margin=params.get('min_reid_margin'),
            min_target_prob=params.get('min_target_prob'),
            max_gap_frames=int(params.get('max_gap_frames', 3)),
            limit=int(params.get('limit', 50)),
        )

        # Enrich intervals with exact session toa_s / rel_s when camera workers are loaded
        workers = self.window.video_grid_dock._workers
        t0 = float(self.window.playback_engine.min_toa_s)
        for item in anomalies:
            worker = workers.get(item['cam_id'])
            if worker is not None and len(worker.toas) > 0:
                pf = max(0, min(len(worker.toas) - 1, int(item['peak_frame'])))
                sf = max(0, min(len(worker.toas) - 1, int(item['start_frame'])))
                ef = max(0, min(len(worker.toas) - 1, int(item['end_frame'])))
                item['start_toa_s'] = float(worker.toas[sf])
                item['end_toa_s'] = float(worker.toas[ef])
                item['peak_toa_s'] = float(worker.toas[pf])
                item['peak_rel_s'] = float(worker.toas[pf] - t0) if t0 > 0 else float(worker.toas[pf])

        return {'anomalies': anomalies, 'count': len(anomalies), 'overlays_loaded': True}

    # ------------------------------------------------------------------
    # Notes handlers
    # ------------------------------------------------------------------
    def _handle_notes_list(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = float(self.window.playback_engine.min_toa_s)
        notes = []
        for n in self.window.notes_dock.get_notes():
            d = asdict(n)
            d['start_rel_s'] = float(n.start_toa_s - t0) if t0 > 0 else float(n.start_toa_s)
            d['end_rel_s'] = (
                (float(n.end_toa_s - t0) if t0 > 0 else float(n.end_toa_s))
                if n.end_toa_s is not None
                else None
            )
            notes.append(d)
        return {'notes': notes, 'count': len(notes)}

    def _handle_notes_add(self, params: Dict[str, Any]) -> Dict[str, Any]:
        text = str(params.get('text') or '').strip()
        if not text:
            raise ValueError('notes_add requires non-empty `text`.')
        start_toa = self._resolve_toa(params, toa_key='start_toa_s', rel_key='start_rel_s')
        if start_toa is None:
            start_toa = self._resolve_toa(params, toa_key='toa_s', rel_key='rel_s')
        if start_toa is None:
            start_toa = float(self.window.playback_engine.current_toa_s)
        end_toa = self._resolve_toa(params, toa_key='end_toa_s', rel_key='end_rel_s')
        tag = str(params.get('tag') or 'General')
        note = self.window.notes_dock.add_note(
            text=text,
            start_toa_s=start_toa,
            end_toa_s=end_toa,
            tag=tag,
        )
        return {'note': asdict(note)}

    def _handle_notes_delete(self, params: Dict[str, Any]) -> Dict[str, Any]:
        note_id = str(params.get('note_id') or '')
        if not note_id:
            raise ValueError('notes_delete requires `note_id`.')
        deleted = self.window.notes_dock.delete_note(note_id)
        return {'deleted': deleted, 'note_id': note_id}

    def _handle_notes_export(self, params: Dict[str, Any]) -> Dict[str, Any]:
        path = params.get('path')
        if not path:
            raise ValueError('notes_export requires `path`.')
        count = self.window.notes_dock.export_notes_to_file(str(path))
        return {'exported': count, 'path': str(Path(str(path)).resolve())}

    def _handle_notes_load(self, params: Dict[str, Any]) -> Dict[str, Any]:
        path = params.get('path')
        if not path:
            raise ValueError('notes_load requires `path`.')
        notes = self.window.notes_dock.load_notes_from_file(str(path))
        return {'loaded': len(notes), 'path': str(Path(str(path)).resolve())}

    # ------------------------------------------------------------------
    # Transitions (timeline action segmentation) handlers
    # ------------------------------------------------------------------
    def _handle_transitions_list(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        intervals = self.window.timeline_dock.list_activity_intervals()
        return {
            'transitions': intervals,
            'count': len(intervals),
            'available_labels': list(DEFAULT_ACTIVITIES),
        }

    def _handle_transitions_add(self, params: Dict[str, Any]) -> Dict[str, Any]:
        label = str(params.get('label') or '').strip()
        if not label:
            raise ValueError('transitions_add requires `label`.')
        start_toa = self._resolve_toa(params, toa_key='start_toa_s', rel_key='start_rel_s')
        if start_toa is None:
            start_toa = float(self.window.playback_engine.current_toa_s)
        end_toa = self._resolve_toa(params, toa_key='end_toa_s', rel_key='end_rel_s')
        if end_toa is None:
            duration_s = float(params.get('duration_s', 2.0))
            end_toa = start_toa + max(0.1, duration_s)
        track = int(params.get('track', 0))
        inv = self.window.timeline_dock.add_activity_interval(
            label=label,
            start_toa_s=start_toa,
            end_toa_s=end_toa,
            row=track,
        )
        return {
            'transition': {
                'index': len(self.window.timeline_dock._intervals) - 1,
                'label': inv.label,
                'start_toa_s': float(inv.start_toa_s),
                'end_toa_s': float(inv.end_toa_s),
                'track': int(inv.row),
            }
        }

    def _handle_transitions_delete(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if params.get('index') is None:
            raise ValueError('transitions_delete requires `index`.')
        idx = int(params['index'])
        deleted = self.window.timeline_dock.remove_activity_interval(idx)
        return {'deleted': deleted, 'index': idx}

    def _handle_transitions_clear(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        self.window.timeline_dock.clear_activity_intervals()
        return {'cleared': True}

    def _handle_transitions_save(self, params: Dict[str, Any]) -> Dict[str, Any]:
        path = params.get('path')
        if not path:
            raise ValueError('transitions_save requires `path`.')
        count = self.window.timeline_dock.save_annotations_hdf5(str(path))
        return {'saved': count, 'path': str(Path(str(path)).resolve())}

    def _handle_transitions_load(self, params: Dict[str, Any]) -> Dict[str, Any]:
        path = params.get('path')
        if not path:
            raise ValueError('transitions_load requires `path`.')
        count = self.window.timeline_dock.load_annotations_hdf5(str(path))
        return {'loaded': count, 'path': str(Path(str(path)).resolve())}

    # ------------------------------------------------------------------
    # AOI (multi-view bounding box selection) handlers
    # ------------------------------------------------------------------
    def _handle_aois_list(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        aois = self.window.video_grid_dock.list_aois()
        return {
            'aois': aois,
            'count': len(aois),
            'current_index': self.window.video_grid_dock._current_aoi_idx,
        }

    def _handle_aois_jump(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if params.get('index') is None:
            raise ValueError('aois_jump requires `index`.')
        idx = int(params['index'])
        ok = self.window.video_grid_dock.jump_to_aoi(idx)
        settlement = None
        if ok and bool(params.get('wait', True)):
            settlement = self.window.video_grid_dock.wait_for_frames_settled(
                target_toa_s=self.window.playback_engine.current_toa_s,
                timeout_s=float(params.get('timeout_s', 3.0)),
            )
        return {
            'jumped': ok,
            'index': idx,
            'current_toa_s': float(self.window.playback_engine.current_toa_s),
            'settlement': settlement,
        }

    def _handle_aois_add(self, params: Dict[str, Any]) -> Dict[str, Any]:
        target_toa = self._resolve_toa(params)
        if target_toa is not None:
            self.window.playback_engine.pause()
            self.window.playback_engine.set_time(target_toa)
            self.window.video_grid_dock.wait_for_frames_settled(
                target_toa_s=self.window.playback_engine.current_toa_s,
                timeout_s=float(params.get('timeout_s', 3.0)),
                resolve_masks=False,
            )

        bboxes = params.get('bboxes')
        if bboxes is not None:
            parsed: Dict[str, Optional[Tuple[float, float, float, float]]] = {}
            for cam_id, val in bboxes.items():
                if val is None:
                    parsed[str(cam_id)] = None
                else:
                    if len(val) != 4:
                        raise ValueError(f'Bbox for camera {cam_id!r} must have 4 elements [x1, y1, x2, y2].')
                    parsed[str(cam_id)] = (float(val[0]), float(val[1]), float(val[2]), float(val[3]))
            count = self.window.video_grid_dock.set_aoi_bboxes(parsed, commit=bool(params.get('commit', True)))
        else:
            count = self.window.video_grid_dock.add_current_aoi()
        return {'count': count, 'index': count - 1 if count > 0 else None}

    def _handle_aois_delete(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if params.get('index') is None:
            raise ValueError('aois_delete requires `index`.')
        idx = int(params['index'])
        deleted = self.window.video_grid_dock.delete_aoi(idx)
        return {'deleted': deleted, 'index': idx, 'count': self.window.video_grid_dock.added_aoi_count}

    def _handle_aois_clear(self, _params: Dict[str, Any]) -> Dict[str, Any]:
        self.window.video_grid_dock.clear_aoi_buffers()
        return {'cleared': True, 'count': 0}

    def _handle_aois_load(self, params: Dict[str, Any]) -> Dict[str, Any]:
        path = params.get('path')
        if not path:
            raise ValueError('aois_load requires `path`.')
        count = self.window.video_grid_dock.load_aoi_zarr(str(path))
        return {'loaded': count, 'path': str(Path(str(path)).resolve())}

    def _handle_aois_export(self, params: Dict[str, Any]) -> Dict[str, Any]:
        path = params.get('path')
        if not path:
            raise ValueError('aois_export requires `path`.')
        dest = self.window.video_grid_dock.export_aoi_zarr(str(path))
        return {'exported': self.window.video_grid_dock.added_aoi_count, 'path': str(dest.resolve())}
