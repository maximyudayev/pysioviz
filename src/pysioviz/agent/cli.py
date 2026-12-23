"""Thin stdlib CLI client (`pysioviz-agent`) for controlling a running PysioViz instance."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

from pysioviz.agent.server import default_discovery_path


def _resolve_url(explicit_url: Optional[str]) -> str:
    if explicit_url:
        return explicit_url.rstrip('/')
    env_url = os.environ.get('PYSIOVIZ_AGENT_URL')
    if env_url:
        return env_url.rstrip('/')
    disc = default_discovery_path()
    if disc.exists():
        try:
            data = json.loads(disc.read_text(encoding='utf-8'))
            if data.get('url'):
                return str(data['url']).rstrip('/')
        except Exception:
            pass
    raise SystemExit(
        'Could not locate a running PysioViz agent server. '
        'Pass --url, set PYSIOVIZ_AGENT_URL, or start pysioviz with --agent-port / --headless.'
    )


def _request_json(
    base_url: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    url = f'{base_url}{path}'
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode('utf-8', errors='replace')
        try:
            err_obj = json.loads(raw)
        except Exception:
            err_obj = {'ok': False, 'error': f'HTTP {exc.code}: {raw}'}
        print(json.dumps(err_obj, indent=2), file=sys.stderr)
        raise SystemExit(1) from exc
    except urllib.error.URLError as exc:
        print(json.dumps({'ok': False, 'error': f'Connection error: {exc.reason}'}), file=sys.stderr)
        raise SystemExit(1) from exc


def _parse_bool_toggle(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    low = value.strip().lower()
    if low in ('1', 'true', 'on', 'yes'):
        return True
    if low in ('0', 'false', 'off', 'no'):
        return False
    raise argparse.ArgumentTypeError(f'Expected on/off or true/false, got {value!r}')


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='pysioviz-agent',
        description='Semantic CLI client for navigating, snapshotting, and annotating a PysioViz session.',
    )
    parser.add_argument(
        '--url',
        type=str,
        default=None,
        help='PysioViz agent server URL (default: PYSIOVIZ_AGENT_URL or ~/.pysioviz/agent_server.json)',
    )
    parser.add_argument(
        '--timeout',
        type=float,
        default=30.0,
        help='HTTP request timeout in seconds (default: 30.0)',
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=('live', 'headless'),
        default=None,
        help='Require the connected PysioViz server to be running in "live" or "headless" mode (fail fast on mismatch)',
    )

    sub = parser.add_subparsers(dest='command', required=True)

    # status
    sub.add_parser('status', help='Show session range, current timestamp, cameras, overlays, and counts')

    # play
    p_play = sub.add_parser('play', help='Start or resume continuous real-time playback (optionally until a stop target)')
    p_play.add_argument('--speed', type=float, default=None, help='Playback speed factor (e.g. 0.5, 1.0, 2.0)')
    p_play.add_argument('--toa-s', type=float, default=None, help='Optional start seek absolute toa_s before playing')
    p_play.add_argument('--rel-s', type=float, default=None, help='Optional start seek relative rel_s before playing')
    p_play.add_argument('--frame', type=int, default=None, dest='frame_idx', help='Optional start frame index on --cam')
    p_play.add_argument('--cam', type=str, default=None, dest='cam_id', help='Camera ID for --frame')
    p_play.add_argument('--until-toa-s', type=float, default=None, help='Auto-pause once playhead reaches absolute toa_s')
    p_play.add_argument('--until-rel-s', type=float, default=None, help='Auto-pause once playhead reaches relative rel_s')
    p_play.add_argument('--until-frame', type=int, default=None, dest='until_frame_idx', help='Auto-pause once playhead reaches camera frame index')
    p_play.add_argument('--until-cam', type=str, default=None, dest='until_cam_id', help='Camera ID for --until-frame')
    p_play.add_argument('--duration-s', type=float, default=None, help='Auto-pause after advancing N timeline seconds')
    p_play.add_argument('--wait', action='store_true', help='Block until auto-pause completes (requires --until-* or --duration-s)')

    # play-to
    p_play_to = sub.add_parser('play-to', help='Play smoothly to a target timestamp or camera frame and stop automatically')
    p_play_to.add_argument('--toa-s', type=float, default=None, help='Target absolute UNIX toa_s')
    p_play_to.add_argument('--rel-s', type=float, default=None, help='Target relative seconds from session start')
    p_play_to.add_argument('--frame', type=int, default=None, dest='frame_idx', help='Target camera frame index')
    p_play_to.add_argument('--cam', type=str, default=None, dest='cam_id', help='Camera ID for --frame')
    p_play_to.add_argument('--duration-s', type=float, default=None, help='Play forward N timeline seconds and stop')
    p_play_to.add_argument('--speed', type=float, default=None, help='Optional playback speed factor (e.g. 0.5, 1.0, 2.0)')
    p_play_to.add_argument('--start-toa-s', type=float, default=None, help='Optional start seek absolute toa_s before playing')
    p_play_to.add_argument('--start-rel-s', type=float, default=None, help='Optional start seek relative rel_s before playing')
    p_play_to.add_argument('--start-frame', type=int, default=None, dest='start_frame_idx', help='Optional start frame index')
    p_play_to.add_argument('--start-cam', type=str, default=None, dest='start_cam_id', help='Camera ID for --start-frame')
    p_play_to.add_argument('--wait', action='store_true', help='Block until playback reaches or cancels the target (default: non-blocking)')

    # pause
    p_pause = sub.add_parser('pause', help='Pause continuous real-time playback')
    p_pause.add_argument('--wait', action='store_true', help='Wait for frames and masks to settle at the paused timestamp')

    # toggle-play
    sub.add_parser('toggle-play', help='Toggle continuous real-time playback between playing and paused')

    # speed
    p_speed = sub.add_parser('speed', help='Set playback speed multiplier without changing play/pause state')
    p_speed.add_argument('speed', type=float, help='Playback speed factor (e.g. 0.25, 0.5, 1.0, 2.0)')

    # seek
    p_seek = sub.add_parser('seek', help='Seek playhead by absolute toa_s, relative rel_s, or camera frame_idx')
    p_seek.add_argument('--toa-s', type=float, default=None, help='Absolute UNIX time-of-arrival in seconds')
    p_seek.add_argument('--rel-s', type=float, default=None, help='Seconds relative to session start')
    p_seek.add_argument('--frame', type=int, default=None, dest='frame_idx', help='Frame index on --cam')
    p_seek.add_argument('--cam', type=str, default=None, dest='cam_id', help='Camera ID for --frame')
    p_seek.add_argument('--no-wait', action='store_true', help='Do not wait for frames/masks to settle')

    # step
    p_step = sub.add_parser('step', help='Step playback forward or backward by N frames')
    p_step.add_argument('frames', type=int, help='Number of nominal frames (negative steps backward)')
    p_step.add_argument('--no-wait', action='store_true', help='Do not wait for frames/masks to settle')

    # overlays
    p_ov = sub.add_parser('overlays', help='Toggle computer vision overlays or expand/collapse a camera')
    p_ov.add_argument('--bbox', type=_parse_bool_toggle, default=None, help='Target bounding boxes (on/off)')
    p_ov.add_argument('--masks', type=_parse_bool_toggle, default=None, help='Segmentation masks (on/off)')
    p_ov.add_argument('--poses', type=_parse_bool_toggle, default=None, help='2D pose skeletons (on/off)')
    p_ov.add_argument('--reid', type=_parse_bool_toggle, default=None, help='Re-ID confidence badges (on/off)')
    p_ov.add_argument('--detections', type=_parse_bool_toggle, default=None, help='Raw detector boxes (on/off)')
    p_ov.add_argument('--expand-cam', type=str, default=None, help='Expand single camera ID (or "none" to collapse)')

    # snapshot
    p_snap = sub.add_parser('snapshot', help='Capture synchronized multimodal PNG snapshots and JSON telemetry')
    p_snap.add_argument('--toa-s', type=float, default=None, help='Optional seek to absolute toa_s before capture')
    p_snap.add_argument('--rel-s', type=float, default=None, help='Optional seek to relative rel_s before capture')
    p_snap.add_argument('--frame', type=int, default=None, dest='frame_idx', help='Optional seek to frame_idx')
    p_snap.add_argument('--cam', type=str, default=None, dest='cam_id', help='Camera ID for --frame')
    p_snap.add_argument('--out-dir', type=str, default=None, help='Output directory for PNGs and manifest JSON')
    p_snap.add_argument('--prefix', type=str, default=None, help='Filename prefix for snapshot outputs')
    p_snap.add_argument(
        '--modalities',
        type=str,
        default='video_grid,pose_3d',
        help='Comma-separated modalities: video_grid,video_cameras,pose_3d (default: video_grid,pose_3d)',
    )
    p_snap.add_argument('--grid-width', type=int, default=None, help='Custom composite grid width in pixels')
    p_snap.add_argument('--grid-height', type=int, default=None, help='Custom composite grid height in pixels')
    p_snap.add_argument('--camera-width', type=int, default=None, help='Custom per-camera PNG width in pixels')
    p_snap.add_argument('--camera-height', type=int, default=None, help='Custom per-camera PNG height in pixels')
    p_snap.add_argument('--pose-width', type=int, default=480, help='3D pose snapshot width (default: 480)')
    p_snap.add_argument('--pose-height', type=int, default=480, help='3D pose snapshot height (default: 480)')

    # anomalies
    p_anom = sub.add_parser('anomalies', help='Query pipeline overlay artifacts for failure intervals')
    p_anom.add_argument('--cam', type=str, default=None, dest='cam_id', help='Filter to one camera ID')
    p_anom.add_argument(
        '--reasons',
        type=str,
        default=None,
        help='Comma-separated reasons: missing_target,low_reid_sim,low_reid_margin,low_target_prob,track_switch,multi_detection',
    )
    p_anom.add_argument('--min-reid-sim', type=float, default=None)
    p_anom.add_argument('--min-reid-margin', type=float, default=None)
    p_anom.add_argument('--min-target-prob', type=float, default=None)
    p_anom.add_argument('--max-gap-frames', type=int, default=3)
    p_anom.add_argument('--limit', type=int, default=50)

    # notes
    p_notes = sub.add_parser('notes', help='Inspect or add timestamped natural-language notes')
    notes_sub = p_notes.add_subparsers(dest='notes_cmd', required=True)
    notes_sub.add_parser('list', help='List all notes')
    p_n_add = notes_sub.add_parser('add', help='Add a note at current or specified timestamp/window')
    p_n_add.add_argument('--text', type=str, required=True)
    p_n_add.add_argument('--tag', type=str, default='General')
    p_n_add.add_argument('--start-toa-s', type=float, default=None)
    p_n_add.add_argument('--start-rel-s', type=float, default=None)
    p_n_add.add_argument('--end-toa-s', type=float, default=None)
    p_n_add.add_argument('--end-rel-s', type=float, default=None)
    p_n_del = notes_sub.add_parser('delete', help='Delete a note by note_id')
    p_n_del.add_argument('note_id', type=str)
    p_n_exp = notes_sub.add_parser('export', help='Export notes to JSON file')
    p_n_exp.add_argument('path', type=str)
    p_n_load = notes_sub.add_parser('load', help='Load notes from JSON file')
    p_n_load.add_argument('path', type=str)

    # transitions (action segmentation on horizontal timeline)
    p_tr = sub.add_parser('transitions', help='Inspect, add, delete, load, or save timeline action segments')
    tr_sub = p_tr.add_subparsers(dest='tr_cmd', required=True)
    tr_sub.add_parser('list', help='List all action segmentation intervals and available labels')
    p_tr_add = tr_sub.add_parser('add', help='Add an action segment interval on the timeline')
    p_tr_add.add_argument('--label', type=str, required=True, help='Activity label (e.g. Walking, Standing)')
    p_tr_add.add_argument('--start-toa-s', type=float, default=None)
    p_tr_add.add_argument('--start-rel-s', type=float, default=None)
    p_tr_add.add_argument('--end-toa-s', type=float, default=None)
    p_tr_add.add_argument('--end-rel-s', type=float, default=None)
    p_tr_add.add_argument('--duration-s', type=float, default=2.0, help='Duration if end is omitted (default: 2.0)')
    p_tr_add.add_argument('--track', type=int, default=0, help='Timeline track index 0..2 (default: 0)')
    p_tr_del = tr_sub.add_parser('delete', help='Delete an action segment by index')
    p_tr_del.add_argument('index', type=int)
    tr_sub.add_parser('clear', help='Clear all action segments')
    p_tr_save = tr_sub.add_parser('save', help='Save action segments to HDF5')
    p_tr_save.add_argument('path', type=str)
    p_tr_load = tr_sub.add_parser('load', help='Load action segments from HDF5')
    p_tr_load.add_argument('path', type=str)

    # aois (area of interest bounding boxes on 2x2 camera grid)
    p_aoi = sub.add_parser('aois', help='Inspect, jump, add, delete, load, or export multi-view AOI bounding boxes')
    aoi_sub = p_aoi.add_subparsers(dest='aoi_cmd', required=True)
    aoi_sub.add_parser('list', help='List all staged multi-view AOI entries')
    p_aoi_jump = aoi_sub.add_parser('jump', help='Jump playhead and viewports to staged AOI index')
    p_aoi_jump.add_argument('index', type=int)
    p_aoi_jump.add_argument('--no-wait', action='store_true')
    p_aoi_add = aoi_sub.add_parser('add', help='Add an AOI entry (from current boxes or --bboxes-json)')
    p_aoi_add.add_argument('--toa-s', type=float, default=None)
    p_aoi_add.add_argument('--rel-s', type=float, default=None)
    p_aoi_add.add_argument(
        '--bboxes-json',
        type=str,
        default=None,
        help='JSON object mapping cam_id -> [x1, y1, x2, y2] or null',
    )
    p_aoi_add.add_argument('--no-commit', action='store_true', help='Only position boxes on canvas without staging')
    p_aoi_del = aoi_sub.add_parser('delete', help='Delete staged AOI entry by index')
    p_aoi_del.add_argument('index', type=int)
    aoi_sub.add_parser('clear', help='Clear all staged AOI entries')
    p_aoi_load = aoi_sub.add_parser('load', help='Load AOI Zarr collection')
    p_aoi_load.add_argument('path', type=str)
    p_aoi_exp = aoi_sub.add_parser('export', help='Export staged AOIs to Zarr v3 store')
    p_aoi_exp.add_argument('path', type=str)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    base_url = _resolve_url(args.url)
    timeout = float(args.timeout)

    if args.mode is not None:
        status_check = _request_json(base_url, 'GET', '/status', timeout_s=timeout)
        actual_mode = (status_check.get('data') or {}).get('mode')
        if actual_mode != args.mode:
            print(
                json.dumps(
                    {
                        'ok': False,
                        'error': (
                            f'Mode mismatch: required {args.mode!r}, but server at {base_url} '
                            f'is running in {actual_mode!r} mode.'
                        ),
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            raise SystemExit(2)
        if args.command == 'status':
            print(json.dumps(status_check, indent=2))
            return 0

    if args.command == 'status':
        res = _request_json(base_url, 'GET', '/status', timeout_s=timeout)
    elif args.command == 'play':
        res = _request_json(
            base_url,
            'POST',
            '/play',
            {
                'speed': args.speed,
                'toa_s': args.toa_s,
                'rel_s': args.rel_s,
                'frame_idx': args.frame_idx,
                'cam_id': args.cam_id,
                'until_toa_s': args.until_toa_s,
                'until_rel_s': args.until_rel_s,
                'until_frame_idx': args.until_frame_idx,
                'until_cam_id': args.until_cam_id,
                'duration_s': args.duration_s,
                'wait': args.wait,
                'timeout_s': max(1.0, timeout - 1.0),
            },
            timeout_s=timeout,
        )
    elif args.command == 'play-to':
        res = _request_json(
            base_url,
            'POST',
            '/play-to',
            {
                'toa_s': args.toa_s,
                'rel_s': args.rel_s,
                'frame_idx': args.frame_idx,
                'cam_id': args.cam_id,
                'duration_s': args.duration_s,
                'speed': args.speed,
                'start_toa_s': args.start_toa_s,
                'start_rel_s': args.start_rel_s,
                'start_frame_idx': args.start_frame_idx,
                'start_cam_id': args.start_cam_id,
                'wait': args.wait,
                'timeout_s': max(1.0, timeout - 1.0),
            },
            timeout_s=timeout,
        )
    elif args.command == 'pause':
        res = _request_json(
            base_url,
            'POST',
            '/pause',
            {'wait': args.wait},
            timeout_s=timeout,
        )
    elif args.command == 'toggle-play':
        res = _request_json(base_url, 'POST', '/toggle-play', {}, timeout_s=timeout)
    elif args.command == 'speed':
        res = _request_json(base_url, 'POST', '/speed', {'speed': args.speed}, timeout_s=timeout)
    elif args.command == 'seek':
        res = _request_json(
            base_url,
            'POST',
            '/seek',
            {
                'toa_s': args.toa_s,
                'rel_s': args.rel_s,
                'frame_idx': args.frame_idx,
                'cam_id': args.cam_id,
                'wait': not args.no_wait,
            },
            timeout_s=timeout,
        )
    elif args.command == 'step':
        res = _request_json(
            base_url,
            'POST',
            '/step',
            {'frames': args.frames, 'wait': not args.no_wait},
            timeout_s=timeout,
        )
    elif args.command == 'overlays':
        payload: Dict[str, Any] = {
            'show_bbox': args.bbox,
            'show_mask': args.masks,
            'show_pose': args.poses,
            'show_reid_label': args.reid,
            'show_detections': args.detections,
        }
        if args.expand_cam is not None:
            payload['expand_camera'] = None if args.expand_cam.lower() in ('none', 'off', '') else args.expand_cam
        res = _request_json(base_url, 'POST', '/overlays', payload, timeout_s=timeout)
    elif args.command == 'snapshot':
        res = _request_json(
            base_url,
            'POST',
            '/snapshot',
            {
                'toa_s': args.toa_s,
                'rel_s': args.rel_s,
                'frame_idx': args.frame_idx,
                'cam_id': args.cam_id,
                'out_dir': args.out_dir,
                'prefix': args.prefix,
                'modalities': args.modalities,
                'grid_width': args.grid_width,
                'grid_height': args.grid_height,
                'camera_width': args.camera_width,
                'camera_height': args.camera_height,
                'pose_width': args.pose_width,
                'pose_height': args.pose_height,
            },
            timeout_s=timeout,
        )
    elif args.command == 'anomalies':
        res = _request_json(
            base_url,
            'POST',
            '/anomalies',
            {
                'cam_id': args.cam_id,
                'reasons': args.reasons,
                'min_reid_sim': args.min_reid_sim,
                'min_reid_margin': args.min_reid_margin,
                'min_target_prob': args.min_target_prob,
                'max_gap_frames': args.max_gap_frames,
                'limit': args.limit,
            },
            timeout_s=timeout,
        )
    elif args.command == 'notes':
        if args.notes_cmd == 'list':
            res = _request_json(base_url, 'GET', '/notes', timeout_s=timeout)
        elif args.notes_cmd == 'add':
            res = _request_json(
                base_url,
                'POST',
                '/notes',
                {
                    'text': args.text,
                    'tag': args.tag,
                    'start_toa_s': args.start_toa_s,
                    'start_rel_s': args.start_rel_s,
                    'end_toa_s': args.end_toa_s,
                    'end_rel_s': args.end_rel_s,
                },
                timeout_s=timeout,
            )
        elif args.notes_cmd == 'delete':
            res = _request_json(base_url, 'POST', '/notes/delete', {'note_id': args.note_id}, timeout_s=timeout)
        elif args.notes_cmd == 'export':
            res = _request_json(base_url, 'POST', '/notes/export', {'path': args.path}, timeout_s=timeout)
        else:
            res = _request_json(base_url, 'POST', '/notes/load', {'path': args.path}, timeout_s=timeout)
    elif args.command == 'transitions':
        if args.tr_cmd == 'list':
            res = _request_json(base_url, 'GET', '/transitions', timeout_s=timeout)
        elif args.tr_cmd == 'add':
            res = _request_json(
                base_url,
                'POST',
                '/transitions',
                {
                    'label': args.label,
                    'start_toa_s': args.start_toa_s,
                    'start_rel_s': args.start_rel_s,
                    'end_toa_s': args.end_toa_s,
                    'end_rel_s': args.end_rel_s,
                    'duration_s': args.duration_s,
                    'track': args.track,
                },
                timeout_s=timeout,
            )
        elif args.tr_cmd == 'delete':
            res = _request_json(base_url, 'POST', '/transitions/delete', {'index': args.index}, timeout_s=timeout)
        elif args.tr_cmd == 'clear':
            res = _request_json(base_url, 'POST', '/transitions/clear', {}, timeout_s=timeout)
        elif args.tr_cmd == 'save':
            res = _request_json(base_url, 'POST', '/transitions/save', {'path': args.path}, timeout_s=timeout)
        else:
            res = _request_json(base_url, 'POST', '/transitions/load', {'path': args.path}, timeout_s=timeout)
    elif args.command == 'aois':
        if args.aoi_cmd == 'list':
            res = _request_json(base_url, 'GET', '/aois', timeout_s=timeout)
        elif args.aoi_cmd == 'jump':
            res = _request_json(
                base_url,
                'POST',
                '/aois/jump',
                {'index': args.index, 'wait': not args.no_wait},
                timeout_s=timeout,
            )
        elif args.aoi_cmd == 'add':
            bboxes = json.loads(args.bboxes_json) if args.bboxes_json else None
            res = _request_json(
                base_url,
                'POST',
                '/aois',
                {
                    'toa_s': args.toa_s,
                    'rel_s': args.rel_s,
                    'bboxes': bboxes,
                    'commit': not args.no_commit,
                },
                timeout_s=timeout,
            )
        elif args.aoi_cmd == 'delete':
            res = _request_json(base_url, 'POST', '/aois/delete', {'index': args.index}, timeout_s=timeout)
        elif args.aoi_cmd == 'clear':
            res = _request_json(base_url, 'POST', '/aois/clear', {}, timeout_s=timeout)
        elif args.aoi_cmd == 'load':
            res = _request_json(base_url, 'POST', '/aois/load', {'path': args.path}, timeout_s=timeout)
        else:
            res = _request_json(base_url, 'POST', '/aois/export', {'path': args.path}, timeout_s=timeout)
    else:
        raise SystemExit(f'Unsupported command: {args.command}')

    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
