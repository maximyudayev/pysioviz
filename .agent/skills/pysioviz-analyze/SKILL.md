---
name: pysioviz-analyze
description: Navigate PysioViz live or headlessly to extract synchronized multimodal snapshots (2x2 video grid, per-camera high-res frames, 3D pose) and pipeline telemetry for post-mortem failure root-cause analysis, and inspect or update timeline transitions, AOIs, and notes.
---

# PysioViz Post-Mortem Multimodal Analysis

Use `pysioviz-agent` to inspect a live PysioViz desktop session (co-browsing alongside the user) or an offscreen headless PysioViz session with pixel-identical pipeline overlays and exact numeric telemetry.

## 1. Connect or Launch

First check whether the user already has a live PysioViz session running with the agent bridge enabled:

```bash
uv run pysioviz-agent status
```

- `pysioviz-agent` automatically discovers the active server from `--url`, `PYSIOVIZ_AGENT_URL`, or `~/.pysioviz/agent_server.json`.
- If the user wants to co-browse live, ask them to launch PysioViz with `--agent-port 8765` (or any port).
- If no live session is running and you need headless batch inspection (with selectable decode & render resolution):

```bash
uv run pysioviz --headless --base-path "<session_dir>" --pipeline-dir "<pipeline_dir>" --target-height 1080 --headless-width 2560 --headless-height 1440
```

Read the printed `PYSIOVIZ_AGENT_URL=http://127.0.0.1:<port>` line (or let `pysioviz-agent` auto-discover it).

## 2. Locate Candidate Failure Windows

- **User-guided co-browsing:** Use `current_toa_s` / `elapsed_s` from `pysioviz-agent status` to inspect whatever moment the user is currently viewing.
- **Automated triage:** Query loaded pipeline artifacts (`frame_index.parquet`, `detections.parquet`) for contiguous anomaly intervals:

```bash
uv run pysioviz-agent anomalies --reasons missing_target,low_reid_margin,low_reid_sim,track_switch --limit 25
```

Look for:
- `missing_target`: target dropped (`subj_present=False`).
- `low_reid_margin` / `low_reid_sim` / `low_target_prob`: identity ambiguity or person crossover.
- `track_switch`: sudden `track_id` change on a camera.
- `multi_detection`: add to `--reasons` when investigating crowded scenes or bystander interference.

## 3. Capture Synchronized Multimodal Brackets

For each failure window (around `peak_rel_s` or `peak_toa_s`), capture a short temporal bracket (`t - 0.5s`, `t`, `t + 0.5s`):

```bash
uv run pysioviz-agent snapshot --rel-s 42.0 --out-dir ./postmortem_snaps --prefix t_pre --modalities video_grid,pose_3d --grid-width 2560 --grid-height 1440
uv run pysioviz-agent snapshot --rel-s 42.5 --out-dir ./postmortem_snaps --prefix t_peak --modalities video_grid,video_cameras,pose_3d --grid-width 2560 --grid-height 1440 --camera-width 1920 --camera-height 1080
uv run pysioviz-agent snapshot --rel-s 43.0 --out-dir ./postmortem_snaps --prefix t_post --modalities video_grid,pose_3d --grid-width 2560 --grid-height 1440
```

Tips:
- Use `--camera-width` / `--camera-height` with `video_cameras` whenever you need full-resolution single-camera inspection (e.g., distant foot contact, partial occlusion, tight detector boxes) without resizing the user's live GUI.
- Toggle overlays cleanly if visual clutter obscures the raw video:
  ```bash
  uv run pysioviz-agent overlays --masks off --detections on --poses on
  ```
- Step frame-by-frame around an abrupt failure:
  ```bash
  uv run pysioviz-agent step 1
  uv run pysioviz-agent step -1
  ```

## 4. Correlate Visual Evidence with Telemetry

Open the saved PNGs (`*_video_grid.png`, `*_cam_<id>.png`, `*_pose_3d.png`) and cross-reference `*_manifest.json`:

1. **Stage 1 Detection vs. Association:** Compare `num_detections` and `all_detections` (`det_score`, `reid_sim_anchor`, `reid_margin`, `target_prob`, `is_target`, `assoc_state`) across all 4 cameras.
   - 0 detections on a camera -> detector miss / severe occlusion / out-of-FOV.
   - >=2 detections with low `reid_margin` -> identity crossover / distractor person.
2. **Segmentation Mask Quality:** Check `has_mask` and visually inspect the emerald mask overlay for bleed onto bystanders or background clutter.
3. **2D / 3D Pose Integrity:** Compare `keypoints_summary` (`mean_conf`, `valid_gt_0_2`) with the 3D Xsens skeleton (`pose_3d.png` and `telemetry.pose_3d.positions_3d`) to distinguish true subject motion from 2D landmark collapse.

## 5. Inspect or Annotate Timeline Transitions, AOIs, and Notes

- **Log a post-mortem finding directly onto the live timeline** so the user sees it immediately:
  ```bash
  uv run pysioviz-agent notes add --start-rel-s 42.2 --end-rel-s 42.8 --tag Failure --text "Cam 40549960 Re-ID swap during clinician crossover (margin dropped to 0.01)"
  ```
- **Inspect or edit timeline action transitions (action segmentation):**
  ```bash
  uv run pysioviz-agent transitions list
  uv run pysioviz-agent transitions add --label "Standing Turn Left" --start-rel-s 41.0 --end-rel-s 43.5 --track 0
  uv run pysioviz-agent transitions save ./annotations.hdf5
  ```
- **Inspect, jump to, or stage multi-view AOI bounding boxes:**
  ```bash
  uv run pysioviz-agent aois list
  uv run pysioviz-agent aois jump 0
  uv run pysioviz-agent aois add --rel-s 42.5 --bboxes-json '{"40478064": [400, 180, 820, 920]}'
  uv run pysioviz-agent aois export ./aoi_bboxes.zarr
  ```
