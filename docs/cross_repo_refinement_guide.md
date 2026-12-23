# Cross-Repository Refinement Guide (`hermes-gait-analysis` ↔ `pysioviz`)

This guide explains how to drive **PysioViz** from another repository - specifically `C:\Users\maxim\Documents\Code\Frameworks\hermes-gait-analysis` - so an AI agent can extract synchronized multimodal data in the exact GUI format, assess pipeline algorithm quality, present results to you visually, and run autonomous `/goal`-driven refinement loops.

> **Current transport note:** PysioViz currently exposes the **localhost HTTP/JSON bridge + `pysioviz-agent` CLI** (`src/pysioviz/agent/{controller.py,server.py,cli.py}`), which works today from any repo or script. A thin stdio/FastMCP wrapper can be layered on top of the same `127.0.0.1` HTTP endpoints later without changing any workflow below.

---

## 1. Keep Python Environments Isolated

`hermes-gait-analysis` uses its own ROCm/DirectML environment (`uv run --extra gfx1103 ...`). **Do not install `pysioviz` into that venv.** Always invoke PysioViz and `pysioviz-agent` through `uv --directory` so they run inside PysioViz's own environment:

```powershell
$PYSIOVIZ = "C:\Users\maxim\Documents\Code\Frameworks\pysioviz"
$HERMES   = "C:\Users\maxim\Documents\Code\Frameworks\hermes-gait-analysis"
$DATA     = "$HERMES\data"

# Launch PysioViz from its own venv
uv --directory $PYSIOVIZ run pysioviz --headless ...

# Send commands via pysioviz-agent from its own venv
uv --directory $PYSIOVIZ run pysioviz-agent ...
```

---

## 2. Share the Skill Across Repositories

Note the folder-name difference:
- `pysioviz` stores the skill at `.agent\skills\pysioviz-analyze\SKILL.md`
- `hermes-gait-analysis` stores skills under `.agents\skills\`

### Option A: Directory junction (recommended - single source of truth)
Run once in PowerShell so edits to the skill in `pysioviz` are immediately visible in `hermes-gait-analysis`:

```powershell
New-Item -ItemType Junction `
  -Path "C:\Users\maxim\Documents\Code\Frameworks\hermes-gait-analysis\.agents\skills\pysioviz-analyze" `
  -Target "C:\Users\maxim\Documents\Code\Frameworks\pysioviz\.agent\skills\pysioviz-analyze"
```

### Option B: Reference from repo instructions
Add a note in `hermes-gait-analysis\.agents\artifacts\gui_integration.md` instructing the agent to read `C:\Users\maxim\Documents\Code\Frameworks\pysioviz\.agent\skills\pysioviz-analyze\SKILL.md` and prefer `pysioviz-agent` over the standalone `multimodal_snapshot/scripts/extract_snapshot.py` port.

### Option C: Global skill directory
Copy or junction the skill into `~/.gemini/antigravity/` skills directory if you want every workspace on the workstation to discover it automatically.

---

## 3. Regime Selection: Live vs. Headless

Always enforce the regime explicitly with `--mode live` or `--mode headless` so an agent never silently falls back to a hidden headless window when you expect your desktop GUI to move. See [Agent & MCP Automation Architecture](mcp_architecture.md) for the full design.

| Regime | Flag | Discovery | Best For |
| :--- | :--- | :--- | :--- |
| **Live co-browsing** | `--mode live` | Auto-discovers `~/.pysioviz/agent_server.json` (written when started with `--agent-port 8765`) | Showing results visually to you, interactive post-mortem debugging, dropping notes/transitions/AOIs on the live timeline |
| **Headless batch / loop** | `--mode headless` + `--url <url>` | Prints `PYSIOVIZ_AGENT_URL=http://127.0.0.1:<port>`; **never** overwrites `~/.pysioviz/agent_server.json` | Unattended `/goal` refinement loops, CI, high-res (`--target-height 1080+`) offline extraction without disturbing your desktop |

---

## 4. Regime A: Headless Autonomous Refinement Loop (`/goal`)

Use this pattern whenever the agent iteratively modifies `hermes-gait-analysis` (e.g., Stage 1 ingestion/Re-ID/masks, Stage 4 landmarks, Stage 8 reprojection telemetry) and evaluates the output with PysioViz.

### Step-by-step iteration
1. **Run the pipeline stage** inside `hermes-gait-analysis`'s ROCm environment:
   ```powershell
   uv run --extra gfx1103 ...   # outputs updated data/01_ingestion/, 04_landmarks/, 08_gui_telemetry/
   ```
2. **Start a fresh headless PysioViz instance** (restarting guarantees fresh Parquet/Zarr/JSON reads with no stale caches):
   ```powershell
   uv --directory $PYSIOVIZ run pysioviz --headless `
     --base-path "$DATA\00_raw_input" `
     --pipeline-dir "$DATA" `
     --target-height 1080 --headless-width 2560 --headless-height 1440
   ```
   Capture the printed `PYSIOVIZ_AGENT_URL=http://127.0.0.1:<port>` into `$URL`.
3. **Triage anomalies quantitatively:**
   ```powershell
   uv --directory $PYSIOVIZ run pysioviz-agent --url $URL --mode headless `
     anomalies --reasons missing_target,low_reid_margin,low_reid_sim,track_switch --limit 25
   ```
4. **Extract synchronized high-resolution snapshots & JSON telemetry:**
   ```powershell
   uv --directory $PYSIOVIZ run pysioviz-agent --url $URL --mode headless snapshot `
     --frame 3100 --cam 40478064 `
     --modalities video_grid,video_cameras,pose_3d `
     --grid-width 2560 --grid-height 1440 `
     --camera-width 1920 --camera-height 1080 `
     --out-dir "$HERMES\.agents\artifacts\snapshots" `
     --prefix iter1_f3100
   ```
5. **Assess quality** by inspecting both:
   - Visual PNGs (`*_video_grid.png`, `*_cam_<id>.png`, `*_pose_3d.png`) - check mask bleed, bbox tightness, occlusion handling, 2D/3D skeleton alignment.
   - Numeric manifest (`*_manifest.json`) - check `reid_cosine_sim`, `reid_margin`, `target_prob`, `num_detections`, `all_detections`, `keypoints_summary`, `pose_3d.positions_3d`.
6. **Stop the headless PysioViz process** before editing and re-running the next pipeline iteration.

### Writing an effective `/goal` prompt in `hermes-gait-analysis`
Include explicit quantitative **and** visual exit criteria, for example:
- *"Fix Re-ID swaps in Stage 1 between frames 3000–3600. After each code change, re-run Stage 1 (`uv run --extra gfx1103 ...`), launch a fresh headless PysioViz via `uv --directory C:\Users\maxim\Documents\Code\Frameworks\pysioviz run pysioviz --headless --base-path data\00_raw_input --pipeline-dir data --target-height 1080`, verify via `pysioviz-agent --url <URL> --mode headless` that `anomalies` reports zero `track_switch` and `missing_target` intervals in that range with `reid_margin > 0.15`, and visually confirm clean masks with no bystander bleed in `video_cameras` snapshots before stopping."*

---

## 5. Regime B: Live Visual Review & Co-Browsing

When an iteration finishes and you want the agent to walk you through the results visually in your desktop window:

1. **Launch PysioViz live** pointing at the `hermes-gait-analysis` dataset:
   ```powershell
   uv --directory $PYSIOVIZ run pysioviz `
     --base-path "$DATA\00_raw_input" `
     --pipeline-dir "$DATA" `
     --agent-port 8765
   ```
2. **Drive it from the `hermes-gait-analysis` agent using `--mode live`** (fails fast if the live window isn't reachable):
   ```powershell
   # Check connection and current user playhead
   uv --directory $PYSIOVIZ run pysioviz-agent --mode live status

   # Smoothly play to a frame (non-blocking by default; add --wait to pause turn until arrival)
   uv --directory $PYSIOVIZ run pysioviz-agent --mode live play-to --frame 3100 --cam 40478064 --speed 1.5

   # Adjust overlays live
   uv --directory $PYSIOVIZ run pysioviz-agent --mode live overlays --masks on --detections on --poses on

   # Drop findings or annotations directly onto your live timeline
   uv --directory $PYSIOVIZ run pysioviz-agent --mode live notes add `
     --start-rel-s 42.2 --end-rel-s 42.8 --tag Failure `
     --text "Cam 40549960 Re-ID swap during clinician crossover (margin 0.01)"
   ```

> **Tip (`--wait` vs. non-blocking):** Leave `--wait` off when you just want the GUI to play to a moment while the agent finishes immediately. Pass `--wait` when you ask the agent to play to a target *and then* take a snapshot or inspect telemetry upon arrival-event-driven waiting uses far fewer LLM tokens than polling `status` in a loop.

---

## 6. Known Limitations & Optional Future Enhancements

- **Overlay hot-reload:** There is currently no `POST /reload-overlays` endpoint in `src/pysioviz/agent/server.py`.
  - In **headless** mode: simply terminate and restart `--headless` each loop iteration.
  - In **live** mode: restart PysioViz with `--agent-port 8765`, or use *File → Load Pipeline Overlays* manually after pipeline artifacts change.
- **MCP server wrapper:** Adding a thin stdio/FastMCP wrapper around `AgentBridgeServer` (or `pysioviz-agent`) is straightforward once you want native MCP tool discovery across Antigravity and other MCP hosts.
