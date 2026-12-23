# PysioViz Agent & MCP Automation Architecture

PysioViz exposes an in-process, loopback-only (`127.0.0.1`) semantic control surface on top of the live PyQt6 application so AI agents, local VLMs, CLI scripts, and MCP servers can navigate multimodal recordings, extract synchronized high-resolution snapshots and telemetry, and inspect or edit annotations without duplicating GUI logic or relying on fragile OS pixel-clicking.

---

## System Overview

```mermaid
flowchart LR
    Agent["Agent / Skill / MCP Client / Local VLM"] --> CLI["pysioviz-agent CLI\n(src/pysioviz/agent/cli.py)"]
    CLI -- "HTTP/JSON (127.0.0.1)" --> Server["AgentBridgeServer\n(ThreadingHTTPServer daemon)"]
    Server -- "Queued invoke on Qt Main Thread" --> Controller["AgentController\n(QObject on GUI thread)"]
    Controller --> Win["PysiovizMainWindow\n(internal play_to & resolve_timestamp API)"]
    Win --> PE["PlaybackEngine\n(native play_to / seek / step / state)"]
    Win --> VGD["VideoGridDock\n(sync wait + arbitrary-res render + AOIs)"]
    Win --> P3D["Pose3DDock\n(grabFramebuffer / SW fallback)"]
    Win --> POM["PipelineOverlayManager\n(telemetry + anomaly queries)"]
    Win --> TL["AnnotationTimelineDock\n(transitions / action segments)"]
    Win --> Notes["NotesEditorDock\n(natural language notes)"]
```

### Design Principles
- **Single source of truth:** Visual overlays (`VideoCanvasWidget._paint_to`), 3D pose rendering (`Pose3DDock`), and timeline synchronization (`PlaybackEngine`) are shared verbatim between live desktop co-browsing and `--headless` offscreen extraction.
- **Strict Qt thread safety:** `AgentBridgeServer` runs on a background daemon thread and marshals every request onto the Qt GUI thread via a queued signal (`AgentController.dispatch`).
- **Loopback-only & opt-in:** The bridge only starts when `--agent-port` (or `PYSIOVIZ_AGENT_PORT`) is provided, or automatically in `--headless` mode.
- **Clean regime isolation:**
  - **Live co-browsing (`--agent-port 8765`):** Registers in `~/.pysioviz/agent_server.json` with `"mode": "live"`. Callers enforce live attachment with `pysioviz-agent --mode live ...` so an agent never silently falls back to a hidden headless process.
  - **Headless batch / high-res (`--headless`):** Runs under `QT_QPA_PLATFORM=offscreen`, prints `PYSIOVIZ_AGENT_URL=http://127.0.0.1:<port>`, and intentionally does **not** overwrite `~/.pysioviz/agent_server.json`. Callers target it explicitly with `--url <url> --mode headless`.

---

## Native Internal `play_to` Architecture

To allow an agent or MCP tool to play smoothly to a target timestamp (`toa_s` / `rel_s`) or camera frame (`frame_idx`, `cam_id`) **without continuously polling or monitoring the GUI**, `PlaybackEngine` and `PysiovizMainWindow` implement `play_to` natively on the Qt timer loop (with no extra GUI controls exposed to the user):

```mermaid
sequenceDiagram
    participant Caller as MCP / AgentController / Internal Caller
    participant Win as PysiovizMainWindow (internal API)
    participant PE as PlaybackEngine
    participant Docks as VideoGrid / Pose3D / Timeline Docks

    Caller->>Win: play_to(frame_idx=450, cam_id="40478064", speed=1.5)
    Win->>Win: resolve_timestamp(...) -> target_toa_s
    Win->>PE: play_to(target_toa_s, speed=1.5)
    PE-->>Caller: returns immediately (non-blocking by default)
    loop Every QTimer tick
        PE->>Docks: time_changed(t)
    end
    Note over PE: new_t >= target_toa_s -> clamp BEFORE emit (zero overshoot)
    PE->>Docks: time_changed(target_toa_s)
    PE->>PE: pause() & clear _stop_target_toa_s
    PE-->>Win: target_reached(target_toa_s)
```

### Edge-Case Semantics
- **Zero overshoot:** On the tick where `new_t >= stop_target`, `PlaybackEngine._on_tick()` clamps `_current_toa_s = stop_target` *before* emitting `time_changed`, pauses, and emits `target_reached(stop_target)`—avoiding double-seeks in FFmpeg video workers.
- **Backward target (`target < current_toa_s`):** `PlaybackEngine.play_to()` automatically seeks backward to `target`, pauses if playing, and emits `target_reached(target)`.
- **User interruption:** Manual `pause()`, `set_time()`, `start_scrubbing()`, `set_range()`, or calling plain `play()` cancels any active `play_to` target and emits `target_cancelled(current_toa_s)`.

---

## Non-Blocking vs. Blocking (`wait=True`) Playback & Token Usage Implications

Both the HTTP endpoint (`POST /play-to`, `POST /play`) and CLI (`pysioviz-agent play-to ...`) support two execution modes:

| Mode | Flag / Parameter | Behavior | Best Used When |
| :--- | :--- | :--- | :--- |
| **Non-blocking (default)** | `wait=False` (omit `--wait`) | Returns immediately once playback starts; the GUI plays autonomously to the target and stops itself. | Interactive co-browsing where the user just wants the GUI to play to a moment while the agent finishes its turn immediately. |
| **Blocking (event-driven)** | `wait=True` (`--wait`) | Holds the single tool/CLI call open on an event-driven `QEventLoop` (`target_reached` / `target_cancelled`, zero polling) until playback arrives and frames settle. | Chained agent workflows where the user prompts the agent to **wait while PysioViz plays to the target** and then immediately capture a snapshot or inspect telemetry on arrival. |

> [!TIP]
> **Prompting the agent to block & token-usage implications:**
> A user can explicitly prompt the agent to block while PysioViz plays to a target (e.g., *"play to 00:01:45 at 2x speed, wait until it arrives, and then take a high-res snapshot"*), which maps to `wait=True` / `--wait`.
>
> - **Token efficiency vs. polling:** Event-driven blocking (`wait=True`) consumes **far fewer tokens** than an agent polling `status` in a loop—because each polling iteration re-sends the full conversation history as input tokens to the LLM, whereas `wait=True` completes in a **single tool call** with zero extra LLM turns.
> - **Latency & timeout trade-off:** Blocking keeps the active tool call open for the wall-clock playback duration (respecting `--timeout` / `timeout_s`). For long segments, either increase playback `--speed` (e.g. `2.0`–`4.0`), use non-blocking `play-to` when no follow-up action is needed, or use `seek` directly if smooth visual playback isn't required.
