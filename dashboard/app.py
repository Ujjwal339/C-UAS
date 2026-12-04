import asyncio
import json
import time
from typing import Any, Dict, List
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from core.capture import FrameRingBuffer


class EventNoteRequest(BaseModel):
    level: str = "INFO"
    message: str


class TelemetryState:
    """Holds latest HUD telemetry and bounded event history."""

    def __init__(self, max_events: int = 200):
        self.max_events = max_events
        self.events: List[Dict[str, Any]] = []
        self.latest_status: Dict[str, Any] = {
            "state": "PREVIEW_SCAN",
            "active_track": None,
            "health": {"fps": 0.0, "gpu_mem_mb": None, "status": "NOMINAL"},
        }

    def log_event(self, level: str, message: str) -> None:
        entry = {
            "ts": round(time.time(), 3),
            "level": level,
            "message": message,
        }
        self.events.append(entry)
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events :]

    def update_status(self, state: str, active_track: Dict[str, Any] | None, health: Dict[str, Any]) -> None:
        self.latest_status = {
            "state": state,
            "active_track": active_track,
            "health": health,
        }


HUD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Drone Tracker &amp; Follower Monitor</title>
  <style>
    :root {
      --bg: #0b0e14;
      --surface: #121722;
      --surface-2: #182030;
      --border: #263145;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #f59e0b;
      --ok: #22c55e;
      --warn: #eab308;
      --danger: #ef4444;
      --info: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 18px 22px;
    }
    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
      padding-bottom: 14px;
      margin-bottom: 16px;
      gap: 14px;
      flex-wrap: wrap;
    }
    .brand-title { font-size: 18px; font-weight: 700; margin: 0; }
    .brand-sub { font-size: 13px; color: var(--muted); margin-top: 3px; }
    .status-group { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .pill {
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--muted);
    }
    .pill.live { border-color: rgba(34, 197, 94, 0.45); color: var(--ok); background: rgba(34, 197, 94, 0.1); }
    .pill.dryrun { border-color: rgba(56, 189, 248, 0.45); color: var(--info); background: rgba(56, 189, 248, 0.1); }
    .pill.warn { border-color: rgba(234, 179, 8, 0.45); color: var(--warn); background: rgba(234, 179, 8, 0.12); }
    .pill.offline { border-color: rgba(239, 68, 68, 0.45); color: #f87171; background: rgba(239, 68, 68, 0.1); }
    .state-banner {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      padding: 12px 16px;
      margin-bottom: 16px;
      flex-wrap: wrap;
    }
    .state-main { font-size: 15px; font-weight: 700; }
    .state-code {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      padding: 3px 8px;
      border-radius: 5px;
      background: var(--surface-2);
      color: var(--accent);
      border: 1px solid var(--border);
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1.75fr) minmax(350px, 1fr);
      gap: 16px;
      align-items: start;
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .panel-hdr {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
      margin-bottom: 12px;
      font-size: 13px;
      font-weight: 600;
      gap: 8px;
      flex-wrap: wrap;
    }
    .panel-hint { font-size: 12px; color: var(--muted); font-weight: 400; }
    .feed-wrap {
      position: relative;
      background: #06080c;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }
    .feed-tag {
      position: absolute;
      top: 10px;
      left: 10px;
      background: rgba(11, 14, 20, 0.85);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 10px;
      font-size: 12px;
      color: var(--text);
    }
    img.feed { width: 100%; display: block; max-height: 70vh; object-fit: contain; }
    .controls-bar {
      display: flex;
      gap: 8px;
      margin-top: 10px;
      flex-wrap: wrap;
      align-items: center;
    }
    button.btn {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    button.btn:hover { border-color: var(--accent); }
    button.btn.active { border-color: var(--warn); color: var(--warn); }
    .stack { display: flex; flex-direction: column; gap: 16px; }
    .cards { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
    .card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .card-label { font-size: 11px; color: var(--muted); margin-bottom: 4px; }
    .card-val { font-size: 16px; font-weight: 700; color: var(--text); }
    .card-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
    .standoff-alert {
      margin-top: 10px;
      border-radius: 8px;
      padding: 9px 12px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--ok);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .standoff-alert.near {
      border-color: rgba(239, 68, 68, 0.55);
      background: rgba(239, 68, 68, 0.14);
      color: #fca5a5;
    }
    .standoff-alert.caution {
      border-color: rgba(234, 179, 8, 0.55);
      background: rgba(234, 179, 8, 0.14);
      color: #fde047;
    }
    .cmd-box {
      margin-top: 10px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 12px;
      line-height: 1.5;
    }
    .cmd-title { font-weight: 600; margin-bottom: 4px; display: flex; justify-content: space-between; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .log-list {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      max-height: 210px;
      overflow-y: auto;
      font-size: 12px;
      line-height: 1.5;
    }
    .log-row { padding: 3px 0; border-bottom: 1px solid rgba(148, 163, 184, 0.1); }
    .log-row:last-child { border-bottom: none; }
    .lvl-WARN { color: var(--warn); font-weight: 600; }
    .lvl-ERROR { color: #f87171; font-weight: 600; }
    .lvl-INFO { color: var(--info); font-weight: 600; }
    details { margin-top: 10px; }
    summary { cursor: pointer; font-size: 12px; color: var(--muted); user-select: none; }
    pre {
      margin: 8px 0 0;
      background: #090c12;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 11px;
      color: #cbd5e1;
      max-height: 180px;
      overflow-y: auto;
    }
    @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header class="topbar">
    <div>
      <h1 class="brand-title">Drone Detection &amp; Following Dashboard</h1>
      <div class="brand-sub">Camera Vision &rarr; Target Lock &rarr; Flight Controller Guidance (C-UAS Pipeline)</div>
    </div>
    <div class="status-group">
      <span class="pill dryrun" id="mavlink-pill">MAVLink: DRY-RUN</span>
      <span class="pill offline" id="ws-status">Connecting...</span>
      <span class="pill mono" id="ist-clock">IST --:--:--</span>
    </div>
  </header>

  <section class="state-banner" id="state-banner">
    <div>
      <div class="state-main" id="state-human">Scanning camera feed for drones...</div>
      <div class="brand-sub" id="state-detail">Waiting for a steady target detection before sending follower commands.</div>
    </div>
    <span class="state-code" id="hud-state">PREVIEW_SCAN</span>
  </section>

  <main class="grid">
    <section class="panel">
      <div class="panel-hdr">
        <span>Live Camera Feed</span>
        <span class="panel-hint">Bounding boxes, labels &amp; range overlay</span>
      </div>
      <div class="feed-wrap">
        <div class="feed-tag" id="feed-overlay-pill">Camera Stream</div>
        <img class="feed" id="camera-img" src="/video_feed" alt="Live Camera Feed" />
      </div>
      <div class="controls-bar">
        <button class="btn" id="btn-pause-feed" type="button">Pause Feed</button>
        <button class="btn" id="btn-mark-event" type="button">Stamp Test Marker</button>
        <span class="panel-hint" id="control-feedback"></span>
      </div>
    </section>

    <aside class="stack">
      <section class="panel">
        <div class="panel-hdr">
          <span>Target &amp; Follow Status</span>
          <span class="panel-hint" id="lock-pill">No target locked</span>
        </div>
        <div class="cards">
          <div class="card">
            <div class="card-label">Detected Object</div>
            <div class="card-val" id="trk-cls">None</div>
            <div class="card-sub" id="trk-conf">Confidence: --</div>
          </div>
          <div class="card">
            <div class="card-label">Estimated Distance</div>
            <div class="card-val" id="trk-range">-- m</div>
            <div class="card-sub" id="trk-id">Track ID: --</div>
          </div>
        </div>

        <div class="standoff-alert" id="standoff-badge">
          <span id="standoff-text">Standoff: No active target</span>
          <span class="mono" id="standoff-tag">SAFE</span>
        </div>

        <div class="cmd-box">
          <div class="cmd-title">
            <span>Follower Velocity Command</span>
            <span class="mono" id="cmd-mode">STANDBY</span>
          </div>
          <div class="mono" id="cmd-values">Forward (vx): 0.00 m/s · Side (vy): 0.00 m/s · Vertical (vz): 0.00 m/s · Yaw: 0.0°/s</div>
          <div class="card-sub" id="cmd-reason">No active motion command sent to flight controller.</div>
        </div>

        <div class="cmd-box" id="all-tracks-box">
          <div class="cmd-title">
            <span>All Tracked Drones (Closest First)</span>
            <span class="mono" id="all-tracks-count">0 tracks</span>
          </div>
          <div id="all-tracks-list" style="color: var(--muted); font-size: 12px;">No tracked targets</div>
        </div>

        <details>
          <summary>Show raw target telemetry JSON</summary>
          <pre id="track-info">No active track</pre>
        </details>
      </section>

      <section class="panel">
        <div class="panel-hdr">
          <span>System Health</span>
          <span class="panel-hint" id="hlth-status">NOMINAL</span>
        </div>
        <div class="cards">
          <div class="card">
            <div class="card-label">Processing Speed</div>
            <div class="card-val" id="hlth-fps">0.0 FPS</div>
            <div class="card-sub" id="hlth-frame">Frame #--</div>
          </div>
          <div class="card">
            <div class="card-label">Pipeline State</div>
            <div class="card-val" id="hlth-state">PREVIEW_SCAN</div>
            <div class="card-sub" id="hlth-gpu">GPU/CPU: --</div>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-hdr">
          <span>Recent Events</span>
          <span class="panel-hint">Supervisor &amp; system messages</span>
        </div>
        <div class="log-list" id="event-log">
          <div class="log-row" style="color: var(--muted);">Waiting for events...</div>
        </div>
      </section>
    </aside>
  </main>

  <script>
    const MIN_STANDOFF_WARN_M = 2.0;
    const CAUTION_BUFFER_M = 3.0;

    const STATE_COPY = {
      PREVIEW_SCAN: {
        title: "Scanning for targets",
        detail: "Watching the video stream for drones. No movement commands are sent while scanning.",
        color: "#38bdf8"
      },
      TRACKING: {
        title: "Tracking candidate — confirming drone",
        detail: "A moving object is being tracked and classified. Waiting for steady confidence before lock.",
        color: "#eab308"
      },
      READY: {
        title: "Drone locked — follower ready",
        detail: "Target is confirmed and tracked. Follower computes safe standoff velocity and yaw commands.",
        color: "#22c55e"
      },
      ACTIVE: {
        title: "Actively following target",
        detail: "Guidance loop is actively commanding body-frame velocity and yaw rate within safety limits.",
        color: "#f59e0b"
      },
      FAULT: {
        title: "System fault — motion stopped",
        detail: "A safety or pipeline fault occurred. Follower output is halted for safety.",
        color: "#ef4444"
      }
    };

    function updateClock() {
      const now = new Date();
      const ist = now.toLocaleTimeString("en-GB", { timeZone: "Asia/Kolkata", hour12: false });
      document.getElementById("ist-clock").textContent = "IST " + ist;
    }
    updateClock();
    setInterval(updateClock, 1000);

    function formatIstFromEpoch(ts) {
      if (!ts) return "--:--:--";
      const d = new Date(Number(ts) * 1000);
      return d.toLocaleTimeString("en-GB", { timeZone: "Asia/Kolkata", hour12: false });
    }

    function updateMavlinkPill(events, cmd) {
      const pill = document.getElementById("mavlink-pill");
      const joined = (events || []).map(e => String(e.message || "")).join(" ");
      if (joined.includes("DRY-RUN")) {
        pill.textContent = "MAVLink: DRY-RUN";
        pill.className = "pill dryrun";
      } else if (cmd && cmd.active) {
        pill.textContent = "MAVLink: STREAMING";
        pill.className = "pill live";
      } else {
        pill.textContent = "MAVLink: STANDBY";
        pill.className = "pill warn";
      }
    }

    function updateStandoffBadge(trk) {
      const badge = document.getElementById("standoff-badge");
      const textEl = document.getElementById("standoff-text");
      const tagEl = document.getElementById("standoff-tag");

      if (!trk || typeof trk.range_m !== "number") {
        badge.className = "standoff-alert";
        textEl.textContent = "Standoff: No active target";
        tagEl.textContent = "STANDBY";
        return;
      }

      const r = Number(trk.range_m);
      if (r <= MIN_STANDOFF_WARN_M) {
        badge.className = "standoff-alert near";
        textEl.textContent = `Close range (${r.toFixed(1)} m <= ${MIN_STANDOFF_WARN_M.toFixed(1)} m min standoff) — forward close blocked`;
        tagEl.textContent = "MIN STANDOFF";
      } else if (r <= MIN_STANDOFF_WARN_M + CAUTION_BUFFER_M) {
        badge.className = "standoff-alert caution";
        textEl.textContent = `Approaching standoff limit (${r.toFixed(1)} m vs ${MIN_STANDOFF_WARN_M.toFixed(1)} m min)`;
        tagEl.textContent = "NEAR LIMIT";
      } else {
        badge.className = "standoff-alert";
        textEl.textContent = `Safe standoff (${r.toFixed(1)} m > ${MIN_STANDOFF_WARN_M.toFixed(1)} m min)`;
        tagEl.textContent = "SAFE";
      }
    }

    function renderTelemetry(data) {
      const st = data.status || {};
      const stateCode = st.state || "PREVIEW_SCAN";
      const trk = st.active_track;
      const hlth = st.health || {};
      const eventsAll = data.events || [];
      const info = STATE_COPY[stateCode] || {
        title: stateCode,
        detail: "Pipeline status update.",
        color: "#f59e0b"
      };

      document.getElementById("hud-state").textContent = stateCode;
      document.getElementById("state-human").textContent = info.title;
      document.getElementById("state-detail").textContent = info.detail;
      document.getElementById("state-banner").style.borderLeftColor = info.color;

      const clsName = trk ? (trk.cls_label || trk.label || "Unknown") : "None";
      const confVal = trk && typeof trk.cls_conf === "number" ? `${(trk.cls_conf * 100).toFixed(1)}%` : "--";
      const rangeVal = trk && typeof trk.range_m === "number" ? `${trk.range_m.toFixed(1)} m` : "-- m";
      const trkId = trk && trk.track_id != null ? `Track #${trk.track_id}` : "Track ID: --";

      document.getElementById("trk-cls").textContent = clsName === "None" ? "None" : clsName.toUpperCase();
      document.getElementById("trk-conf").textContent = `Confidence: ${confVal}`;
      document.getElementById("trk-range").textContent = rangeVal;
      document.getElementById("trk-id").textContent = trkId;
      document.getElementById("lock-pill").textContent = trk && trk.locked_track_id != null
        ? `Locked #${trk.locked_track_id}`
        : (trk ? "Candidate track" : "No target locked");
      document.getElementById("track-info").textContent = trk ? JSON.stringify(trk, null, 2) : "No active track";

      const allTrks = (trk && Array.isArray(trk.all_tracks)) ? trk.all_tracks : [];
      const countEl = document.getElementById("all-tracks-count");
      const listEl = document.getElementById("all-tracks-list");
      if (countEl && listEl) {
        countEl.textContent = `${allTrks.length} ${allTrks.length === 1 ? "track" : "tracks"}`;
        if (!allTrks.length) {
          listEl.style.color = "var(--muted)";
          listEl.textContent = "No tracked targets";
        } else {
          listEl.style.color = "var(--text)";
          listEl.innerHTML = allTrks.map((item, i) => {
            const rank = item.priority_rank || (i + 1);
            const tag = item.is_closest_priority ? " [CLOSEST PRIORITY]" : "";
            const rng = typeof item.range_m === "number" ? `${item.range_m.toFixed(1)} m` : "-- m";
            const lbl = (item.cls_label || "drone").toUpperCase();
            const coast = item.is_coasting ? " · COAST" : "";
            return `<div class="log-row"><span class="mono">#${rank} ID:${item.track_id}</span> ${lbl} @ <b>${rng}</b>${coast}<span style="color: var(--accent); font-weight: 600;">${tag}</span></div>`;
          }).join("");
        }
      }

      updateStandoffBadge(trk);

      const cmd = trk && trk.follower_cmd ? trk.follower_cmd : null;
      updateMavlinkPill(eventsAll, cmd);
      if (cmd) {
        const vx = Number(cmd.vx_mps || 0).toFixed(2);
        const vy = Number(cmd.vy_mps || 0).toFixed(2);
        const vz = Number(cmd.vz_mps || 0).toFixed(2);
        const yaw = Number(cmd.yaw_rate_deg_s || 0).toFixed(1);
        document.getElementById("cmd-mode").textContent = cmd.active ? "ACTIVE CMD" : "HOLD / SAFE";
        document.getElementById("cmd-values").textContent =
          `Forward (vx): ${vx} m/s · Side (vy): ${vy} m/s · Vertical (vz): ${vz} m/s · Yaw: ${yaw}°/s`;
        document.getElementById("cmd-reason").textContent = cmd.reason || "";
      } else {
        document.getElementById("cmd-mode").textContent = "STANDBY";
        document.getElementById("cmd-values").textContent =
          "Forward (vx): 0.00 m/s · Side (vy): 0.00 m/s · Vertical (vz): 0.00 m/s · Yaw: 0.0°/s";
        document.getElementById("cmd-reason").textContent = "No active target track to compute follower command.";
      }

      document.getElementById("hlth-fps").textContent = hlth.fps != null ? `${Number(hlth.fps).toFixed(1)} FPS` : "0.0 FPS";
      document.getElementById("hlth-frame").textContent = hlth.frame_id != null ? `Frame #${hlth.frame_id}` : "Frame #--";
      document.getElementById("hlth-status").textContent = hlth.status || "NOMINAL";
      document.getElementById("hlth-state").textContent = stateCode;
      document.getElementById("hlth-gpu").textContent =
        hlth.gpu_mem_mb != null ? `GPU Mem: ${hlth.gpu_mem_mb} MB` : "Status: " + (hlth.status || "NOMINAL");

      const events = eventsAll.slice(-25).reverse();
      const logContainer = document.getElementById("event-log");
      if (!events.length) {
        logContainer.innerHTML = '<div class="log-row" style="color: var(--muted);">No events recorded yet.</div>';
      } else {
        logContainer.innerHTML = events.map(e => {
          const lvl = (e.level || "INFO").toUpperCase();
          const tStr = formatIstFromEpoch(e.ts);
          const safeMsg = String(e.message || "").replace(/</g, "&lt;").replace(/>/g, "&gt;");
          return `<div class="log-row"><span class="mono" style="color: var(--muted);">[${tStr}]</span> <span class="lvl-${lvl}">${lvl}</span> ${safeMsg}</div>`;
        }).join("");
      }
    }

    let feedPaused = false;
    const pauseBtn = document.getElementById("btn-pause-feed");
    const camImg = document.getElementById("camera-img");
    const feedTag = document.getElementById("feed-overlay-pill");
    pauseBtn.addEventListener("click", () => {
      feedPaused = !feedPaused;
      if (feedPaused) {
        camImg.src = "";
        pauseBtn.textContent = "Resume Feed";
        pauseBtn.className = "btn active";
        feedTag.textContent = "Camera Stream (Paused)";
      } else {
        camImg.src = "/video_feed?t=" + Date.now();
        pauseBtn.textContent = "Pause Feed";
        pauseBtn.className = "btn";
        feedTag.textContent = "Camera Stream";
      }
    });

    const markBtn = document.getElementById("btn-mark-event");
    const feedbackEl = document.getElementById("control-feedback");
    markBtn.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/event", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ level: "INFO", message: "Operator test marker stamped from HUD" })
        });
        if (res.ok) {
          feedbackEl.textContent = "Marker stamped in event log.";
          setTimeout(() => { feedbackEl.textContent = ""; }, 2000);
        }
      } catch (_) {
        feedbackEl.textContent = "Could not reach server.";
      }
    });

    const wsEl = document.getElementById("ws-status");
    function connectWs() {
      const ws = new WebSocket(`ws://${location.host}/ws/telemetry`);
      ws.onopen = () => {
        wsEl.textContent = "Live Telemetry";
        wsEl.className = "pill live";
      };
      ws.onclose = () => {
        wsEl.textContent = "Reconnecting...";
        wsEl.className = "pill offline";
        setTimeout(connectWs, 1500);
      };
      ws.onmessage = (ev) => {
        renderTelemetry(JSON.parse(ev.data));
      };
    }
    connectWs();
  </script>
</body>
</html>
"""


def create_app(ring_buffer: FrameRingBuffer, telemetry: TelemetryState, jpeg_quality: int = 80) -> FastAPI:
    app = FastAPI(title="Drone Tracker & Following Dashboard")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return HUD_HTML

    @app.post("/api/event")
    async def post_event(req: EventNoteRequest) -> JSONResponse:
        telemetry.log_event(req.level.upper(), req.message)
        return JSONResponse({"ok": True})

    def mjpeg_generator():
        while True:
            pkt = ring_buffer.latest()
            if pkt is not None:
                ok, buf = cv2.imencode(".jpg", pkt.image, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                if ok:
                    frame_bytes = buf.tobytes()
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                    )
            time.sleep(0.04)

    @app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        return StreamingResponse(
            mjpeg_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                payload = json.dumps({
                    "status": telemetry.latest_status,
                    "events": telemetry.events[-50:],
                })
                await websocket.send_text(payload)
                await asyncio.sleep(0.2)
        except WebSocketDisconnect:
            pass

    return app


if __name__ == "__main__":
    import argparse
    import uvicorn
    from core.pipeline_runner import CUASPipelineRunner

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Video file path or webcam index")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--fps", type=float, default=20.0)
    args = parser.parse_args()

    telem = TelemetryState()
    telem.log_event("INFO", f"Starting CUASPipelineRunner on source={args.source}")

    runner = CUASPipelineRunner(source=args.source, telemetry=telem, target_fps=args.fps, loop=True)
    runner.start()

    try:
        uvicorn.run(create_app(runner.hud_buffer, telem), host=args.host, port=args.port, log_level="warning")
    finally:
        runner.stop()
