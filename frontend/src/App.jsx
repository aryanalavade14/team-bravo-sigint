import { useEffect, useRef, useState } from "react";
import "./App.css";

// Connect to the page's own address. Vite forwards /ws and /api to Flask (see vite.config.js),
// so the browser never makes a cross-origin connection and no ports are hard-coded here.
const WS_URL = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/airspace-stream`;
const SIZE = 600;
const AREA_M = 1000; // map covers 0..1000 m in x and y. Change if the team agrees another size.
const scale = SIZE / AREA_M;
const toPx = ([x, y]) => [x * scale, SIZE - y * scale];

const STATUS_COLOR = {
  RESTRICTED_BREACH: "#ff4d3d",
  WARNING_PERIMETER: "#ffb000",
  CLEAR: "#bdbdbd",
  SAFE: "#bdbdbd", // Arya's code currently sends SAFE
};
const SEVERITY_CLASS = { CRITICAL: "crit", HIGH: "crit", WARNING: "warn", MEDIUM: "warn", LOW: "dim" };

function drawRadar(ctx, frame, trails) {
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.font = "11px monospace";
  const [ax, ay] = toPx(frame.protected_asset_xy_m);

  // range rings around the protected asset
  ctx.strokeStyle = "#262626";
  ctx.strokeRect(0, 0, SIZE, SIZE);
  [100, 200, 300, 400, 500].forEach((m) => {
    ctx.beginPath();
    ctx.arc(ax, ay, m * scale, 0, 2 * Math.PI);
    ctx.stroke();
  });

  // restricted zone rectangle
  const z = frame.restricted_zone;
  const [zx, zy] = toPx([z.min_x, z.max_y]);
  ctx.strokeStyle = "#ff4d3d";
  ctx.strokeRect(zx, zy, (z.max_x - z.min_x) * scale, (z.max_y - z.min_y) * scale);
  ctx.fillStyle = "rgba(255,77,61,0.06)";
  ctx.fillRect(zx, zy, (z.max_x - z.min_x) * scale, (z.max_y - z.min_y) * scale);

  // warning perimeter (only if the backend sends a radius)
  if (frame.warning_radius_m) {
    ctx.strokeStyle = "#ffb000";
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.arc(ax, ay, frame.warning_radius_m * scale, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // protected asset
  ctx.fillStyle = "#e8e6e1";
  ctx.fillRect(ax - 5, ay - 5, 10, 10);
  ctx.fillText("ASSET", ax + 10, ay + 4);

  // drones
  frame.active_tracks.forEach((t) => {
    const color = STATUS_COLOR[t.zone_status] || "#bdbdbd";

    ctx.strokeStyle = color;
    ctx.beginPath();
    (trails[t.track_id] || []).forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p)));
    ctx.stroke();

    const [rx, ry] = toPx(t.raw_pos_xy_m);
    ctx.fillStyle = "#555";
    ctx.fillRect(rx - 1, ry - 1, 3, 3); // raw (noisy) position

    const [px, py] = toPx(t.kalman_pos_xy_m);
    ctx.strokeRect(px - 7, py - 7, 14, 14);
    ctx.fillStyle = color;
    ctx.fillRect(px - 2, py - 2, 4, 4);
    ctx.fillText(t.is_ood_unknown ? `${t.track_id} UNKNOWN` : t.track_id, px + 12, py - 6);
  });
}

function drawWaterfall(canvas, row) {
  const ctx = canvas.getContext("2d");
  ctx.drawImage(canvas, 0, 3); // shift old rows down
  const w = canvas.width / row.length;
  row.forEach((db, i) => {
    const v = Math.min(Math.max((db + 80) / 45, 0), 1); // -80..-35 dB -> 0..1
    ctx.fillStyle = `hsl(0 0% ${v * 90}%)`;
    ctx.fillRect(i * w, 0, w + 1, 3);
  });
}

export default function App() {
  const radarRef = useRef(null);
  const fallRef = useRef(null);
  const trails = useRef({});
  const [frame, setFrame] = useState(null);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let ws;
    let retry;
    const connect = () => {
      ws = new WebSocket(WS_URL);
      ws.onopen = () => setConnected(true);
      ws.onmessage = (e) => setFrame(JSON.parse(e.data));
      ws.onclose = () => {
        setConnected(false);
        retry = setTimeout(connect, 2000); // try again
      };
    };
    connect();
    return () => {
      clearTimeout(retry);
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    };
  }, []);

  useEffect(() => {
    if (!frame) return;
    frame.active_tracks.forEach((t) => {
      const list = trails.current[t.track_id] || [];
      trails.current[t.track_id] = [...list, toPx(t.kalman_pos_xy_m)].slice(-40);
    });
    drawRadar(radarRef.current.getContext("2d"), frame, trails.current);
    drawWaterfall(fallRef.current, frame.waterfall_row_db);
  }, [frame]);

  return (
    <main>
      <header>
        <span>SYS-OP // TEAM BRAVO · {frame ? frame.scenario_id : "NO SCENARIO"}</span>
        <span>
          SNR {frame ? frame.estimated_snr_db : "--"} dB ·{" "}
          <b className={connected ? "ok" : "crit"}>{connected ? "CONNECTED" : "DISCONNECTED"}</b>
        </span>
      </header>
      <h1>SIGINT</h1>

      <div className="grid">
        <section>
          <h2>001 — Tactical Radar</h2>
          <canvas ref={radarRef} width={SIZE} height={SIZE} />
        </section>

        <div>
          <section>
            <h2>002 — Active Tracks</h2>
            {!frame && <p className="dim">Waiting for data...</p>}
            {frame && frame.active_tracks.map((t) => (
              <div className="track" key={t.track_id}>
                <div className="row">
                  <span>{t.track_id} {t.is_ood_unknown && <span className="badge">UNKNOWN</span>}</span>
                  <b style={{ color: STATUS_COLOR[t.zone_status] }}>{Math.round(t.threat_score)}</b>
                </div>
                <div className="dim">
                  {t.drone_class} · {t.flight_mode} · {t.zone_status}
                </div>
                <div className="dim">
                  {t.direction} · RF {t.rf_confidence == null ? "n/a" : t.rf_confidence} ·
                  acoustic {t.acoustic_confirmed ? "confirmed" : "no data"}
                </div>
              </div>
            ))}
          </section>

          <section>
            <h2>003 — RF Waterfall</h2>
            <canvas ref={fallRef} width={320} height={150} />
          </section>

          <section>
            <h2>004 — Alerts</h2>
            {frame && frame.alerts.length === 0 && <p className="dim">No active alerts</p>}
            {frame && frame.alerts.map((a) => (
              <p key={a.alert_id} className={SEVERITY_CLASS[a.severity] || "dim"}>
                {a.severity} · {a.track_id} · {a.message}
              </p>
            ))}
          </section>
        </div>
      </div>
    </main>
  );
}