import { useEffect, useRef, useState } from "react";
import "./App.css";

// Fake data for now. Later this will come from Flask over the WebSocket.
function mockFrame(tick) {
  const a = tick / 40;
  return {
    snr: 10,
    waterfall: Array.from({ length: 64 }, (_, i) =>
      Math.random() * 0.35 + (Math.abs(i - 32 - 12 * Math.sin(a)) < 4 ? 0.6 : 0)
    ),
    tracks: [
      { id: "TRK-001", cls: "DJI_Phantom", x: 420 * Math.cos(a), y: 300 * Math.sin(a), score: 84, unknown: false },
      { id: "TRK-002", cls: "UNKNOWN_UAS", x: -620 + ((tick * 4) % 900), y: 310 - ((tick * 2) % 450), score: 76, unknown: true },
    ],
  };
}

const SIZE = 600;
const toPx = (x, y) => [SIZE / 2 + (x * 280) / 800, SIZE / 2 - (y * 280) / 800];

function drawRadar(ctx, tracks, trails) {
  ctx.clearRect(0, 0, SIZE, SIZE);
  ctx.strokeStyle = "#262626";
  ctx.fillStyle = "#666";
  ctx.font = "11px monospace";

  [200, 400, 600, 800].forEach((m) => {
    ctx.beginPath();
    ctx.arc(300, 300, (m * 280) / 800, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.fillText(`${m}m`, 304, 300 - (m * 280) / 800 + 12);
  });
  ctx.beginPath();
  ctx.moveTo(20, 300);
  ctx.lineTo(580, 300);
  ctx.moveTo(300, 20);
  ctx.lineTo(300, 580);
  ctx.stroke();

  tracks.forEach((t) => {
    const color = t.unknown ? "#ffb000" : "#ff4d3d";
    const trail = trails[t.id] || [];
    ctx.strokeStyle = color;
    ctx.beginPath();
    trail.forEach(([px, py], i) => {
      // start a new line if the drone jumped
      const jumped = i > 0 && Math.abs(px - trail[i - 1][0]) > 50;
      if (i === 0 || jumped) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    const [px, py] = toPx(t.x, t.y);
    ctx.fillStyle = color;
    ctx.strokeRect(px - 7, py - 7, 14, 14);
    ctx.fillRect(px - 2, py - 2, 4, 4);
    ctx.fillText(t.id, px + 12, py - 6);
  });
}

function drawWaterfall(canvas, row) {
  const ctx = canvas.getContext("2d");
  ctx.drawImage(canvas, 0, 3); // shift old rows down
  row.forEach((v, i) => {
    ctx.fillStyle = `hsl(0 0% ${Math.min(v, 1) * 90}%)`;
    ctx.fillRect(i * 5, 0, 5, 3);
  });
}

export default function App() {
  const radarRef = useRef(null);
  const fallRef = useRef(null);
  const trails = useRef({});
  const [frame, setFrame] = useState(() => mockFrame(0));

  useEffect(() => {
    let tick = 0;
    const timer = setInterval(() => setFrame(mockFrame(++tick)), 500);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    frame.tracks.forEach((t) => {
      trails.current[t.id] = [...(trails.current[t.id] || []), toPx(t.x, t.y)].slice(-30);
    });
    drawRadar(radarRef.current.getContext("2d"), frame.tracks, trails.current);
    drawWaterfall(fallRef.current, frame.waterfall);
  }, [frame]);

  return (
    <main>
      <header>
        <span>SYS-OP // TEAM BRAVO</span>
        <span>SNR {frame.snr} dB · SIMULATED DATA</span>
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
            {frame.tracks.map((t) => (
              <div className="row" key={t.id}>
                <span>{t.id}</span>
                <span>{t.cls}</span>
                <b className={t.unknown ? "warn" : "crit"}>{t.score}</b>
              </div>
            ))}
          </section>
          <section>
            <h2>003 — RF Waterfall</h2>
            <canvas ref={fallRef} width={320} height={150} />
          </section>
          <section>
            <h2>004 — Alerts</h2>
            <p className="crit">CRITICAL · TRK-001 in restricted zone</p>
            <p className="warn">WARNING · TRK-002 unknown signature</p>
          </section>
        </div>
      </div>
    </main>
  );
}
