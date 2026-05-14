import { useEffect, useRef, useState } from "react";
import { RotateCcw, RotateCw } from "lucide-react";

type Point = [number, number, number];
type Face = { points: Point[]; color: string; line: string };
const radial = (x: number, r: number, t: number): Point => [
  x,
  r * Math.sin(t),
  r * Math.cos(t),
];
const steel = (tone: number, teal = 0) => {
  const v = Math.round(Math.min(1, Math.max(0, tone)) * 135);
  return `rgb(${30 + v - teal},${58 + v + teal},${61 + v + teal / 2})`;
};
function assembly() {
  const faces: Face[] = [];
  function ring(
    x: number,
    x2: number,
    r: number,
    r2: number,
    base: number,
    teal = 0,
    cut = false,
  ) {
    const n = 64;
    for (let i = 0; i < n; i++) {
      const a = (i * 2 * Math.PI) / n,
        b = ((i + 1) * 2 * Math.PI) / n;
      if (cut && Math.sin(a) > -0.55 && Math.cos(a) > -0.35) continue;
      const light =
        0.25 +
        (0.5 * (1 + Math.sin(a - 0.22))) / 2 +
        0.28 * Math.pow(Math.max(0, Math.cos(a - 0.9)), 8);
      faces.push({
        points: [
          radial(x, r, a),
          radial(x2, r2, a),
          radial(x2, r2, b),
          radial(x, r, b),
        ],
        color: steel(base * light, teal),
        line: "rgba(166,219,202,.16)",
      });
    }
  }
  function blades(
    x: number,
    n: number,
    r: number,
    hub: number,
    pitch: number,
    base: number,
  ) {
    for (let i = 0; i < n; i++) {
      const a = (i * 2 * Math.PI) / n;
      const p = [
        radial(x - 2, hub, a),
        radial(x - 2, hub + (r - hub) * 0.6, a + 0.16),
        radial(x, r, a + 0.28),
        radial(x + pitch, r * 0.94, a + 0.47),
        radial(x + pitch, hub + (r - hub) * 0.5, a + 0.38),
        radial(x + pitch * 0.4, hub, a + 0.18),
      ];
      faces.push({
        points: p,
        color: steel(base * (0.46 + (0.46 * (Math.sin(a) + 1)) / 2)),
        line: "rgba(173,231,215,.49)",
      });
    }
  }
  ring(-124, 118, 15, 13, 0.55);
  ring(78, 105, 27, 30, 0.45);
  ring(106, 140, 29, 21, 0.72);
  ring(138, 141, 21, 22, 0.8);
  ring(66, 77, 39, 32, 0.7);
  ring(42, 67, 32, 41, 0.4, 8, true);
  [39, 49, 59, 69, 79, 89].forEach((x, i) => {
    blades(x, 32, 37 - i * 0.8, 14, 6, 0.87);
    ring(x + 1, x + 3, 38 - i * 0.8, 38 - i * 0.8, 1.1, 6, true);
  });
  ring(10, 36, 37, 31, 0.7, 4);
  ring(4, 10, 36, 38, 0.96, 8);
  ring(34, 38, 32, 34, 0.85, 4);
  for (let i = 0; i < 9; i++) {
    const x = -60 + i * 7;
    blades(x, 30, 44 - i * 1.2, 13, 4.7, 0.97);
    ring(x + 2, x + 4, 45 - i * 1.2, 45 - i * 1.2, 0.9, 3, true);
  }
  ring(-83, -57, 49, 46, 0.45, 5, true);
  ring(-85, -81, 50, 50, 0.94, 6, true);
  ring(-99, -59, 65, 48, 0.65, 0, true);
  ring(-110, -99, 67, 65, 0.86, 3, true);
  ring(-119, -109, 67, 67, 0.5, 0, true);
  ring(-112, -111, 1, 62, 0.15);
  ring(-121, -117, 69, 69, 0.95, 4);
  ring(-118, -113, 67, 61, 0.31);
  blades(-115, 26, 62, 15, 11, 0.94);
  ring(-122, -104, 18, 23, 0.8, 4);
  ring(-137, -122, 9, 18, 0.83, 4);
  ring(-143, -137, 1, 9, 0.85, 4);
  return faces;
}
const faces = assembly();
function draw(canvas: HTMLCanvasElement, angle: number) {
  const rect = canvas.getBoundingClientRect();
  const w = rect.width,
    h = rect.height,
    dpr = Math.min(2, window.devicePixelRatio || 1);
  if (w === 0 || h === 0) return;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  const scale = Math.min(w / 375, h / 174) * 0.96;
  const sin = Math.sin(angle),
    cos = Math.cos(angle);
  const project = ([x, y, z]: Point): [number, number, number] => [
    w * 0.51 + (1.16 * x * cos + z * sin) * scale,
    h * 0.44 + (-x * sin * 0.32 - y * 0.947 + z * cos * 0.32) * scale,
    -x * sin * 0.947 + y * 0.32 + z * cos * 0.947,
  ];
  // The projected ground grid shares the assembly's perspective.
  ctx.strokeStyle = "rgba(120,220,187,.075)";
  ctx.lineWidth = 0.65;
  function line(a: Point, b: Point) {
    const p = project(a),
      q = project(b);
    ctx!.beginPath();
    ctx!.moveTo(p[0], p[1]);
    ctx!.lineTo(q[0], q[1]);
    ctx!.stroke();
  }
  for (let i = -240; i < 241; i += 18) {
    line([i, -74, -134], [i, -74, 134]);
    line([-240, -74, i], [240, -74, i]);
  }
  const polys = faces
    .map((face) => {
      const p = face.points.map(project);
      return { p, face, depth: p.reduce((a, v) => a + v[2], 0) / p.length };
    })
    .sort((a, b) => a.depth - b.depth);
  ctx.lineWidth = Math.max(0.42, scale * 0.39);
  ctx.lineJoin = "round";
  for (const { p, face } of polys) {
    ctx.beginPath();
    p.forEach((v, i) => (i ? ctx.lineTo(v[0], v[1]) : ctx.moveTo(v[0], v[1])));
    ctx.closePath();
    ctx.fillStyle = face.color;
    ctx.fill();
    ctx.strokeStyle = face.line;
    ctx.stroke();
  }
  if (w > 350) {
    function callout(p: Point, label: string, dx: number, dy: number) {
      const [x, y] = project(p),
        endX = Math.max(35, Math.min(w - 36, x + dx)),
        endY = Math.max(14, Math.min(h - 14, y + dy));
      ctx!.strokeStyle = "rgba(138,229,201,.65)";
      ctx!.lineWidth = 0.8;
      ctx!.beginPath();
      ctx!.moveTo(x, y);
      ctx!.lineTo(endX, endY);
      ctx!.lineTo(endX + (dx > 0 ? 12 : -12), endY);
      ctx!.stroke();
      ctx!.beginPath();
      ctx!.arc(x, y, 2.6, 0, 2 * Math.PI);
      ctx!.fillStyle = "#83edc8";
      ctx!.fill();
      ctx!.font = "9px ui-monospace, monospace";
      ctx!.textAlign = dx > 0 ? "left" : "right";
      ctx!.fillStyle = "#a9c6bb";
      ctx!.fillText(label, endX + (dx > 0 ? 15 : -15), endY + 3);
    }
    callout([-110, 15, 57], "FAN", -38, -16);
    callout([43, 30, 20], "TURBINE", 18, -22);
  }
}
export function DigitalTwin() {
  const ref = useRef<HTMLCanvasElement>(null),
    drag = useRef<number | null>(null);
  const [angle, setAngle] = useState(0.6);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const paint = () => draw(canvas, angle);
    const observer = new ResizeObserver(paint);
    observer.observe(canvas);
    paint();
    return () => observer.disconnect();
  }, [angle]);
  const turn = (amount: number) =>
    setAngle((a) => Math.max(-0.05, Math.min(1.38, a + amount)));
  return (
    <div className="twin-stage">
      <canvas
        ref={ref}
        role="img"
        aria-label="Interactive cutaway illustration of a turbofan engine"
        onPointerDown={(e) => {
          drag.current = e.clientX;
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerUp={() => {
          drag.current = null;
        }}
        onPointerCancel={() => {
          drag.current = null;
        }}
        onPointerMove={(e) => {
          if (drag.current !== null) {
            turn((e.clientX - drag.current) / 180);
            drag.current = e.clientX;
          }
        }}
      />
      <div className="twin-note">
        <span className="crosshair" /> Assembly schematic
      </div>
      <div className="rotate">
        <button aria-label="Rotate assembly left" onClick={() => turn(-0.2)}>
          <RotateCcw size={13} />
        </button>
        <button aria-label="Rotate assembly right" onClick={() => turn(0.2)}>
          <RotateCw size={13} />
        </button>
      </div>
    </div>
  );
}
