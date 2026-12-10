import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { H3, Tabs } from './ui';

type Mode = 'mobius' | 'cone5' | 'pocket' | 'euclidean';

const MODES: ReadonlyArray<{ id: Mode; label: string; caption: string }> = [
  {
    id: 'mobius',
    label: 'Mirror portal',
    caption:
      'A portal with flip = true mirrors left and right. Drag the player across the seam: its handedness flips, and so do the rays and bolts that cross.',
  },
  {
    id: 'cone5',
    label: 'Five-fold cone',
    caption:
      'Five quadrants stitched around one corner, so a full turn around the pillar is 450 degrees instead of 360. cone_room builds 5 or 6 sheets; cone_room_sheets any count from 3 to 8.',
  },
  {
    id: 'pocket',
    label: 'Pocket room',
    caption: 'A one-cell doorway that opens into a larger hall: bigger on the inside. The stock pocket_kiosk builds a 5x3 hall.',
  },
  {
    id: 'euclidean',
    label: 'Euclidean',
    caption:
      'Ordinary space. EuclideanEmbedding gives global (X, Y, Z) coordinates in metres, and validation checks that every cell fits.',
  },
];

const W = 560;
const H = 350;
const ACCENT = '108, 198, 232';
const FG = '236, 236, 238';

type Bolt = { x: number; y: number; vx: number; vy: number; life: number; mirrored: boolean; trail: Array<{ x: number; y: number }> };
type Crate = { x: number; y: number; vx: number; vy: number; r: number };

const freshSim = () => ({
  px: 155,
  py: 185,
  yaw: 0.08,
  mirrored: false,
  dragging: false,
  bolts: [] as Bolt[],
  crates: [
    { x: 355, y: 125, vx: 0, vy: 0, r: 15 },
    { x: 385, y: 235, vx: 0, vy: 0, r: 15 },
  ] as Crate[],
});

/** A 2D illustration of the portal kinds the engine supports. Drag the player, click to fire. It only animates
 *  while something is moving, and never on its own. */
export function PortalLab() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mode, setMode] = useState<Mode>('mobius');
  const [status, setStatus] = useState('Handedness: normal');
  const sim = useRef(freshSim());
  const modeRef = useRef<Mode>(mode);
  const rafRef = useRef(0);
  const lastRef = useRef(0);

  const statusFor = (m: Mode, s: ReturnType<typeof freshSim>) =>
    m === 'mobius'
      ? `Handedness: ${s.mirrored ? 'mirrored' : 'normal'}`
      : m === 'pocket'
        ? s.px > 245
          ? 'Inside the pocket hall'
          : 'Outside the pocket'
        : m === 'cone5'
          ? '5 quadrants around one corner'
          : 'Flat space';

  const draw = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    const dpr = canvas.width / W;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const s = sim.current;
    const m = modeRef.current;
    const cx = W / 2;
    const cy = H / 2;

    ctx.fillStyle = '#15171a';
    ctx.fillRect(0, 0, W, H);

    ctx.fillStyle = 'rgba(255,255,255,0.07)';
    for (let gx = 32; gx < W - 20; gx += 36) for (let gy = 32; gy < H - 20; gy += 36) ctx.fillRect(gx, gy, 1.5, 1.5);

    ctx.lineWidth = 1.5;
    if (m === 'mobius') {
      ctx.strokeStyle = `rgba(${FG}, 0.55)`;
      ctx.setLineDash([6, 6]);
      ctx.beginPath();
      ctx.moveTo(cx, 20);
      ctx.lineTo(cx, H - 20);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = `rgba(${FG}, 0.55)`;
      ctx.font = '12px Inter, sans-serif';
      ctx.fillText('mirror seam', cx + 8, 34);
    } else if (m === 'cone5') {
      ctx.strokeStyle = 'rgba(255,255,255,0.14)';
      ctx.lineWidth = 1;
      for (let k = 0; k < 5; k++) {
        const a = (k * Math.PI * 2) / 5 - Math.PI / 2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(a) * 280, cy + Math.sin(a) * 280);
        ctx.stroke();
      }
      ctx.fillStyle = '#0c0d0f';
      ctx.strokeStyle = `rgba(${FG}, 0.6)`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, 22, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (m === 'pocket') {
      ctx.strokeStyle = `rgba(${FG}, 0.35)`;
      ctx.strokeRect(72, cy - 38, 76, 76);
      ctx.strokeRect(245, 42, W - 285, H - 84);
      ctx.strokeStyle = `rgba(${ACCENT}, 0.9)`;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(148, cy - 16);
      ctx.lineTo(148, cy + 16);
      ctx.moveTo(245, cy - 16);
      ctx.lineTo(245, cy + 16);
      ctx.stroke();
      ctx.setLineDash([3, 5]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(148, cy);
      ctx.lineTo(245, cy);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Visibility fan: the rays the player sees along.
    for (let i = 0; i < 24; i++) {
      const frac = i / 23 - 0.5;
      const a = s.yaw + frac * 1.05 * (s.mirrored ? -1 : 1);
      const dx = Math.cos(a);
      const dy = Math.sin(a);
      let len = 220;
      if (dx > 0.001) len = Math.min(len, (W - 24 - s.px) / dx);
      if (dx < -0.001) len = Math.min(len, (24 - s.px) / dx);
      if (dy > 0.001) len = Math.min(len, (H - 24 - s.py) / dy);
      if (dy < -0.001) len = Math.min(len, (24 - s.py) / dy);
      const ex = s.px + dx * len;
      const ey = s.py + dy * len;
      ctx.lineWidth = 1;
      if (m === 'mobius' && ((s.px < cx && ex > cx) || (s.px > cx && ex < cx))) {
        const t = (cx - s.px) / dx;
        const sy = s.py + dy * t;
        const rem = Math.max(0, len - t);
        ctx.strokeStyle = `rgba(${ACCENT}, 0.22)`;
        ctx.beginPath();
        ctx.moveTo(s.px, s.py);
        ctx.lineTo(cx, sy);
        ctx.stroke();
        ctx.strokeStyle = `rgba(${FG}, 0.22)`;
        ctx.beginPath();
        ctx.moveTo(cx, sy);
        ctx.lineTo(cx + dx * rem, sy - dy * rem);
        ctx.stroke();
      } else {
        ctx.strokeStyle = s.mirrored ? `rgba(${FG}, 0.22)` : `rgba(${ACCENT}, 0.22)`;
        ctx.beginPath();
        ctx.moveTo(s.px, s.py);
        ctx.lineTo(ex, ey);
        ctx.stroke();
      }
    }

    for (const c of s.crates) {
      ctx.fillStyle = 'rgba(255,255,255,0.05)';
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.lineWidth = 1.5;
      ctx.fillRect(c.x - c.r, c.y - c.r, c.r * 2, c.r * 2);
      ctx.strokeRect(c.x - c.r, c.y - c.r, c.r * 2, c.r * 2);
    }

    for (const b of s.bolts) {
      if (b.trail.length > 1) {
        ctx.strokeStyle = b.mirrored ? `rgba(${FG}, 0.8)` : `rgba(${ACCENT}, 0.9)`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(b.trail[0].x, b.trail[0].y);
        for (const pt of b.trail) ctx.lineTo(pt.x, pt.y);
        ctx.stroke();
      }
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(b.x, b.y, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // The player: accent when normal, white when mirrored, with a facing tick.
    ctx.fillStyle = s.mirrored ? `rgb(${FG})` : `rgb(${ACCENT})`;
    ctx.beginPath();
    ctx.arc(s.px, s.py, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#0c0d0f';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(s.px, s.py);
    ctx.lineTo(s.px + Math.cos(s.yaw) * 9, s.py + Math.sin(s.yaw) * 9);
    ctx.stroke();
  };

  /** Advances the simulation; returns whether anything is still moving. */
  const step = (dt: number) => {
    const s = sim.current;
    const m = modeRef.current;
    const cx = W / 2;
    let moving = s.bolts.length > 0;
    for (const c of s.crates) {
      c.x += c.vx * dt;
      c.y += c.vy * dt;
      c.vx *= Math.pow(0.16, dt);
      c.vy *= Math.pow(0.16, dt);
      if (c.x < 28 + c.r) { c.x = 28 + c.r; c.vx = Math.abs(c.vx) * 0.7; }
      if (c.x > W - 28 - c.r) { c.x = W - 28 - c.r; c.vx = -Math.abs(c.vx) * 0.7; }
      if (c.y < 28 + c.r) { c.y = 28 + c.r; c.vy = Math.abs(c.vy) * 0.7; }
      if (c.y > H - 28 - c.r) { c.y = H - 28 - c.r; c.vy = -Math.abs(c.vy) * 0.7; }
      const pdx = c.x - s.px;
      const pdy = c.y - s.py;
      const pd = Math.hypot(pdx, pdy) || 1;
      if (pd < c.r + 12) {
        c.x += (pdx / pd) * (c.r + 12 - pd);
        c.y += (pdy / pd) * (c.r + 12 - pd);
        c.vx += (pdx / pd) * 85;
        c.vy += (pdy / pd) * 85;
      }
      if (Math.hypot(c.vx, c.vy) > 2) moving = true;
      else { c.vx = 0; c.vy = 0; }
    }
    for (const b of s.bolts) {
      b.trail.push({ x: b.x, y: b.y });
      if (b.trail.length > 18) b.trail.shift();
      const prevX = b.x;
      b.x += b.vx * dt;
      b.y += b.vy * dt;
      b.life -= dt;
      if (m === 'mobius' && ((prevX < cx && b.x >= cx) || (prevX > cx && b.x <= cx))) {
        b.vy = -b.vy;
        b.mirrored = !b.mirrored;
      }
      if (b.x < 24 || b.x > W - 24) { b.vx = -b.vx; b.x = Math.max(24, Math.min(W - 24, b.x)); }
      if (b.y < 24 || b.y > H - 24) { b.vy = -b.vy; b.y = Math.max(24, Math.min(H - 24, b.y)); }
      for (const c of s.crates) {
        if (Math.hypot(c.x - b.x, c.y - b.y) < c.r + 5) {
          c.vx += b.vx * 0.65;
          c.vy += b.vy * 0.65;
          b.life = 0;
        }
      }
    }
    s.bolts = s.bolts.filter((b) => b.life > 0);
    return moving || s.dragging;
  };

  const kick = () => {
    if (rafRef.current) return;
    lastRef.current = performance.now();
    const loop = (now: number) => {
      const dt = Math.min((now - lastRef.current) / 1000, 0.05);
      lastRef.current = now;
      const moving = step(dt);
      draw();
      rafRef.current = moving ? requestAnimationFrame(loop) : 0;
    };
    rafRef.current = requestAnimationFrame(loop);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    // Size the backing store to the displayed size so the drawing stays sharp at any width.
    const fit = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
      if (canvas.width !== w) {
        canvas.width = w;
        canvas.height = Math.round((w * H) / W);
      }
      draw();
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(canvas);
    return () => {
      ro.disconnect();
      cancelAnimationFrame(rafRef.current);
    };
  }, []);

  const choose = (next: Mode) => {
    modeRef.current = next;
    setMode(next);
    sim.current = freshSim();
    setStatus(statusFor(next, sim.current));
    draw();
  };

  const toCanvas = (e: PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * W, y: ((e.clientY - r.top) / r.height) * H };
  };

  const fire = (ang: number) => {
    const s = sim.current;
    s.yaw = ang;
    s.bolts.push({ x: s.px + Math.cos(ang) * 16, y: s.py + Math.sin(ang) * 16, vx: Math.cos(ang) * 270, vy: Math.sin(ang) * 270, life: 2.6, mirrored: s.mirrored, trail: [] });
    kick();
  };

  const moveTo = (x: number, y: number) => {
    const s = sim.current;
    const prevX = s.px;
    s.px = Math.max(32, Math.min(W - 32, x));
    s.py = Math.max(32, Math.min(H - 32, y));
    if (modeRef.current === 'mobius' && ((prevX < W / 2 && s.px >= W / 2) || (prevX > W / 2 && s.px <= W / 2))) {
      s.mirrored = !s.mirrored;
    }
    setStatus(statusFor(modeRef.current, s));
    kick();
  };

  /** Keyboard: arrow keys move the player (and turn it), Space or Enter fires where it faces. */
  const onKey = (e: KeyboardEvent<HTMLCanvasElement>) => {
    const s = sim.current;
    const d: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (d[e.key]) {
      e.preventDefault();
      const [dx, dy] = d[e.key];
      s.yaw = Math.atan2(dy, dx);
      moveTo(s.px + dx * 14, s.py + dy * 14);
    } else if (e.key === ' ' || e.key === 'Enter') {
      e.preventDefault();
      fire(s.yaw);
    }
  };

  const active = MODES.find((m) => m.id === mode)!;

  return (
    <div>
      <Tabs label="Portal kind" items={MODES} value={mode} onChange={choose} />
      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] lg:gap-12">
      <div className="overflow-hidden rounded-ui border border-line bg-surface">
        <canvas
          ref={canvasRef}
          width={W}
          height={H}
          tabIndex={0}
          role="application"
          aria-label={`Portal illustration: ${active.label}. Arrow keys move the player, Space fires.`}
          onKeyDown={onKey}
          onPointerDown={(e) => {
            const { x, y } = toCanvas(e);
            const s = sim.current;
            if (Math.hypot(x - s.px, y - s.py) < 32) {
              s.dragging = true;
              e.currentTarget.setPointerCapture(e.pointerId);
              kick();
            } else {
              fire(Math.atan2(y - s.py, x - s.px));
            }
          }}
          onPointerMove={(e) => {
            const { x, y } = toCanvas(e);
            const s = sim.current;
            if (s.dragging) {
              moveTo(x, y);
            } else if (e.pointerType === 'mouse') {
              s.yaw = Math.atan2(y - s.py, x - s.px);
              draw();
            }
          }}
          onPointerUp={() => { sim.current.dragging = false; }}
          onPointerCancel={() => { sim.current.dragging = false; }}
          className="block h-auto w-full cursor-crosshair touch-none focus-visible:outline-offset-[-3px]"
        />
        <div className="flex flex-col gap-1 border-t border-line px-4 py-3 text-caption text-muted sm:flex-row sm:justify-between">
          <span>Drag the dot to move, click elsewhere to fire. Keyboard: arrows and Space.</span>
          <span className="shrink-0 text-fg" aria-live="polite">{status}</span>
        </div>
      </div>
      <div>
        <H3>{active.label}</H3>
        <p className="mt-3 text-small text-muted">{active.caption}</p>
        <p className="mt-6 border-t border-line pt-6 text-caption text-muted">
          A 2D sketch of the idea; the engine traces these spaces in 3D. Portals sit on vertical walls at floor level,
          so there are no floor or ceiling portals.
        </p>
      </div>
      </div>
    </div>
  );
}
