import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';

type Mode = 'mobius' | 'cone5' | 'pocket' | 'euclidean';

/* Tab labels are a verb and an object (tabs-tour); each panel says what the engine builds, from AGENTS.md. */
const MODES: ReadonlyArray<{ id: Mode; label: string; caption: string }> = [
  {
    id: 'mobius',
    label: 'Mirror the player',
    caption:
      'A portal with flip = true mirrors left and right. Drag the player across the seam: its handedness flips, and so do the rays and bolts that cross.',
  },
  {
    id: 'cone5',
    label: 'Turn 450 degrees',
    caption:
      'Five quadrants stitched around one corner, so a full turn around the pillar is 450 degrees. cone_room builds 5 or 6 sheets; cone_room_sheets any count from 3 to 8.',
  },
  {
    id: 'pocket',
    label: 'Enter a pocket room',
    caption: 'A one-cell doorway that opens into a larger hall, bigger on the inside. The stock pocket_kiosk builds a 5x3 hall.',
  },
  {
    id: 'euclidean',
    label: 'Walk flat space',
    caption:
      'Ordinary space. EuclideanEmbedding gives global (X, Y, Z) coordinates in metres, and validation checks that every cell fits.',
  },
];

const W = 560;
const H = 560;
/* The page's ink and accent (the palette's --p-ink and --p-accent), drawn on the white UI surface. */
const ACCENT = '31, 45, 230';
const FG = '11, 12, 14';
const SURFACE = '#ffffff';

type Bolt = { x: number; y: number; vx: number; vy: number; life: number; mirrored: boolean; trail: Array<{ x: number; y: number }> };
type Crate = { x: number; y: number; vx: number; vy: number; r: number };

const freshSim = () => ({
  px: 155,
  py: 280,
  yaw: 0.08,
  mirrored: false,
  dragging: false,
  bolts: [] as Bolt[],
  crates: [
    { x: 355, y: 215, vx: 0, vy: 0, r: 15 },
    { x: 385, y: 345, vx: 0, vy: 0, r: 15 },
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

    ctx.fillStyle = SURFACE;
    ctx.fillRect(0, 0, W, H);

    ctx.fillStyle = `rgba(${FG}, 0.12)`;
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
      ctx.font = '13px Outfit, sans-serif';
      ctx.fillText('mirror seam', cx + 8, 34);
    } else if (m === 'cone5') {
      ctx.strokeStyle = `rgba(${FG}, 0.16)`;
      ctx.lineWidth = 1;
      for (let k = 0; k < 5; k++) {
        const a = (k * Math.PI * 2) / 5 - Math.PI / 2;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(a) * 280, cy + Math.sin(a) * 280);
        ctx.stroke();
      }
      ctx.fillStyle = SURFACE;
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
        // rays in ink: solid on the player's side, dashed once they cross the seam (mirrored); a pale tint of the
        // cobalt accent would read lavender, so the accent stays on the player and the bolts at full strength
        ctx.strokeStyle = `rgba(${FG}, 0.24)`;
        ctx.setLineDash(s.mirrored ? [4, 4] : []);
        ctx.beginPath();
        ctx.moveTo(s.px, s.py);
        ctx.lineTo(cx, sy);
        ctx.stroke();
        ctx.setLineDash(s.mirrored ? [] : [4, 4]);
        ctx.beginPath();
        ctx.moveTo(cx, sy);
        ctx.lineTo(cx + dx * rem, sy - dy * rem);
        ctx.stroke();
        ctx.setLineDash([]);
      } else {
        ctx.strokeStyle = `rgba(${FG}, 0.24)`;
        ctx.setLineDash(s.mirrored ? [4, 4] : []);
        ctx.beginPath();
        ctx.moveTo(s.px, s.py);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    for (const c of s.crates) {
      ctx.fillStyle = `rgba(${FG}, 0.04)`;
      ctx.strokeStyle = `rgba(${FG}, 0.55)`;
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
      ctx.fillStyle = `rgb(${FG})`;
      ctx.beginPath();
      ctx.arc(b.x, b.y, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // The player: accent when normal, ink when mirrored, with a facing tick.
    ctx.fillStyle = s.mirrored ? `rgb(${FG})` : `rgb(${ACCENT})`;
    ctx.beginPath();
    ctx.arc(s.px, s.py, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = SURFACE;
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

  /* Tabs: system.js shows each tab's own panel (aria-controls) and moves the focus with the arrow keys;
     React follows the same keys so the plan's mode changes with them. Panels keep their first `hidden`
     value in the markup, so React never fights system.js over it. */
  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
    if (d) choose(MODES[(i + d + MODES.length) % MODES.length].id);
  };

  return (
    <div className="grid grid--top fill portals">
      <div className="span-5 portals__text">
        <div className="section-head">
          <h2 id="portals-h">The engine's portals glue any wall to any other</h2>
          <p>
            Rays, players, NPCs and projectiles follow. Mirror portals, cone singularities, pocket rooms, endless ramps and
            hyperbolic halls are built this way.
          </p>
        </div>
        <div className="tabs" role="tablist" aria-label="Portal kind">
          {MODES.map((m, i) => (
            <button
              key={m.id}
              id={`portal-tab-${m.id}`}
              className="tab"
              type="button"
              role="tab"
              aria-selected={m.id === mode}
              aria-controls={`portal-panel-${m.id}`}
              tabIndex={m.id === mode ? 0 : -1}
              onClick={() => choose(m.id)}
              onKeyDown={(e) => onTabKey(e, i)}
            >
              {m.label}
            </button>
          ))}
        </div>
        {MODES.map((m, i) => (
          <div key={m.id} id={`portal-panel-${m.id}`} className="portals__panel" role="tabpanel" aria-labelledby={`portal-tab-${m.id}`} hidden={i !== 0}>
            <p>{m.caption}</p>
          </div>
        ))}
        <p className="portals__hint">Drag the dot across the 2D plan to move it, or click elsewhere to fire. Keyboard: arrow keys and Space.</p>
      </div>
      <figure className="span-6 start-7 ui ui-panel portal-win">
        <div className="code-win__bar">
          <span className="ui-dots" aria-hidden="true"><i></i><i></i><i></i></span>
          <span className="code-win__title">Portal plan</span>
          <span className="code-win__sp"></span>
          <span className="code-win__meta" aria-live="polite">{status}</span>
        </div>
        <canvas
          ref={canvasRef}
          width={W}
          height={H}
          tabIndex={0}
          role="application"
          aria-label={`2D portal plan: ${active.label.toLowerCase()}. Arrow keys move the player, Space fires.`}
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
          className="portal-win__canvas"
        />
      </figure>
    </div>
  );
}
