import React, { useEffect, useRef, useState } from 'react';
import { Flame, RotateCcw } from 'lucide-react';

type Mode = 'mobius' | 'cone5' | 'tardis' | 'euclidean';

interface Props {
  onTriggerSfx: (slug: string) => void;
}

const MODES: Array<{ id: Mode; label: string; caption: string }> = [
  { id: 'mobius', label: 'Möbius Mirror', caption: 'Cross the center seam to invert chirality & ray handedness.' },
  { id: 'cone5', label: '5-Fold Cone', caption: '450° curvature around the central pillar — 5 right turns per loop.' },
  { id: 'tardis', label: 'TARDIS Pocket', caption: 'A 1×1 exterior doorway opening into an expanded 5×5 hall.' },
  { id: 'euclidean', label: 'Euclidean R³', caption: 'Strict bijective meter coordinates with rigid-body bounces.' },
];

export const MinimalPortalLab: React.FC<Props> = ({ onTriggerSfx }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mode, setMode] = useState<Mode>('mobius');
  const [badge, setBadge] = useState('Standard Chirality (+1)');

  const simRef = useRef({
    px: 155,
    py: 185,
    yaw: 0.08,
    mirrored: false,
    dragging: false,
    bolts: [] as Array<{ x: number; y: number; vx: number; vy: number; life: number; mirrored: boolean; trail: Array<{ x: number; y: number }> }>,
    crates: [
      { x: 355, y: 125, vx: 0, vy: 0, r: 15 },
      { x: 385, y: 235, vx: 0, vy: 0, r: 15 },
    ],
    waves: [] as Array<{ x: number; y: number; r: number; a: number }>,
  });

  const reset = (next: Mode) => {
    setMode(next);
    setBadge(
      next === 'mobius'
        ? 'Standard Chirality (+1)'
        : next === 'cone5'
          ? '5-Fold Cone · 450°'
          : next === 'tardis'
            ? 'Exterior 1×1 Chart'
            : 'Strict Euclidean R³'
    );
    simRef.current = {
      px: 155,
      py: 185,
      yaw: 0.08,
      mirrored: false,
      dragging: false,
      bolts: [],
      crates: [
        { x: 355, y: 125, vx: 0, vy: 0, r: 15 },
        { x: 385, y: 235, vx: 0, vy: 0, r: 15 },
      ],
      waves: [],
    };
  };

  const fire = (tx: number, ty: number) => {
    const s = simRef.current;
    const ang = Math.atan2(ty - s.py, tx - s.px);
    s.yaw = ang;
    s.bolts.push({
      x: s.px + Math.cos(ang) * 16,
      y: s.py + Math.sin(ang) * 16,
      vx: Math.cos(ang) * 270,
      vy: Math.sin(ang) * 270,
      life: 2.6,
      mirrored: s.mirrored,
      trail: [],
    });
    onTriggerSfx('laser_turret_pulse');
  };

  const shockwave = () => {
    const s = simRef.current;
    const cx = 345;
    const cy = 185;
    s.waves.push({ x: cx, y: cy, r: 6, a: 0.95 });
    for (const c of s.crates) {
      const dx = c.x - cx;
      const dy = c.y - cy;
      const d = Math.hypot(dx, dy) || 1;
      const f = Math.max(0, 1 - d / 230) * 320;
      c.vx += (dx / d) * f;
      c.vy += (dy / d) * f;
    }
    onTriggerSfx('explosion_thud');
  };

  useEffect(() => {
    let raf = 0;
    let last = performance.now();

    const loop = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (canvas && ctx) {
        const W = canvas.width;
        const H = canvas.height;
        const cx = W * 0.5;
        const cy = H * 0.5;
        const s = simRef.current;

        // Physics step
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
        }

        for (const b of s.bolts) {
          b.trail.push({ x: b.x, y: b.y });
          if (b.trail.length > 18) b.trail.shift();
          const prevX = b.x;
          b.x += b.vx * dt;
          b.y += b.vy * dt;
          b.life -= dt;
          if (mode === 'mobius' && ((prevX < cx && b.x >= cx) || (prevX > cx && b.x <= cx))) {
            b.vy = -b.vy;
            b.mirrored = !b.mirrored;
            onTriggerSfx('mirror_chirality_flip');
          }
          if (b.x < 24 || b.x > W - 24) { b.vx = -b.vx; b.x = Math.max(24, Math.min(W - 24, b.x)); }
          if (b.y < 24 || b.y > H - 24) { b.vy = -b.vy; b.y = Math.max(24, Math.min(H - 24, b.y)); }
          for (const c of s.crates) {
            if (Math.hypot(c.x - b.x, c.y - b.y) < c.r + 5) {
              c.vx += b.vx * 0.65;
              c.vy += b.vy * 0.65;
              s.waves.push({ x: b.x, y: b.y, r: 4, a: 0.8 });
              b.life = 0;
            }
          }
        }
        s.bolts = s.bolts.filter((b) => b.life > 0);
        for (const w of s.waves) {
          w.r += (140 - w.r) * Math.min(1, dt * 7);
          w.a -= dt * 1.8;
        }
        s.waves = s.waves.filter((w) => w.a > 0.02);

        // Render clean minimalist canvas
        ctx.fillStyle = '#04070d';
        ctx.fillRect(0, 0, W, H);

        // Subtle dot grid
        ctx.fillStyle = 'rgba(255, 255, 255, 0.08)';
        for (let gx = 32; gx < W - 20; gx += 36) {
          for (let gy = 32; gy < H - 20; gy += 36) {
            ctx.fillRect(gx, gy, 1.5, 1.5);
          }
        }

        // Topology structure
        if (mode === 'mobius') {
          const g = ctx.createLinearGradient(cx, 20, cx, H - 20);
          g.addColorStop(0, 'rgba(56,189,248,0.15)');
          g.addColorStop(0.5, 'rgba(168,85,247,0.95)');
          g.addColorStop(1, 'rgba(56,189,248,0.15)');
          ctx.strokeStyle = g;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(cx, 20);
          ctx.lineTo(cx, H - 20);
          ctx.stroke();
        } else if (mode === 'cone5') {
          for (let k = 0; k < 5; k++) {
            const a = (k * Math.PI * 2) / 5 - Math.PI / 2;
            ctx.strokeStyle = 'rgba(255,255,255,0.12)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(cx + Math.cos(a) * 280, cy + Math.sin(a) * 280);
            ctx.stroke();
          }
          ctx.fillStyle = '#090e1a';
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, cy, 24, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        } else if (mode === 'tardis') {
          ctx.strokeStyle = 'rgba(255,255,255,0.22)';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(72, cy - 38, 76, 76);
          ctx.fillStyle = 'rgba(56,189,248,0.05)';
          ctx.fillRect(245, 42, W - 285, H - 84);
          ctx.strokeStyle = 'rgba(56,189,248,0.45)';
          ctx.strokeRect(245, 42, W - 285, H - 84);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(148, cy - 16);
          ctx.lineTo(148, cy + 16);
          ctx.moveTo(245, cy - 16);
          ctx.lineTo(245, cy + 16);
          ctx.stroke();
        }

        // Smooth 24-ray visibility fan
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

          if (mode === 'mobius' && ((s.px < cx && ex > cx) || (s.px > cx && ex < cx))) {
            const t = (cx - s.px) / dx;
            const sy = s.py + dy * t;
            const rem = Math.max(0, len - t);
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.2)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(s.px, s.py);
            ctx.lineTo(cx, sy);
            ctx.stroke();

            ctx.strokeStyle = 'rgba(192, 132, 252, 0.34)';
            ctx.beginPath();
            ctx.moveTo(cx, sy);
            ctx.lineTo(cx + dx * rem, sy - dy * rem);
            ctx.stroke();
          } else {
            ctx.strokeStyle = s.mirrored ? 'rgba(192,132,252,0.22)' : 'rgba(56,189,248,0.18)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(s.px, s.py);
            ctx.lineTo(ex, ey);
            ctx.stroke();
          }
        }

        // Shockwaves
        for (const w of s.waves) {
          ctx.strokeStyle = `rgba(56, 189, 248, ${w.a})`;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(w.x, w.y, w.r, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Crates
        for (const c of s.crates) {
          ctx.fillStyle = 'rgba(255, 255, 255, 0.06)';
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
          ctx.lineWidth = 1.5;
          ctx.fillRect(c.x - c.r, c.y - c.r, c.r * 2, c.r * 2);
          ctx.strokeRect(c.x - c.r, c.y - c.r, c.r * 2, c.r * 2);
        }

        // Plasma bolts
        for (const b of s.bolts) {
          if (b.trail.length > 1) {
            ctx.strokeStyle = b.mirrored ? 'rgba(192,132,252,0.85)' : 'rgba(56,189,248,0.85)';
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

        // Player dot + chirality vector
        ctx.fillStyle = s.mirrored ? '#c084fc' : '#38bdf8';
        ctx.beginPath();
        ctx.arc(s.px, s.py, 9, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [mode, onTriggerSfx]);

  const activeMeta = MODES.find((m) => m.id === mode)!;

  return (
    <div className="surface-card rounded-3xl overflow-hidden">
      <div className="px-5 py-3.5 border-b border-white/[0.06] flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1.5">
          {MODES.map((m) => (
            <button
              key={m.id}
              onClick={() => reset(m.id)}
              className={`px-3 py-1 rounded-full text-xs transition cursor-pointer ${
                mode === m.id
                  ? 'bg-white text-slate-950 font-semibold'
                  : 'text-slate-400 hover:text-white bg-white/[0.03]'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={shockwave}
            className="flex items-center gap-1 px-2.5 py-1 rounded-full bg-white/[0.05] hover:bg-white/[0.12] text-xs text-slate-200 cursor-pointer transition"
          >
            <Flame className="w-3 h-3 text-sky-300" />
            Shockwave
          </button>
          <button
            onClick={() => reset(mode)}
            className="p-1.5 rounded-full bg-white/[0.04] hover:bg-white/[0.1] text-slate-400 hover:text-white cursor-pointer transition"
            title="Reset"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="relative">
        <canvas
          ref={canvasRef}
          width={560}
          height={350}
          onPointerDown={(e) => {
            const c = canvasRef.current;
            if (!c) return;
            const r = c.getBoundingClientRect();
            const x = ((e.clientX - r.left) / r.width) * c.width;
            const y = ((e.clientY - r.top) / r.height) * c.height;
            if (Math.hypot(x - simRef.current.px, y - simRef.current.py) < 32) {
              simRef.current.dragging = true;
            } else {
              fire(x, y);
            }
          }}
          onPointerMove={(e) => {
            const c = canvasRef.current;
            if (!c) return;
            const r = c.getBoundingClientRect();
            const x = ((e.clientX - r.left) / r.width) * c.width;
            const y = ((e.clientY - r.top) / r.height) * c.height;
            const s = simRef.current;
            if (s.dragging) {
              const prevX = s.px;
              s.px = Math.max(32, Math.min(c.width - 32, x));
              s.py = Math.max(32, Math.min(c.height - 32, y));
              if (mode === 'mobius' && ((prevX < c.width * 0.5 && s.px >= c.width * 0.5) || (prevX > c.width * 0.5 && s.px <= c.width * 0.5))) {
                s.mirrored = !s.mirrored;
                setBadge(s.mirrored ? 'Mirrored Chirality (-1)' : 'Standard Chirality (+1)');
                onTriggerSfx('mirror_chirality_flip');
              } else if (mode === 'tardis') {
                setBadge(s.px > 240 ? 'Inside 5×5 Pocket Chamber' : 'Exterior 1×1 Chart');
              }
            } else {
              s.yaw = Math.atan2(y - s.py, x - s.px);
            }
          }}
          onPointerUp={() => { simRef.current.dragging = false; }}
          onPointerLeave={() => { simRef.current.dragging = false; }}
          className="w-full h-auto block cursor-crosshair touch-none"
        />
        <div className="absolute bottom-3 left-4 right-4 flex items-center justify-between text-[11px] font-mono pointer-events-none">
          <span className="text-slate-400">Drag player · Click to fire</span>
          <span className="px-2.5 py-0.5 rounded-full bg-black/70 border border-white/10 text-sky-200">
            {badge}
          </span>
        </div>
      </div>

      <div className="px-5 py-3 bg-[#05080f] border-t border-white/[0.06] text-xs text-slate-400">
        {activeMeta.caption}
      </div>
    </div>
  );
};
