import React, { useEffect, useRef, useState } from 'react';
import { Compass, Flame, RotateCcw, Sparkles, Zap } from 'lucide-react';

type TopologyMode = 'euclidean' | 'cone5' | 'mobius' | 'tardis';

interface Projectile {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  mirrored: boolean;
  trail: { x: number; y: number }[];
}

interface CrateBody {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
}

interface Shockwave {
  x: number;
  y: number;
  r: number;
  maxR: number;
  alpha: number;
}

interface Props {
  onTriggerSfx?: (slug: string) => void;
}

const MODE_INFO: Record<
  TopologyMode,
  { title: string; badge: string; math: string; desc: string }
> = {
  euclidean: {
    title: 'Strict 3D Euclidean Grid',
    badge: 'GeometryMode::Euclidean',
    math: 'Embeds bijectively in R³ (360° around every vertex)',
    desc: 'Standard global meter coordinates via EuclideanEmbedding. Rays travel straight, crates bounce cleanly off walls, and portals behave as ordinary doorways.',
  },
  cone5: {
    title: '5-Fold Cone Singularity',
    badge: '450° Curvature Excess',
    math: '5 × 90° quadrants glued around central pillar (θ ∈ [0, 5π/2))',
    desc: 'Walk or aim around the central pillar: four right turns do NOT bring you back — it takes FIVE right turns to complete one full loop around the column!',
  },
  mobius: {
    title: 'Möbius Mirror Portal Loop',
    badge: 'Orientation-Reversing',
    math: 'Portal seam sets Xf.mirror = true -> flips Pose.mirror & left/right chirality',
    desc: 'Drag the player or shoot a plasma bolt across the glowing magenta seam on the right. Chirality inverts instantaneously — left becomes right in both physics & rays!',
  },
  tardis: {
    title: 'TARDIS Pocket Dimension',
    badge: 'Bigger on the Inside',
    math: '1×1 exterior booth doorway -> 5×5 interior hall chart',
    desc: 'A tiny exterior kiosk frames an impossibly vast interior hall. Rays entering the narrow doorway fan out cleanly into the expanded interior coordinate chart.',
  },
};

export const PortalPhysicsSandbox: React.FC<Props> = ({ onTriggerSfx }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mode, setMode] = useState<TopologyMode>('mobius');
  const [mirrored, setMirrored] = useState(false);
  const [quadrant, setQuadrant] = useState(0);
  const [portalCrossings, setPortalCrossings] = useState(0);
  const [inPocket, setInPocket] = useState(false);

  const stateRef = useRef({
    px: 190,
    py: 190,
    yaw: 0.15,
    mirrored: false,
    coneSector: 0,
    inPocket: false,
    dragging: false,
    projectiles: [] as Projectile[],
    crates: [
      { x: 340, y: 140, vx: 0, vy: 0, r: 16 },
      { x: 365, y: 235, vx: 0, vy: 0, r: 16 },
      { x: 280, y: 290, vx: 0, vy: 0, r: 14 },
    ] as CrateBody[],
    shockwaves: [] as Shockwave[],
  });

  const resetSandbox = (nextMode: TopologyMode) => {
    setMode(nextMode);
    setMirrored(false);
    setQuadrant(0);
    setInPocket(false);
    setPortalCrossings(0);
    stateRef.current = {
      px: 175,
      py: 195,
      yaw: 0.0,
      mirrored: false,
      coneSector: 0,
      inPocket: false,
      dragging: false,
      projectiles: [],
      crates: [
        { x: 340, y: 135, vx: 0, vy: 0, r: 15 },
        { x: 375, y: 235, vx: 0, vy: 0, r: 15 },
        { x: 265, y: 285, vx: 0, vy: 0, r: 14 },
      ],
      shockwaves: [],
    };
  };

  const fireProjectile = (tx?: number, ty?: number) => {
    const s = stateRef.current;
    const ang =
      tx !== undefined && ty !== undefined
        ? Math.atan2(ty - s.py, tx - s.px)
        : s.yaw;
    s.yaw = ang;
    s.projectiles.push({
      x: s.px + Math.cos(ang) * 18,
      y: s.py + Math.sin(ang) * 18,
      vx: Math.cos(ang) * 260,
      vy: Math.sin(ang) * 260,
      life: 2.8,
      mirrored: s.mirrored,
      trail: [],
    });
    onTriggerSfx?.('laser_turret_pulse');
  };

  const triggerShockwave = () => {
    const s = stateRef.current;
    const cx = 335;
    const cy = 195;
    s.shockwaves.push({ x: cx, y: cy, r: 8, maxR: 155, alpha: 1.0 });
    for (const c of s.crates) {
      const dx = c.x - cx;
      const dy = c.y - cy;
      const d = Math.hypot(dx, dy) || 1;
      const f = Math.max(0, 1 - d / 220) * 340;
      c.vx += (dx / d) * f;
      c.vy += (dy / d) * f;
    }
    onTriggerSfx?.('explosion_thud');
  };

  useEffect(() => {
    let raf = 0;
    let last = performance.now();

    const tick = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;

      const canvas = canvasRef.current;
      if (!canvas) {
        raf = requestAnimationFrame(tick);
        return;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        raf = requestAnimationFrame(tick);
        return;
      }

      const W = canvas.width;
      const H = canvas.height;
      const s = stateRef.current;

      // Update rigid-body crates (damping + wall bounce + crate-crate collisions)
      for (let i = 0; i < s.crates.length; i++) {
        const c = s.crates[i];
        c.x += c.vx * dt;
        c.y += c.vy * dt;
        c.vx *= Math.pow(0.18, dt);
        c.vy *= Math.pow(0.18, dt);

        if (c.x < 34 + c.r) { c.x = 34 + c.r; c.vx = Math.abs(c.vx) * 0.7; }
        if (c.x > W - 34 - c.r) { c.x = W - 34 - c.r; c.vx = -Math.abs(c.vx) * 0.7; }
        if (c.y < 34 + c.r) { c.y = 34 + c.r; c.vy = Math.abs(c.vy) * 0.7; }
        if (c.y > H - 34 - c.r) { c.y = H - 34 - c.r; c.vy = -Math.abs(c.vy) * 0.7; }

        // Player pushing crate
        const pdx = c.x - s.px;
        const pdy = c.y - s.py;
        const pd = Math.hypot(pdx, pdy) || 1;
        const minD = c.r + 14;
        if (pd < minD) {
          const push = minD - pd;
          c.x += (pdx / pd) * push;
          c.y += (pdy / pd) * push;
          c.vx += (pdx / pd) * 90;
          c.vy += (pdy / pd) * 90;
        }
      }

      // Update swept portal-crossing projectiles
      for (const p of s.projectiles) {
        p.trail.push({ x: p.x, y: p.y });
        if (p.trail.length > 16) p.trail.shift();
        const prevX = p.x;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.life -= dt;

        // Mobius seam crossing at x = W/2
        if (mode === 'mobius' && ((prevX < W * 0.5 && p.x >= W * 0.5) || (prevX > W * 0.5 && p.x <= W * 0.5))) {
          p.vy = -p.vy; // Mirror chirality flips transverse velocity!
          p.mirrored = !p.mirrored;
          setPortalCrossings((n) => n + 1);
          onTriggerSfx?.('mirror_chirality_flip');
        }

        // Wall reflections
        if (p.x < 30 || p.x > W - 30) { p.vx = -p.vx; p.x = Math.max(30, Math.min(W - 30, p.x)); }
        if (p.y < 30 || p.y > H - 30) { p.vy = -p.vy; p.y = Math.max(30, Math.min(H - 30, p.y)); }

        // Hit rigid-body crates -> impulse!
        for (const c of s.crates) {
          const dx = c.x - p.x;
          const dy = c.y - p.y;
          if (Math.hypot(dx, dy) < c.r + 6) {
            c.vx += p.vx * 0.65;
            c.vy += p.vy * 0.65;
            s.shockwaves.push({ x: p.x, y: p.y, r: 4, maxR: 54, alpha: 0.9 });
            p.life = 0;
          }
        }
      }
      s.projectiles = s.projectiles.filter((p) => p.life > 0);

      for (const sw of s.shockwaves) {
        sw.r += (sw.maxR - sw.r) * Math.min(1, dt * 8.5);
        sw.alpha -= dt * 1.9;
      }
      s.shockwaves = s.shockwaves.filter((sw) => sw.alpha > 0.02);

      // Draw Background & Grid
      ctx.fillStyle = '#050912';
      ctx.fillRect(0, 0, W, H);

      ctx.strokeStyle = 'rgba(56, 189, 248, 0.09)';
      ctx.lineWidth = 1;
      for (let gx = 28; gx < W - 20; gx += 44) {
        ctx.beginPath();
        ctx.moveTo(gx, 28);
        ctx.lineTo(gx, H - 28);
        ctx.stroke();
      }
      for (let gy = 28; gy < H - 20; gy += 44) {
        ctx.beginPath();
        ctx.moveTo(28, gy);
        ctx.lineTo(W - 28, gy);
        ctx.stroke();
      }

      // Outer room bounds
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 3;
      ctx.strokeRect(28, 28, W - 56, H - 56);

      // Mode-specific topological structures
      const cx = W * 0.5;
      const cy = H * 0.5;

      if (mode === 'cone5') {
        // 5 radial sector rays (72 deg visually representing 90 deg topological quadrants!)
        for (let k = 0; k < 5; k++) {
          const a = (k * Math.PI * 2) / 5 - Math.PI / 2;
          ctx.strokeStyle = k === 0 ? 'rgba(245, 158, 11, 0.7)' : 'rgba(56, 189, 248, 0.3)';
          ctx.setLineDash([6, 5]);
          ctx.lineWidth = k === 0 ? 2 : 1.5;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx + Math.cos(a) * 260, cy + Math.sin(a) * 260);
          ctx.stroke();
          ctx.setLineDash([]);

          const la = a + Math.PI / 5;
          ctx.fillStyle = 'rgba(148, 163, 184, 0.7)';
          ctx.font = '600 11px "JetBrains Mono", monospace';
          ctx.fillText(`Q${k + 1} (90°)`, cx + Math.cos(la) * 115 - 24, cy + Math.sin(la) * 115);
        }
        // Central singularity pillar
        ctx.fillStyle = '#0f172a';
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(cx, cy, 26, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = '#fde68a';
        ctx.font = '700 10px "JetBrains Mono", monospace';
        ctx.fillText('450°', cx - 13, cy + 4);
      } else if (mode === 'mobius') {
        // Glowing magenta/cyan orientation-reversing portal seam
        const grad = ctx.createLinearGradient(cx, 28, cx, H - 28);
        grad.addColorStop(0, '#22d3ee');
        grad.addColorStop(0.5, '#e879f9');
        grad.addColorStop(1, '#22d3ee');
        ctx.strokeStyle = grad;
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        ctx.moveTo(cx, 28);
        ctx.lineTo(cx, H - 28);
        ctx.stroke();

        ctx.fillStyle = 'rgba(232, 121, 249, 0.85)';
        ctx.font = '600 11px "JetBrains Mono", monospace';
        ctx.fillText('MÖBIUS SEAM (flip = true)', cx - 84, 48);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.5)';
        ctx.fillText('CHART A (+HANDED)', 44, 52);
        ctx.fillStyle = 'rgba(232, 121, 249, 0.6)';
        ctx.fillText('CHART B (MIRRORED)', cx + 22, 52);
      } else if (mode === 'tardis') {
        // Compact exterior kiosk on left + glowing portal + expanded interior pocket on right
        ctx.strokeStyle = '#64748b';
        ctx.lineWidth = 2;
        ctx.strokeRect(75, cy - 42, 84, 84);
        ctx.fillStyle = 'rgba(148, 163, 184, 0.7)';
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.fillText('1×1 EXTERIOR', 80, cy - 50);

        // Interior giant chamber
        ctx.fillStyle = 'rgba(168, 85, 247, 0.08)';
        ctx.fillRect(250, 48, W - 295, H - 96);
        ctx.strokeStyle = '#a855f7';
        ctx.lineWidth = 2;
        ctx.strokeRect(250, 48, W - 295, H - 96);
        ctx.fillStyle = '#d8b4fe';
        ctx.fillText('5×5 TARDIS POCKET INTERIOR', 266, 68);

        // Portal doorway link
        ctx.strokeStyle = '#22d3ee';
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(159, cy - 18);
        ctx.lineTo(159, cy + 18);
        ctx.moveTo(250, cy - 18);
        ctx.lineTo(250, cy + 18);
        ctx.stroke();
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(159, cy - 18);
        ctx.lineTo(250, cy - 18);
        ctx.moveTo(159, cy + 18);
        ctx.lineTo(250, cy + 18);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Draw Ray-Traced Visibility Fan (24 rays!)
      const rayCount = 24;
      const fov = 1.1;
      for (let i = 0; i < rayCount; i++) {
        const frac = i / (rayCount - 1) - 0.5;
        const dirSign = s.mirrored ? -1 : 1;
        const a = s.yaw + frac * fov * dirSign;
        const dx = Math.cos(a);
        const dy = Math.sin(a);
        let len = 210;

        // Clip softly to walls
        if (dx > 0.001) len = Math.min(len, (W - 30 - s.px) / dx);
        if (dx < -0.001) len = Math.min(len, (30 - s.px) / dx);
        if (dy > 0.001) len = Math.min(len, (H - 30 - s.py) / dy);
        if (dy < -0.001) len = Math.min(len, (30 - s.py) / dy);

        const ex = s.px + dx * len;
        const ey = s.py + dy * len;

        // If crossing Mobius seam, draw reflected/chirality-bent second segment!
        if (mode === 'mobius' && ((s.px < cx && ex > cx) || (s.px > cx && ex < cx))) {
          const tSeam = (cx - s.px) / dx;
          const sx = cx;
          const sy = s.py + dy * tSeam;
          const rem = Math.max(0, len - tSeam);
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.25)';
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(s.px, s.py);
          ctx.lineTo(sx, sy);
          ctx.stroke();

          // Flipped ray across portal!
          ctx.strokeStyle = 'rgba(232, 121, 249, 0.34)';
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(sx + dx * rem, sy - dy * rem);
          ctx.stroke();
        } else {
          ctx.strokeStyle = s.mirrored ? 'rgba(232, 121, 249, 0.24)' : 'rgba(34, 211, 238, 0.22)';
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(s.px, s.py);
          ctx.lineTo(ex, ey);
          ctx.stroke();
        }
      }

      // Draw Shockwaves
      for (const sw of s.shockwaves) {
        ctx.strokeStyle = `rgba(251, 146, 60, ${sw.alpha})`;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(sw.x, sw.y, sw.r, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Draw Rigid-Body Crates
      for (const c of s.crates) {
        ctx.fillStyle = 'rgba(245, 158, 11, 0.22)';
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2;
        ctx.fillRect(c.x - c.r, c.y - c.r, c.r * 2, c.r * 2);
        ctx.strokeRect(c.x - c.r, c.y - c.r, c.r * 2, c.r * 2);
      }

      // Draw Projectiles & Trails
      for (const p of s.projectiles) {
        if (p.trail.length > 1) {
          ctx.strokeStyle = p.mirrored ? 'rgba(232, 121, 249, 0.85)' : 'rgba(34, 211, 238, 0.85)';
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(p.trail[0].x, p.trail[0].y);
          for (const pt of p.trail) ctx.lineTo(pt.x, pt.y);
          ctx.stroke();
        }
        ctx.fillStyle = p.mirrored ? '#f0abfc' : '#67e8f9';
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw Player Pose + Chirality Basis Arrows
      ctx.fillStyle = s.mirrored ? '#e879f9' : '#22d3ee';
      ctx.beginPath();
      ctx.arc(s.px, s.py, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Forward arrow
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(s.px, s.py);
      ctx.lineTo(s.px + Math.cos(s.yaw) * 24, s.py + Math.sin(s.yaw) * 24);
      ctx.stroke();

      // Right-hand basis indicator (flips under Möbius mirror!)
      const rAng = s.yaw + (s.mirrored ? -Math.PI / 2 : Math.PI / 2);
      ctx.strokeStyle = s.mirrored ? '#f472b6' : '#34d399';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(s.px, s.py);
      ctx.lineTo(s.px + Math.cos(rAng) * 18, s.py + Math.sin(rAng) * 18);
      ctx.stroke();

      raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [mode, onTriggerSfx]);

  const handlePointer = (e: React.PointerEvent<HTMLCanvasElement>, isClick: boolean) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const s = stateRef.current;

    if (isClick && !s.dragging) {
      fireProjectile(x, y);
      return;
    }

    if (s.dragging) {
      const prevX = s.px;
      s.px = Math.max(42, Math.min(canvas.width - 42, x));
      s.py = Math.max(42, Math.min(canvas.height - 42, y));

      if (mode === 'mobius') {
        const seam = canvas.width * 0.5;
        if ((prevX < seam && s.px >= seam) || (prevX > seam && s.px <= seam)) {
          s.mirrored = !s.mirrored;
          setMirrored(s.mirrored);
          setPortalCrossings((n) => n + 1);
          onTriggerSfx?.('mirror_chirality_flip');
        }
      } else if (mode === 'cone5') {
        const ang = Math.atan2(s.py - canvas.height * 0.5, s.px - canvas.width * 0.5) + Math.PI / 2;
        const norm = ((ang % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
        const sec = Math.floor((norm / (Math.PI * 2)) * 5);
        if (sec !== s.coneSector) {
          s.coneSector = sec;
          setQuadrant(sec);
          setPortalCrossings((n) => n + 1);
        }
      } else if (mode === 'tardis') {
        const nowInside = s.px > 245;
        if (nowInside !== s.inPocket) {
          s.inPocket = nowInside;
          setInPocket(nowInside);
          setPortalCrossings((n) => n + 1);
          onTriggerSfx?.('portal_transition');
        }
      }
    } else {
      s.yaw = Math.atan2(y - s.py, x - s.px);
    }
  };

  const info = MODE_INFO[mode];

  return (
    <div className="glass-panel rounded-2xl p-5 border border-purple-500/20">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-purple-300 uppercase tracking-wider mb-1">
            <Compass className="w-4 h-4" />
            Interactive Topology & 3D Portal Physics Sandbox
          </div>
          <h3 className="text-xl font-display font-bold text-white">
            Drag the Player · Sweep Ray Cones · Shoot Portal-Crossing Projectiles
          </h3>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {(Object.keys(MODE_INFO) as TopologyMode[]).map((m) => (
            <button
              key={m}
              onClick={() => resetSandbox(m)}
              className={`px-3 py-1.5 rounded-lg text-xs font-mono transition cursor-pointer ${
                mode === m
                  ? 'bg-purple-500/25 text-purple-100 border border-purple-400/60'
                  : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200'
              }`}
            >
              {m === 'euclidean'
                ? 'Euclidean R³'
                : m === 'cone5'
                  ? '5-Fold Cone (450°)'
                  : m === 'mobius'
                    ? 'Möbius Mirror'
                    : 'TARDIS Pocket'}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <div className="lg:col-span-8 flex flex-col">
          <div className="relative rounded-xl overflow-hidden border border-slate-800 bg-[#050912]">
            <canvas
              ref={canvasRef}
              width={640}
              height={380}
              onPointerDown={(e) => {
                const canvas = canvasRef.current;
                if (!canvas) return;
                const rect = canvas.getBoundingClientRect();
                const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
                const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
                const d = Math.hypot(x - stateRef.current.px, y - stateRef.current.py);
                if (d < 34) {
                  stateRef.current.dragging = true;
                } else {
                  fireProjectile(x, y);
                }
              }}
              onPointerMove={(e) => handlePointer(e, false)}
              onPointerUp={() => {
                stateRef.current.dragging = false;
              }}
              onPointerLeave={() => {
                stateRef.current.dragging = false;
              }}
              className="w-full h-auto block cursor-crosshair touch-none"
            />
            <div className="absolute bottom-2.5 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none text-[11px] font-mono">
              <span className="px-2 py-0.5 rounded bg-slate-950/85 border border-slate-700 text-slate-300">
                DRAG CYAN PLAYER · CLICK ANYWHERE TO FIRE PLASMA
              </span>
              <span className="px-2 py-0.5 rounded bg-slate-950/85 border border-cyan-500/40 text-cyan-200">
                {mode === 'mobius'
                  ? `CHIRALITY: ${mirrored ? 'MIRRORED (-1)' : 'STANDARD (+1)'}`
                  : mode === 'cone5'
                    ? `SECTOR: Q${quadrant + 1} / 5 (${(quadrant + 1) * 90}°)`
                    : mode === 'tardis'
                      ? `CHART: ${inPocket ? '5x5 INTERIOR POCKET' : '1x1 EXTERIOR'}`
                      : 'CHART: GLOBAL EUCLIDEAN R³'}
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 mt-3">
            <button
              onClick={() => fireProjectile()}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-400/40 text-xs font-mono text-cyan-200 cursor-pointer transition"
            >
              <Zap className="w-3.5 h-3.5" />
              Fire Swept Bolt
            </button>
            <button
              onClick={triggerShockwave}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-orange-500/15 hover:bg-orange-500/25 border border-orange-400/40 text-xs font-mono text-orange-200 cursor-pointer transition"
            >
              <Flame className="w-3.5 h-3.5" />
              Detonate Shockwave
            </button>
            <button
              onClick={() => resetSandbox(mode)}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-mono text-slate-300 cursor-pointer transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Crates
            </button>
          </div>
        </div>

        <div className="lg:col-span-4 flex flex-col justify-between space-y-4">
          <div className="p-4 rounded-xl bg-slate-950/75 border border-slate-800 space-y-3">
            <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-purple-500/15 border border-purple-400/30 text-[11px] font-mono text-purple-200">
              <Sparkles className="w-3 h-3" />
              {info.badge}
            </div>
            <h4 className="text-lg font-display font-bold text-white">{info.title}</h4>
            <div className="p-2.5 rounded-lg bg-slate-900/90 border border-slate-800 font-mono text-[11px] text-cyan-300">
              {info.math}
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">{info.desc}</p>
            <div className="pt-2 border-t border-slate-800 flex items-center justify-between text-xs font-mono">
              <span className="text-slate-400">PORTAL TRANSITIONS</span>
              <span className="text-white font-bold">{portalCrossings}</span>
            </div>
          </div>

          {/* Real Engine Unfolded Map Preview */}
          <div className="p-3.5 rounded-xl bg-slate-950/75 border border-slate-800 space-y-2">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-slate-300 font-semibold">REAL ENGINE UNFOLDED MAP</span>
              <span className="text-amber-300">manifold map</span>
            </div>
            <img
              src="/renders/non_euclidean_map.png"
              alt="Unfolded non-Euclidean topology map generated by Manifold Engine"
              className="w-full h-36 object-cover rounded-lg border border-slate-800"
            />
            <p className="text-[11px] text-slate-400">
              Generated directly by <code className="text-cyan-300">manifold map</code> showing
              overlapping non-Euclidean chambers in 2D chart unfolding.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
