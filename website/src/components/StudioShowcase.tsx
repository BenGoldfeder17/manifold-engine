import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Crosshair,
  MoveHorizontal,
  Play,
  Sliders,
  Sparkles,
  Zap,
} from 'lucide-react';
import { LEVELS, type LevelInfo } from '../data/catalog';

type OverlayMode = 'hud' | 'clean' | 'pause' | 'levels' | 'settings';
type BufferMode = 'lit' | 'normal' | 'gi';

interface Props {
  activeLevel: LevelInfo;
  onSelectLevel: (lvl: LevelInfo) => void;
  masterVolume: number;
  onMasterVolumeChange: (v: number) => void;
  onTriggerSfx: (slug: string) => void;
}

const RAY_QUALITIES = ['Ultra', 'High', 'Low', 'Off'];
const UPSCALERS = ['NVIDIA DLSS / Auto', 'WGSL FSR + RCAS', 'Apple Metal TSR'];

export const StudioShowcase: React.FC<Props> = ({
  activeLevel,
  onSelectLevel,
  masterVolume,
  onMasterVolumeChange,
  onTriggerSfx,
}) => {
  const [overlay, setOverlay] = useState<OverlayMode>('hud');
  const [bufferMode, setBufferMode] = useState<BufferMode>('normal');
  const [splitPct, setSplitPct] = useState(66);
  const [rayIdx, setRayIdx] = useState(0);
  const [upscaleIdx, setUpscaleIdx] = useState(0);

  // Subtle interactive simulation state
  const [ammo, setAmmo] = useState(24);
  const [jumpZ, setJumpZ] = useState(0);
  const [keycard, setKeycard] = useState(false);
  const [flash, setFlash] = useState(false);
  const [statusLine, setStatusLine] = useState<string>(
    'Ultra RT · FSR/TSR + RCAS · 100.00% CPU/GPU Parity'
  );
  const [runningPlaytest, setRunningPlaytest] = useState(false);

  const hasBuffers = Boolean(activeLevel.normalImage && activeLevel.giImage);

  useEffect(() => {
    setAmmo(24);
    setKeycard(false);
    setJumpZ(0);
    setStatusLine(
      `${activeLevel.geometryMode} · ${activeLevel.cells} cells · ${activeLevel.lightsSummary.split('·')[0].trim()}`
    );
  }, [activeLevel]);

  const doJump = () => {
    if (jumpZ > 0.01) return;
    onTriggerSfx('footstep_metal');
    let f = 0;
    const iv = setInterval(() => {
      f += 1;
      const t = f / 18;
      if (t >= 1) {
        setJumpZ(0);
        clearInterval(iv);
      } else {
        setJumpZ(4 * 0.591 * t * (1 - t));
      }
    }, 20);
    setStatusLine('3D Physics Jump · Peak Apex 0.59 cells (1.18m) · Coyote Time');
  };

  const doFire = () => {
    setAmmo((a) => (a > 0 ? a - 1 : 24));
    setFlash(true);
    setTimeout(() => setFlash(false), 120);
    onTriggerSfx('laser_turret_pulse');
    setStatusLine('Swept Portal Projectile Fired · Dynamic Point Light Attached');
  };

  const doKeycardRule = () => {
    setKeycard(true);
    onTriggerSfx('door_hydraulic_open');
    setStatusLine('Rule Fired: clearance_card -> medbay_bulkhead Unlocked + GI Rebaked');
  };

  const doPlaytest = () => {
    if (runningPlaytest) return;
    if (activeLevel.id !== 'scifi_reactor_station') {
      onSelectLevel(LEVELS[0]);
    }
    setOverlay('hud');
    setRunningPlaytest(true);
    setKeycard(false);
    setAmmo(24);
    const script: Array<[number, () => void]> = [
      [0, () => { setStatusLine('[F01/48] PlayerJumped + PlayerFired (ammo 24 -> 23)'); doJump(); setAmmo(23); onTriggerSfx('laser_turret_pulse'); }],
      [650, () => setStatusLine('[F18/48] Peak Jump Apex Verified: z = 0.591 cells >= 0.25')],
      [1300, () => { setKeycard(true); onTriggerSfx('keycard_pickup'); setStatusLine('[F38/48] Collected clearance_card -> Rule Unlocked medbay_bulkhead'); }],
      [2000, () => { onTriggerSfx('door_hydraulic_open'); setStatusLine('Playtest Passed · 48/48 Frames · 0 Assertions Failed'); setRunningPlaytest(false); }],
    ];
    script.forEach(([ms, fn]) => setTimeout(fn, ms));
  };

  const compareImg =
    hasBuffers && bufferMode === 'normal'
      ? activeLevel.normalImage
      : hasBuffers && bufferMode === 'gi'
        ? activeLevel.giImage
        : null;

  return (
    <div className="space-y-5">
      {/* Clean Level Pill Selector */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {LEVELS.map((lvl) => {
            const active = lvl.id === activeLevel.id;
            return (
              <button
                key={lvl.id}
                onClick={() => onSelectLevel(lvl)}
                className={`shrink-0 px-3.5 py-1.5 rounded-full text-xs font-medium transition cursor-pointer ${
                  active
                    ? 'bg-white text-slate-950 font-semibold shadow-sm'
                    : 'text-slate-400 hover:text-white bg-white/[0.03] hover:bg-white/[0.07] border border-white/[0.06]'
                }`}
              >
                {lvl.shortTitle}
              </button>
            );
          })}
        </div>

        {/* Clean GUI Overlay Mode Pills */}
        <div className="flex items-center gap-1 p-1 rounded-full bg-white/[0.03] border border-white/[0.07]">
          {(
            [
              ['hud', 'HUD'],
              ['pause', 'Pause'],
              ['levels', 'Levels'],
              ['settings', 'Settings'],
              ['clean', 'Raw RT'],
            ] as [OverlayMode, string][]
          ).map(([m, label]) => (
            <button
              key={m}
              onClick={() => setOverlay(m)}
              className={`px-3 py-1 rounded-full text-xs transition cursor-pointer ${
                overlay === m
                  ? 'bg-sky-400/20 text-sky-200 font-medium'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Main Framed 16:9 Viewport */}
      <div className="surface-card rounded-3xl overflow-hidden">
        <div className="relative aspect-video bg-black overflow-hidden select-none">
          <img
            src={activeLevel.renderImage}
            alt={activeLevel.title}
            className="w-full h-full object-cover transition-transform duration-150"
            style={{
              transform: `translateY(${jumpZ * 16}px) scale(${flash ? 1.012 : 1})`,
            }}
          />

          {/* Silky G-Buffer Wipe Comparison (when on Helios Reactor) */}
          {compareImg && overlay !== 'pause' && overlay !== 'levels' && overlay !== 'settings' && (
            <>
              <div
                className="absolute inset-0 pointer-events-none"
                style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
              >
                <img src={compareImg} alt="G-Buffer pass" className="w-full h-full object-cover" />
              </div>

              {/* Clean Glass Hairline & Drag Handle */}
              <div
                className="absolute top-0 bottom-0 w-px bg-white/75 shadow-[0_0_18px_rgba(56,189,248,0.85)] pointer-events-none z-10"
                style={{ left: `${splitPct}%` }}
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-8 rounded-full bg-black/75 backdrop-blur-md border border-white/40 flex items-center justify-center text-white shadow-xl">
                  <MoveHorizontal className="w-3.5 h-3.5" />
                </div>
                <span className="absolute top-4 left-3 px-2.5 py-1 rounded-full bg-black/65 backdrop-blur-md text-[10px] font-mono text-white/90 whitespace-nowrap">
                  {bufferMode === 'normal' ? 'World Normals' : 'Diffuse GI'}
                </span>
                <span className="absolute top-4 right-3 px-2.5 py-1 rounded-full bg-black/65 backdrop-blur-md text-[10px] font-mono text-white/80 whitespace-nowrap">
                  Ultra Ray-Traced
                </span>
              </div>

              <input
                type="range"
                min={10}
                max={90}
                value={splitPct}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                aria-label="Compare ray-traced render and G-buffer"
                className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize z-20"
              />
            </>
          )}

          {flash && (
            <div className="absolute inset-0 bg-sky-300/15 mix-blend-screen pointer-events-none z-20" />
          )}

          {/* Minimalist Native Engine HUD Overlay */}
          {overlay === 'hud' && (
            <div className="absolute inset-0 pointer-events-none p-5 sm:p-7 flex flex-col justify-between z-20 font-mono">
              <div className="flex items-start justify-between gap-4">
                <div className="px-3.5 py-2 rounded-xl bg-black/50 backdrop-blur-md border border-white/10">
                  <div className="text-[11px] font-semibold text-white tracking-wide">
                    {activeLevel.title.toUpperCase()}
                  </div>
                  <div className="text-[10px] text-sky-300 mt-0.5">
                    {keycard ? 'MEDBAY BULKHEAD UNLOCKED' : activeLevel.objective}
                  </div>
                </div>
                {keycard && (
                  <div className="px-3 py-1.5 rounded-full bg-amber-400/15 backdrop-blur-md border border-amber-300/40 text-[10px] text-amber-200">
                    ITEM: CLEARANCE_CARD
                  </div>
                )}
              </div>

              <div className="absolute inset-0 flex items-center justify-center">
                <Crosshair className="w-4 h-4 text-white/60" strokeWidth={1.5} />
              </div>

              <div className="flex items-end justify-between gap-4">
                <div className="flex items-center gap-3 px-3.5 py-2 rounded-xl bg-black/55 backdrop-blur-md border border-white/10 text-[11px]">
                  <span className="text-emerald-300 font-semibold">HP 100</span>
                  <span className="text-white/20">|</span>
                  <span className="text-sky-300">STM 100%</span>
                  {jumpZ > 0.02 && (
                    <>
                      <span className="text-white/20">|</span>
                      <span className="text-white">Z {jumpZ.toFixed(2)}</span>
                    </>
                  )}
                </div>
                <div className="px-3.5 py-2 rounded-xl bg-black/55 backdrop-blur-md border border-white/10 text-[11px] text-white font-semibold">
                  PLASMA {String(ammo).padStart(2, '0')}/24
                </div>
              </div>
            </div>
          )}

          {/* Clean Interactive Modal Screens (Pause / Level Manager / Settings) */}
          {(overlay === 'pause' || overlay === 'levels' || overlay === 'settings') && (
            <div className="absolute inset-0 z-30 bg-black/65 backdrop-blur-md flex items-center justify-center p-4">
              {overlay === 'pause' && (
                <div className="w-full max-w-xs surface-elevated rounded-2xl p-5 space-y-2">
                  <div className="text-xs font-mono text-slate-400 uppercase tracking-widest pb-2 border-b border-white/10">
                    Manifold UI · Paused
                  </div>
                  {[
                    ['Resume Game', () => setOverlay('hud')],
                    ['Save Checkpoint [F5]', () => { onTriggerSfx('terminal_chime'); setStatusLine('Checkpoint Saved [F5]'); setOverlay('hud'); }],
                    ['Level Manager', () => setOverlay('levels')],
                    ['Audio & RT Settings', () => setOverlay('settings')],
                  ].map(([label, fn]) => (
                    <button
                      key={label as string}
                      onClick={fn as () => void}
                      className="w-full text-left px-3.5 py-2.5 rounded-xl text-sm text-slate-200 hover:bg-white/10 hover:text-white transition cursor-pointer"
                    >
                      {label as string}
                    </button>
                  ))}
                </div>
              )}

              {overlay === 'levels' && (
                <div className="w-full max-w-sm surface-elevated rounded-2xl p-5 space-y-2">
                  <div className="flex items-center justify-between text-xs font-mono text-slate-400 uppercase tracking-widest pb-2 border-b border-white/10">
                    <span>Level Manager</span>
                    <button onClick={() => setOverlay('hud')} className="text-sky-300 hover:text-white cursor-pointer">
                      Close
                    </button>
                  </div>
                  {LEVELS.map((lvl) => (
                    <button
                      key={lvl.id}
                      onClick={() => { onSelectLevel(lvl); setOverlay('hud'); }}
                      className={`w-full flex items-center justify-between px-3.5 py-2 rounded-xl text-xs transition cursor-pointer ${
                        lvl.id === activeLevel.id
                          ? 'bg-white/15 text-white font-semibold'
                          : 'text-slate-300 hover:bg-white/[0.07]'
                      }`}
                    >
                      <span>{lvl.shortTitle}</span>
                      <span className="font-mono text-[10px] text-slate-400">{lvl.geometryMode}</span>
                    </button>
                  ))}
                </div>
              )}

              {overlay === 'settings' && (
                <div className="w-full max-w-sm surface-elevated rounded-2xl p-5 space-y-4">
                  <div className="flex items-center justify-between text-xs font-mono text-slate-400 uppercase tracking-widest pb-2 border-b border-white/10">
                    <span className="flex items-center gap-1.5"><Sliders className="w-3.5 h-3.5" /> Settings</span>
                    <button onClick={() => setOverlay('hud')} className="text-sky-300 hover:text-white cursor-pointer">
                      Done
                    </button>
                  </div>
                  <div className="space-y-3 text-xs">
                    <div className="flex items-center justify-between gap-3">
                      <span className="text-slate-300">Master Audio Bus</span>
                      <input
                        type="range"
                        min={0}
                        max={1.2}
                        step={0.05}
                        value={masterVolume}
                        onChange={(e) => onMasterVolumeChange(Number(e.target.value))}
                        className="w-32 minimal-slider"
                      />
                      <span className="font-mono text-white w-9 text-right">
                        {Math.round(masterVolume * 100)}%
                      </span>
                    </div>
                    <button
                      onClick={() => setRayIdx((i) => (i + 1) % RAY_QUALITIES.length)}
                      className="w-full flex items-center justify-between px-3 py-2 rounded-xl bg-white/[0.04] hover:bg-white/[0.09] cursor-pointer"
                    >
                      <span className="text-slate-300">Ray Tracing</span>
                      <span className="font-mono text-sky-300">{RAY_QUALITIES[rayIdx]}</span>
                    </button>
                    <button
                      onClick={() => setUpscaleIdx((i) => (i + 1) % UPSCALERS.length)}
                      className="w-full flex items-center justify-between px-3 py-2 rounded-xl bg-white/[0.04] hover:bg-white/[0.09] cursor-pointer"
                    >
                      <span className="text-slate-300">Upscaler</span>
                      <span className="font-mono text-sky-300">{UPSCALERS[upscaleIdx]}</span>
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Minimal Single-Row Action & Telemetry Dock */}
        <div className="px-5 py-3.5 bg-[#060910] border-t border-white/[0.06] flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={doJump}
              className="px-3 py-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.11] text-xs text-slate-200 transition cursor-pointer"
            >
              Jump
            </button>
            <button
              onClick={doFire}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.11] text-xs text-slate-200 transition cursor-pointer"
            >
              <Zap className="w-3 h-3 text-sky-300" />
              Fire Plasma
            </button>
            <button
              onClick={doKeycardRule}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.11] text-xs text-slate-200 transition cursor-pointer"
            >
              <Sparkles className="w-3 h-3 text-amber-300" />
              Keycard Rule
            </button>
            <button
              onClick={doPlaytest}
              disabled={runningPlaytest}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-sky-400 hover:bg-sky-300 disabled:opacity-50 text-slate-950 text-xs font-semibold transition cursor-pointer"
            >
              <Play className="w-3 h-3 fill-current" />
              {runningPlaytest ? 'Running...' : 'Run Playtest'}
            </button>

            {hasBuffers && (
              <div className="flex items-center gap-1 ml-1 pl-2 border-l border-white/10">
                {(['normal', 'gi', 'lit'] as BufferMode[]).map((b) => (
                  <button
                    key={b}
                    onClick={() => setBufferMode(b)}
                    className={`px-2.5 py-1 rounded-full text-[11px] font-mono transition cursor-pointer ${
                      bufferMode === b
                        ? 'bg-white/15 text-white'
                        : 'text-slate-500 hover:text-slate-300'
                    }`}
                  >
                    {b === 'normal' ? 'Normals' : b === 'gi' ? 'Diffuse GI' : 'Full RT'}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400">
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            <span className="truncate max-w-md">{statusLine}</span>
          </div>
        </div>
      </div>
    </div>
  );
};
