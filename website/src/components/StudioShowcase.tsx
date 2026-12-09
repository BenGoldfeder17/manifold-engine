import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  MessageSquare,
  MoveHorizontal,
  Play,
  Sparkles,
  Zap,
} from 'lucide-react';
import {
  GUI_SHOWCASE_SCREENS,
  LEVELS,
  type LevelInfo,
} from '../data/catalog';

type ViewportMode =
  | 'native-dialogue'
  | 'native-hud'
  | 'native-codex-npcs'
  | 'native-codex'
  | 'native-settings'
  | 'native-pause'
  | 'native-levels'
  | 'native-controls'
  | 'raw-rt';

type BufferMode = 'lit' | 'normal' | 'gi';

interface Props {
  activeLevel: LevelInfo;
  onSelectLevel: (lvl: LevelInfo) => void;
  masterVolume: number;
  onMasterVolumeChange: (v: number) => void;
  onTriggerSfx: (slug: string) => void;
}

export const StudioShowcase: React.FC<Props> = ({
  activeLevel,
  onSelectLevel,
  onTriggerSfx,
}) => {
  const [mode, setMode] = useState<ViewportMode>('native-hud');
  const [bufferMode, setBufferMode] = useState<BufferMode>('lit');
  const [splitPct, setSplitPct] = useState(64);

  // Subtle interactive simulation state
  const [jumpZ, setJumpZ] = useState(0);
  const [flash, setFlash] = useState(false);
  const [statusLine, setStatusLine] = useState<string>(
    'Ultra RT · Pure-Rust Glassmorphic GUI · 100.00% CPU/GPU Parity'
  );
  const [runningPlaytest, setRunningPlaytest] = useState(false);

  const hasBuffers = Boolean(activeLevel.normalImage && activeLevel.giImage);

  useEffect(() => {
    setJumpZ(0);
    setStatusLine(
      `${activeLevel.geometryMode} · ${activeLevel.cells} cells · ${activeLevel.npcCount} NPC${activeLevel.npcCount === 1 ? '' : 's'} · ${activeLevel.lightsSummary.split('·')[0].trim()}`
    );
  }, [activeLevel]);

  const activeGuiCapture = mode.startsWith('native-')
    ? GUI_SHOWCASE_SCREENS.find((s) => `native-${s.id}` === mode) ?? null
    : null;

  const isNativeGuiView =
    activeGuiCapture !== null &&
    !(mode === 'native-hud' && activeLevel.id !== 'nexus_citadel_hub');

  const displayImage =
    mode === 'native-hud' && activeLevel.hudImage
      ? activeLevel.hudImage
      : isNativeGuiView && activeGuiCapture
        ? activeGuiCapture.image
        : activeLevel.renderImage;

  const compareImg =
    mode === 'raw-rt' && hasBuffers && bufferMode === 'normal'
      ? activeLevel.normalImage
      : mode === 'raw-rt' && hasBuffers && bufferMode === 'gi'
        ? activeLevel.giImage
        : null;

  const doJump = () => {
    if (jumpZ > 0.01) return;
    const isPhysicsLab = activeLevel.id === 'physics_proving_grounds';
    onTriggerSfx(isPhysicsLab ? 'jump_pad_boing' : 'wall_jump_kick');
    let f = 0;
    const iv = setInterval(() => {
      f += 1;
      const t = f / 18;
      if (t >= 1) {
        setJumpZ(0);
        clearInterval(iv);
      } else {
        setJumpZ(4 * (isPhysicsLab ? 1.15 : 0.65) * t * (1 - t));
      }
    }, 20);
    setStatusLine(
      isPhysicsLab
        ? 'Kinetic Jump Pad Launch · Peak Apex 1.41 cells (2.81m) · Low-G Ready'
        : '3D Parkour Jump · Double-Jump & Wall-Jump Ready · Coyote Time'
    );
  };

  const doFire = () => {
    setFlash(true);
    setTimeout(() => setFlash(false), 120);
    onTriggerSfx('laser_turret_pulse');
    setStatusLine('Swept Portal Projectile Fired · Hitmarker & Shatter Impulse');
  };

  const doNpcGreet = () => {
    const citadel = LEVELS.find((l) => l.id === 'nexus_citadel_hub') ?? LEVELS[0];
    onSelectLevel(citadel);
    setMode('native-dialogue');
    onTriggerSfx('npc_greet_chime');
    setStatusLine('Opened Branching Dialogue: Dr. Elena Vance (Quest: citadel_data_core)');
  };

  const doNpcPlaytest = () => {
    if (runningPlaytest) return;
    const proving = LEVELS.find((l) => l.id === 'physics_proving_grounds') ?? LEVELS[0];
    onSelectLevel(proving);
    setMode('native-hud');
    setRunningPlaytest(true);
    const script: Array<[number, () => void]> = [
      [0, () => { onTriggerSfx('npc_greet_chime'); setStatusLine('[F04/57] NpcTalked:npc_cmdr_sato -> QuestStarted:kinetic_proving_trial'); }],
      [750, () => { onTriggerSfx('grapple_fire_zip'); setStatusLine('[F06/57] Collected grapple_pickup · 3 Portal Constraints Active'); }],
      [1500, () => { onTriggerSfx('jump_pad_boing'); setStatusLine('[F24/57] JumpPadLaunched:kinetic_jump_pad -> Peak Apex 1.41 cells'); }],
      [2250, () => { onTriggerSfx('water_splash_big'); setStatusLine('[F42/57] PlayerWaterEntered -> Archimedes Buoyancy Pool Active'); }],
      [3000, () => { onTriggerSfx('npc_quest_complete'); setStatusLine('Physics Proving Playtest Passed · 57/57 Frames · 0 Failures'); setRunningPlaytest(false); }],
    ];
    script.forEach(([ms, fn]) => setTimeout(fn, ms));
  };

  return (
    <div className="space-y-5">
      {/* Row 1: 8-World Level Pill Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {LEVELS.map((lvl) => {
            const active = lvl.id === activeLevel.id;
            return (
              <button
                key={lvl.id}
                onClick={() => {
                  onSelectLevel(lvl);
                  if (mode !== 'raw-rt' && mode !== 'native-hud') {
                    setMode(lvl.hudImage ? 'native-hud' : 'raw-rt');
                  }
                }}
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
      </div>

      {/* Row 2: Native Pure-Rust Glassmorphic GUI Screen Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-1 p-1 rounded-full bg-white/[0.03] border border-white/[0.07] overflow-x-auto">
          {(
            [
              ['native-dialogue', 'NPC Dialogue'],
              ['native-hud', 'Glass HUD'],
              ['native-codex-npcs', 'NPC Codex'],
              ['native-codex', 'Quests'],
              ['native-settings', 'Settings'],
              ['native-pause', 'Pause'],
              ['native-levels', '10 Worlds'],
              ['native-controls', 'Inspector'],
              ['raw-rt', 'Raw RT / G-Buffer'],
            ] as [ViewportMode, string][]
          ).map(([m, label]) => (
            <button
              key={m}
              onClick={() => {
                setMode(m);
                onTriggerSfx('ui_click_confirm');
                if (m === 'raw-rt' && hasBuffers && bufferMode === 'lit') {
                  setBufferMode('normal');
                }
              }}
              className={`shrink-0 px-3 py-1 rounded-full text-xs transition cursor-pointer ${
                mode === m
                  ? 'bg-sky-400/20 text-sky-200 font-medium'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {activeGuiCapture && mode !== 'raw-rt' && (
          <div className="hidden lg:block text-[11px] font-mono text-slate-400">
            manifold shot {activeGuiCapture.cliFlag}
          </div>
        )}
      </div>

      {/* Main Framed 16:9 Viewport */}
      <div className="surface-card rounded-3xl overflow-hidden">
        <div className="relative aspect-video bg-black overflow-hidden select-none">
          <img
            src={displayImage}
            alt={activeGuiCapture ? activeGuiCapture.label : activeLevel.title}
            className="w-full h-full object-cover transition-transform duration-150"
            style={{
              transform: `translateY(${jumpZ * 16}px) scale(${flash ? 1.012 : 1})`,
            }}
          />

          {/* Silky G-Buffer Wipe Comparison (when in Raw RT mode on Nexus Citadel or Helios Reactor) */}
          {compareImg && (
            <>
              <div
                className="absolute inset-0 pointer-events-none"
                style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
              >
                <img src={compareImg} alt="G-Buffer pass" className="w-full h-full object-cover" />
              </div>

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

          {/* Subtle caption chip when showing a native GPU-captured UI screen */}
          {activeGuiCapture && mode !== 'raw-rt' && (
            <div className="absolute bottom-3 left-1/2 -translate-x-1/2 pointer-events-none hidden sm:flex items-center gap-2 px-3.5 py-1 rounded-full bg-black/70 backdrop-blur-md border border-white/10 text-[10px] font-mono text-slate-200 whitespace-nowrap">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
              Native Rust GPU Render · {activeGuiCapture.label}
            </div>
          )}
        </div>

        {/* Single-Row Interactive Action & Telemetry Dock */}
        <div className="px-5 py-3.5 bg-[#060910] border-t border-white/[0.06] flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={doNpcGreet}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/[0.05] hover:bg-white/[0.11] text-xs text-slate-200 transition cursor-pointer"
            >
              <MessageSquare className="w-3 h-3 text-sky-300" />
              Talk to NPC
            </button>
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
              <Zap className="w-3 h-3 text-amber-300" />
              Fire Plasma
            </button>
            <button
              onClick={doNpcPlaytest}
              disabled={runningPlaytest}
              className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-sky-400 hover:bg-sky-300 disabled:opacity-50 text-slate-950 text-xs font-semibold transition cursor-pointer"
            >
              <Play className="w-3 h-3 fill-current" />
              {runningPlaytest ? 'Running Physics Playtest...' : 'Run Physics Playtest'}
            </button>

            {mode === 'raw-rt' && hasBuffers && (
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
            {runningPlaytest ? (
              <Sparkles className="w-3.5 h-3.5 text-sky-400 shrink-0 animate-pulse" />
            ) : (
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            )}
            <span className="truncate max-w-md">{statusLine}</span>
          </div>
        </div>
      </div>
    </div>
  );
};
