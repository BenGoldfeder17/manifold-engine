import React, { useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Cpu,
  Crosshair,
  Flame,
  KeyRound,
  Layers,
  MessageSquare,
  Pause,
  Play,
  RotateCcw,
  Save,
  Sliders,
  Sparkles,
  Terminal,
  Zap,
} from 'lucide-react';
import { LEVELS, type LevelInfo } from '../data/catalog';

type UiScreen = 'InGame' | 'PauseMenu' | 'LevelSelect' | 'Settings';
type CompareMode = 'split-normal' | 'split-gi' | 'native-hud' | 'lit';

interface Props {
  activeLevel: LevelInfo;
  onSelectLevel: (level: LevelInfo) => void;
  busVolumes: [number, number, number, number, number];
  onSetBusVolume: (index: number, vol: number) => void;
  onTriggerSfx?: (slug: string) => void;
}

const RAY_QUALITIES = ['Off', 'Low', 'High', 'Ultra'] as const;
const UPSCALERS = ['Auto (DLSS / FSR+RCAS)', 'NVIDIA DLSS NGX', 'WGSL FSR/TSR + RCAS', 'Apple Metal TSR'] as const;
const PRESETS = ['NativeAA', 'Quality', 'Balanced', 'Performance'] as const;
const DEBUG_VIEWS = ['None', 'Normal', 'DiffuseIrradiance', 'PortalSteps', 'MotionVectors'] as const;
const BUS_LABELS = ['Master Bus', 'Music Tracks', 'Ambience Beds', 'Spatial SFX', 'UI Stingers'];

const PLAYTEST_FRAMES = [
  { frame: 1, z: 0.04, event: 'PlayerJumped', log: 'STEP 0 [jump_and_fire_plasma]: Space impulse vz=2.45 cells/s + plasma bolt spawned' },
  { frame: 1, z: 0.04, event: 'PlayerFired', log: 'STEP 0 [jump_and_fire_plasma]: Swept portal projectile launched (ammo 24 -> 23)' },
  { frame: 18, z: 0.591, event: 'ApexReached', log: 'STEP 1 [airborne_arc_and_land]: Peak jump apex z = 0.591 cells (1.18m) — clearing obstacles' },
  { frame: 36, z: 0.0, event: 'Landed', log: 'STEP 1 [airborne_arc_and_land]: Grounded impact resolved cleanly on diamond_plate' },
  { frame: 38, z: 0.0, event: 'ActorInteracted:clearance_card', log: 'STEP 2 [approach_and_collect_keycard]: Collected clearance_card (+inventory badge)' },
  { frame: 38, z: 0.0, event: 'DoorOpened:medbay_bulkhead', log: 'RULE FIRED [pickup_keycard_unlocks_medbay]: Unlocked & opened medbay_bulkhead + incremental GI rebake (14 dirty cells)' },
  { frame: 48, z: 0.0, event: 'PLAYTEST PASSED (48/48 frames)', log: 'ASSERTIONS OK: peak_jump_z=0.591 >= 0.25 | items=[clearance_card] | doors_open=[medbay_bulkhead]' },
];

export const ManifoldStudioGui: React.FC<Props> = ({
  activeLevel,
  onSelectLevel,
  busVolumes,
  onSetBusVolume,
  onTriggerSfx,
}) => {
  const [screen, setScreen] = useState<UiScreen>('InGame');
  const [selectedRow, setSelectedRow] = useState(0);
  const [compareMode, setCompareMode] = useState<CompareMode>('split-normal');
  const [splitPct, setSplitPct] = useState(64);
  const [rayQualityIdx, setRayQualityIdx] = useState(3);
  const [upscalerIdx, setUpscalerIdx] = useState(0);
  const [presetIdx, setPresetIdx] = useState(1);
  const [debugIdx, setDebugIdx] = useState(0);

  // Simulated live character & rule state
  const [health, setHealth] = useState(100);
  const [stamina, setStamina] = useState(1.0);
  const [ammo, setAmmo] = useState(24);
  const [jumpZ, setJumpZ] = useState(0);
  const [items, setItems] = useState<string[]>([]);
  const [doorOpen, setDoorOpen] = useState(false);
  const [showDialogue, setShowDialogue] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [muzzleFlash, setMuzzleFlash] = useState(false);
  const [playtestRunning, setPlaytestRunning] = useState(false);
  const [playtestStep, setPlaytestStep] = useState(-1);

  const hasBuffers = Boolean(activeLevel.normalImage && activeLevel.giImage);

  const pushToast = (msg: string) => {
    setToast(msg);
  };

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 3200);
    return () => clearTimeout(t);
  }, [toast]);

  // Reset level-specific interactive items when switching levels
  useEffect(() => {
    setItems([]);
    setDoorOpen(false);
    setAmmo(24);
    setHealth(100);
    setShowDialogue(false);
    setPlaytestRunning(false);
    setPlaytestStep(-1);
    pushToast(`LEVEL MANAGER: LOADED ${activeLevel.shortTitle.toUpperCase()}`);
  }, [activeLevel.id]);

  // Animate simulated 3D jump arc
  const triggerJump = () => {
    if (jumpZ > 0.01) return;
    onTriggerSfx?.('footstep_metal');
    let f = 0;
    const iv = setInterval(() => {
      f += 1;
      const t = f / 18;
      if (t >= 1) {
        setJumpZ(0);
        clearInterval(iv);
      } else {
        // Parabolic gravity arc peaking at 0.591 cells (1.18m)
        const z = 4 * 0.591 * t * (1 - t);
        setJumpZ(z);
      }
    }, 22);
    setStamina((s) => Math.max(0.25, s - 0.12));
    pushToast('3D PHYSICS: JUMP APEX 0.59 CELLS (1.18M) · COYOTE TIME READY');
  };

  const triggerFire = () => {
    if (ammo <= 0) {
      setAmmo(24);
      pushToast('PLASMA CELL RECHARGED (24/24)');
      return;
    }
    setAmmo((a) => Math.max(0, a - 1));
    setMuzzleFlash(true);
    setTimeout(() => setMuzzleFlash(false), 140);
    onTriggerSfx?.('laser_turret_pulse');
    pushToast('SWEPT PORTAL PROJECTILE FIRED · DYNAMIC LIGHT ATTACHED');
  };

  const triggerCollectKeycard = () => {
    if (items.includes('CLEARANCE_CARD')) {
      setShowDialogue((d) => !d);
      return;
    }
    setItems((prev) => [...prev, 'CLEARANCE_CARD']);
    setDoorOpen(true);
    onTriggerSfx?.('door_hydraulic_open');
    pushToast('RULE FIRED: CLEARANCE_CARD -> MEDBAY_BULKHEAD UNLOCKED + GI REBAKED');
  };

  const triggerExplosion = () => {
    onTriggerSfx?.('explosion_thud');
    setHealth((h) => Math.max(45, h - 15));
    setMuzzleFlash(true);
    setTimeout(() => setMuzzleFlash(false), 220);
    pushToast('RADIAL SHOCKWAVE (R=2.2 CELLS) · SCORCH DECAL + VFX SPARKS SPAWNED');
  };

  const runSmokePlaytest = () => {
    if (playtestRunning) return;
    if (activeLevel.id !== 'scifi_reactor_station') {
      onSelectLevel(LEVELS[0]);
    }
    setScreen('InGame');
    setPlaytestRunning(true);
    setPlaytestStep(0);
    setItems([]);
    setDoorOpen(false);
    setAmmo(24);
    let idx = 0;
    const advance = () => {
      setPlaytestStep(idx);
      const cur = PLAYTEST_FRAMES[idx];
      if (cur.event === 'PlayerJumped') {
        setJumpZ(0.25);
        onTriggerSfx?.('footstep_metal');
      } else if (cur.event === 'PlayerFired') {
        setAmmo(23);
        onTriggerSfx?.('laser_turret_pulse');
      } else if (cur.event === 'ApexReached') {
        setJumpZ(0.591);
      } else if (cur.event === 'Landed') {
        setJumpZ(0);
      } else if (cur.event === 'ActorInteracted:clearance_card') {
        setItems(['CLEARANCE_CARD']);
        onTriggerSfx?.('keycard_pickup');
      } else if (cur.event === 'DoorOpened:medbay_bulkhead') {
        setDoorOpen(true);
        onTriggerSfx?.('door_hydraulic_open');
      }
      idx += 1;
      if (idx < PLAYTEST_FRAMES.length) {
        setTimeout(advance, 560);
      } else {
        setPlaytestRunning(false);
        pushToast('MANIFOLD PLAYTEST: PASSED (48 FRAMES · 0 FAILURES)');
      }
    };
    advance();
  };

  const overlayImage =
    compareMode === 'split-normal' && activeLevel.normalImage
      ? activeLevel.normalImage
      : compareMode === 'split-gi' && activeLevel.giImage
        ? activeLevel.giImage
        : null;

  const baseImage =
    compareMode === 'native-hud' && activeLevel.hudImage
      ? activeLevel.hudImage
      : activeLevel.renderImage;

  return (
    <div className="glass-panel rounded-2xl overflow-hidden border border-cyan-500/20">
      {/* Top Studio Window Chrome */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 bg-[#070d18] border-b border-slate-800/90">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-rose-500/80" />
            <span className="w-2.5 h-2.5 rounded-full bg-amber-400/80" />
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-400/80" />
          </div>
          <div className="h-4 w-px bg-slate-800" />
          <div className="flex items-center gap-2 text-xs font-mono">
            <span className="px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-400/30 font-semibold">
              MANIFOLD STUDIO GUI
            </span>
            <span className="text-slate-400 hidden sm:inline">
              manifold-ui + manifold-render + manifold-gameplay
            </span>
          </div>
        </div>

        {/* Screen / Menu Mode Switcher */}
        <div className="flex flex-wrap items-center gap-1.5">
          {(['InGame', 'PauseMenu', 'LevelSelect', 'Settings'] as UiScreen[]).map((s) => (
            <button
              key={s}
              onClick={() => {
                setScreen(s);
                setSelectedRow(0);
                onTriggerSfx?.('terminal_chime');
              }}
              className={`px-2.5 py-1 rounded-md text-xs font-mono transition cursor-pointer ${
                screen === s
                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/50'
                  : 'bg-slate-900/80 text-slate-400 border border-slate-800 hover:text-slate-200 hover:border-slate-700'
              }`}
            >
              {s === 'InGame'
                ? 'HUD View'
                : s === 'PauseMenu'
                  ? 'Pause [Esc]'
                  : s === 'LevelSelect'
                    ? 'Level Manager'
                    : 'Audio & RT Settings'}
            </button>
          ))}
        </div>
      </div>

      {/* Main Studio Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12">
        {/* Left / Center: Live Ray-Traced Viewport + Interactive Manifold UI */}
        <div className="xl:col-span-8 flex flex-col border-b xl:border-b-0 xl:border-r border-slate-800/80">
          {/* Level Selector Strip */}
          <div className="flex items-center gap-1.5 px-3 py-2 bg-[#060a13] border-b border-slate-800/70 overflow-x-auto">
            {LEVELS.map((lvl) => {
              const active = lvl.id === activeLevel.id;
              return (
                <button
                  key={lvl.id}
                  onClick={() => onSelectLevel(lvl)}
                  className={`shrink-0 flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
                    active
                      ? 'bg-slate-800/95 text-white border border-cyan-400/50 shadow-sm'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900/70 border border-transparent'
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: lvl.accentHex }}
                  />
                  <span>{lvl.shortTitle}</span>
                  <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-slate-950/90 text-slate-400">
                    {lvl.geometryMode === 'Non-Euclidean'
                      ? 'NON-EUC'
                      : lvl.geometryMode === 'Hybrid'
                        ? 'HYBRID'
                        : 'EUC'}
                  </span>
                </button>
              );
            })}
          </div>

          {/* 16:9 Ray-Traced Viewport Container */}
          <div className="relative aspect-video bg-black overflow-hidden select-none group">
            {/* Base GPU Ray-Traced Frame */}
            <img
              src={baseImage}
              alt={activeLevel.title}
              className="w-full h-full object-cover transition-transform duration-150"
              style={{
                transform: `translateY(${jumpZ * 18}px) scale(${muzzleFlash ? 1.015 : 1})`,
              }}
            />

            {/* Optional G-Buffer Split-Screen Wipe Overlay (on Sci-Fi Reactor) */}
            {hasBuffers && overlayImage && (
              <>
                <div
                  className="absolute inset-0 overflow-hidden pointer-events-none"
                  style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
                >
                  <img
                    src={overlayImage}
                    alt="G-Buffer pass"
                    className="w-full h-full object-cover"
                  />
                </div>
                {/* Vertical Draggable Divider */}
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-cyan-300 shadow-[0_0_16px_#22d3ee] pointer-events-none z-10"
                  style={{ left: `${splitPct}%` }}
                >
                  <div className="absolute top-3 left-2 px-2 py-0.5 rounded bg-slate-950/90 border border-cyan-400/50 text-[10px] font-mono text-cyan-200 whitespace-nowrap">
                    {compareMode === 'split-normal' ? 'G-BUFFER: WORLD NORMALS' : 'RAY-TRACED DIFFUSE GI'}
                  </div>
                  <div className="absolute top-3 right-2 px-2 py-0.5 rounded bg-slate-950/90 border border-slate-700 text-[10px] font-mono text-slate-200 whitespace-nowrap">
                    ULTRA RT · FSR/TSR+RCAS
                  </div>
                </div>
                <input
                  type="range"
                  min={8}
                  max={92}
                  value={splitPct}
                  onChange={(e) => setSplitPct(Number(e.target.value))}
                  aria-label="Compare ray-traced render and G-buffer"
                  className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize z-20"
                />
              </>
            )}

            {/* Muzzle / Shockwave Flash */}
            {muzzleFlash && (
              <div className="absolute inset-0 bg-cyan-400/20 mix-blend-screen pointer-events-none z-20" />
            )}

            {/* Interactive Manifold-UI HUD Overlay (when not viewing raw native-hud PNG) */}
            {compareMode !== 'native-hud' && (
              <div className="absolute inset-0 pointer-events-none p-4 flex flex-col justify-between z-20 font-mono">
                {/* Top HUD Bar */}
                <div className="flex items-start justify-between gap-4">
                  <div className="bg-slate-950/65 backdrop-blur-sm border border-cyan-400/25 rounded-lg px-3 py-2 max-w-md">
                    <div className="text-[11px] sm:text-xs font-bold text-slate-100 tracking-wide">
                      {activeLevel.title.toUpperCase()}
                    </div>
                    <div className="text-[10px] text-cyan-300 mt-0.5">
                      {doorOpen
                        ? 'BULKHEAD UNLOCKED — PROCEED TO CRYO-MEDBAY EXIT'
                        : activeLevel.objective}
                    </div>
                  </div>

                  <div className="hidden sm:flex flex-col items-end gap-1">
                    <div className="px-2.5 py-1 rounded bg-slate-950/75 border border-slate-700/80 text-[10px] text-cyan-200">
                      BGM {activeLevel.musicTrack.toUpperCase()}
                    </div>
                    {items.length > 0 && (
                      <div className="px-2.5 py-1 rounded bg-amber-500/20 border border-amber-400/50 text-[10px] text-amber-200">
                        ITEMS: {items.join(', ')}
                      </div>
                    )}
                    {activeLevel.postProfile === 'RetroCamcorder' && (
                      <div className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-rose-950/80 border border-rose-500/50 text-[10px] text-rose-200">
                        <span className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
                        REC · VHS CAMCORDER
                      </div>
                    )}
                  </div>
                </div>

                {/* Center Crosshair */}
                {screen === 'InGame' && (
                  <div className="absolute inset-0 flex items-center justify-center">
                    <Crosshair className="w-5 h-5 text-cyan-200/75 drop-shadow" strokeWidth={1.5} />
                  </div>
                )}

                {/* Toast Banner */}
                {toast && screen === 'InGame' && (
                  <div className="mx-auto mb-2 px-3.5 py-1.5 rounded bg-slate-950/90 border border-cyan-400/60 text-[11px] text-amber-100 shadow-lg text-center">
                    {toast}
                  </div>
                )}

                {/* NPC / Terminal Dialogue Box */}
                {showDialogue && screen === 'InGame' && (
                  <div className="pointer-events-auto mx-auto mb-2 w-full max-w-lg rounded-lg bg-[#0a101d]/95 border border-cyan-400/70 p-3.5 shadow-2xl">
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-xs font-bold text-amber-300">
                        {activeLevel.dialogueSpeaker}
                      </span>
                      <button
                        onClick={() => setShowDialogue(false)}
                        className="text-[10px] text-cyan-300 hover:text-white cursor-pointer"
                      >
                        [ENTER/E] DISMISS
                      </button>
                    </div>
                    <p className="text-[11px] text-slate-200 leading-relaxed">
                      {activeLevel.dialogueBody}
                    </p>
                  </div>
                )}

                {/* Bottom HUD Bars (Exact mirror of crates/manifold-ui) */}
                <div className="flex items-end justify-between gap-4">
                  <div className="space-y-1.5 w-44 sm:w-52">
                    <div className="relative h-5 rounded bg-slate-950/85 border border-slate-600/80 overflow-hidden">
                      <div
                        className={`h-full transition-all duration-200 ${
                          health > 35 ? 'bg-emerald-500/90' : 'bg-rose-500/90'
                        }`}
                        style={{ width: `${health}%` }}
                      />
                      <span className="absolute inset-0 px-2 flex items-center text-[10px] font-bold text-white drop-shadow">
                        HP {health}
                      </span>
                    </div>
                    <div className="relative h-5 rounded bg-slate-950/85 border border-slate-600/80 overflow-hidden">
                      <div
                        className="h-full bg-sky-500/90 transition-all duration-200"
                        style={{ width: `${Math.round(stamina * 100)}%` }}
                      />
                      <span className="absolute inset-0 px-2 flex items-center text-[10px] font-bold text-white drop-shadow">
                        STM {Math.round(stamina * 100)}% {jumpZ > 0.02 ? `· Z=${jumpZ.toFixed(2)}` : ''}
                      </span>
                    </div>
                  </div>

                  <div className="px-3 py-1.5 rounded bg-slate-950/85 border border-cyan-500/60 text-xs font-bold text-cyan-200">
                    PLASMA {String(ammo).padStart(2, '0')}/24
                  </div>
                </div>
              </div>
            )}

            {/* Modal Interactive Menus (`UiScreen::PauseMenu`, `LevelSelect`, `Settings`) */}
            {screen !== 'InGame' && (
              <div className="absolute inset-0 z-30 bg-[#050912]/78 backdrop-blur-[3px] flex items-center justify-center p-4 font-mono">
                {screen === 'PauseMenu' && (
                  <div className="w-full max-w-sm rounded-xl bg-[#0c1322]/96 border-2 border-cyan-400/75 p-4 shadow-2xl">
                    <div className="text-xs font-bold text-white tracking-wider pb-2.5 mb-2.5 border-b border-slate-800 flex items-center justify-between">
                      <span>MANIFOLD ENGINE — PAUSED</span>
                      <Pause className="w-3.5 h-3.5 text-cyan-400" />
                    </div>
                    <div className="space-y-1">
                      {[
                        { label: 'RESUME GAME', action: () => setScreen('InGame') },
                        {
                          label: 'SAVE CHECKPOINT [F5]',
                          action: () => {
                            onTriggerSfx?.('terminal_chime');
                            setScreen('InGame');
                            pushToast('LEVEL MANAGER: CHECKPOINT SAVED [F5]');
                          },
                        },
                        {
                          label: 'RESTORE CHECKPOINT [F9]',
                          action: () => {
                            onTriggerSfx?.('portal_transition');
                            setHealth(100);
                            setAmmo(24);
                            setScreen('InGame');
                            pushToast('LEVEL MANAGER: CHECKPOINT RESTORED [F9]');
                          },
                        },
                        {
                          label: 'LEVEL SELECT (LEVEL MANAGER)',
                          action: () => {
                            setScreen('LevelSelect');
                            setSelectedRow(0);
                          },
                        },
                        {
                          label: 'SETTINGS (AUDIO & RAY TRACING)',
                          action: () => {
                            setScreen('Settings');
                            setSelectedRow(0);
                          },
                        },
                      ].map((row, idx) => (
                        <button
                          key={row.label}
                          onMouseEnter={() => setSelectedRow(idx)}
                          onClick={row.action}
                          className={`w-full text-left px-3 py-2 rounded text-xs transition cursor-pointer ${
                            selectedRow === idx
                              ? 'bg-sky-600/80 text-amber-100 font-semibold'
                              : 'text-slate-300 hover:bg-slate-800/70'
                          }`}
                        >
                          {selectedRow === idx ? '▸ ' : '  '}
                          {row.label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {screen === 'LevelSelect' && (
                  <div className="w-full max-w-md rounded-xl bg-[#0c1322]/96 border-2 border-cyan-400/75 p-4 shadow-2xl">
                    <div className="text-xs font-bold text-white pb-2 mb-2 border-b border-slate-800 flex items-center justify-between">
                      <span>LEVEL MANAGER — SELECT LEVEL</span>
                      <button
                        onClick={() => setScreen('PauseMenu')}
                        className="text-[10px] text-cyan-300 hover:text-white cursor-pointer"
                      >
                        [ESC] BACK
                      </button>
                    </div>
                    <div className="space-y-1">
                      {LEVELS.map((lvl, idx) => {
                        const isCur = lvl.id === activeLevel.id;
                        return (
                          <button
                            key={lvl.id}
                            onMouseEnter={() => setSelectedRow(idx)}
                            onClick={() => {
                              onSelectLevel(lvl);
                              setScreen('InGame');
                            }}
                            className={`w-full flex items-center justify-between px-3 py-2 rounded text-xs transition cursor-pointer ${
                              selectedRow === idx
                                ? 'bg-sky-600/80 text-amber-100 font-semibold'
                                : 'text-slate-300 hover:bg-slate-800/70'
                            }`}
                          >
                            <span>
                              {isCur ? '* ' : '  '}
                              {lvl.shortTitle.toUpperCase()}
                            </span>
                            <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-950/80 text-cyan-300">
                              {lvl.geometryMode.toUpperCase()} · {lvl.cells} CELLS
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {screen === 'Settings' && (
                  <div className="w-full max-w-lg rounded-xl bg-[#0c1322]/96 border-2 border-cyan-400/75 p-4 shadow-2xl max-h-[92%] overflow-y-auto">
                    <div className="text-xs font-bold text-white pb-2 mb-2.5 border-b border-slate-800 flex items-center justify-between">
                      <span>AUDIO CENTER & RAY-TRACING SETTINGS</span>
                      <button
                        onClick={() => setScreen('PauseMenu')}
                        className="text-[10px] text-cyan-300 hover:text-white cursor-pointer"
                      >
                        [ESC] BACK
                      </button>
                    </div>
                    <div className="space-y-2 text-xs">
                      {BUS_LABELS.map((label, i) => (
                        <div key={label} className="flex items-center justify-between gap-3">
                          <span className="text-slate-300 w-36">{label.toUpperCase()}</span>
                          <input
                            type="range"
                            min={0}
                            max={1.5}
                            step={0.05}
                            value={busVolumes[i]}
                            onChange={(e) => onSetBusVolume(i, Number(e.target.value))}
                            className="flex-1 accent-cyan-400 cursor-pointer"
                          />
                          <span className="text-cyan-300 w-12 text-right">
                            {Math.round(busVolumes[i] * 100)}%
                          </span>
                        </div>
                      ))}

                      <div className="pt-2 border-t border-slate-800 space-y-1.5">
                        <button
                          onClick={() => setRayQualityIdx((i) => (i + 1) % RAY_QUALITIES.length)}
                          className="w-full flex items-center justify-between px-2.5 py-1.5 rounded bg-slate-900/90 hover:bg-sky-700/40 border border-slate-700/80 cursor-pointer"
                        >
                          <span className="text-slate-300">RAY TRACING QUALITY</span>
                          <span className="text-amber-200 font-semibold">{RAY_QUALITIES[rayQualityIdx]}</span>
                        </button>
                        <button
                          onClick={() => setUpscalerIdx((i) => (i + 1) % UPSCALERS.length)}
                          className="w-full flex items-center justify-between px-2.5 py-1.5 rounded bg-slate-900/90 hover:bg-sky-700/40 border border-slate-700/80 cursor-pointer"
                        >
                          <span className="text-slate-300">TEMPORAL UPSCALER</span>
                          <span className="text-cyan-200 font-semibold">{UPSCALERS[upscalerIdx]}</span>
                        </button>
                        <button
                          onClick={() => setPresetIdx((i) => (i + 1) % PRESETS.length)}
                          className="w-full flex items-center justify-between px-2.5 py-1.5 rounded bg-slate-900/90 hover:bg-sky-700/40 border border-slate-700/80 cursor-pointer"
                        >
                          <span className="text-slate-300">QUALITY PRESET</span>
                          <span className="text-emerald-300 font-semibold">{PRESETS[presetIdx]}</span>
                        </button>
                        <button
                          onClick={() => setDebugIdx((i) => (i + 1) % DEBUG_VIEWS.length)}
                          className="w-full flex items-center justify-between px-2.5 py-1.5 rounded bg-slate-900/90 hover:bg-sky-700/40 border border-slate-700/80 cursor-pointer"
                        >
                          <span className="text-slate-300">DEBUG G-BUFFER</span>
                          <span className="text-purple-300 font-semibold">{DEBUG_VIEWS[debugIdx]}</span>
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Interactive Controls Bar below Viewport */}
          <div className="p-3 bg-[#070d18] border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                onClick={triggerJump}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-mono text-slate-200 cursor-pointer transition"
              >
                <Activity className="w-3.5 h-3.5 text-sky-400" />
                Jump [Space]
              </button>
              <button
                onClick={triggerFire}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-mono text-slate-200 cursor-pointer transition"
              >
                <Zap className="w-3.5 h-3.5 text-cyan-400" />
                Fire Plasma [LMB]
              </button>
              <button
                onClick={triggerCollectKeycard}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-mono text-slate-200 cursor-pointer transition"
              >
                <KeyRound className="w-3.5 h-3.5 text-amber-400" />
                {items.includes('CLEARANCE_CARD') ? 'Dialogue [E]' : 'Keycard Rule [E]'}
              </button>
              <button
                onClick={triggerExplosion}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-mono text-slate-200 cursor-pointer transition"
              >
                <Flame className="w-3.5 h-3.5 text-orange-400" />
                Shockwave
              </button>
              <button
                onClick={() => setShowDialogue((d) => !d)}
                className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-mono text-slate-200 cursor-pointer transition"
              >
                <MessageSquare className="w-3.5 h-3.5 text-purple-400" />
                Dialogue
              </button>
            </div>

            {/* G-Buffer Compare Mode Pills */}
            {hasBuffers && (
              <div className="flex items-center gap-1 bg-slate-950/90 p-1 rounded-lg border border-slate-800">
                {(
                  [
                    ['split-normal', 'Split Normals'],
                    ['split-gi', 'Split GI'],
                    ['lit', 'Full RT'],
                    ['native-hud', 'Rust HUD PNG'],
                  ] as [CompareMode, string][]
                ).map(([m, lbl]) => (
                  <button
                    key={m}
                    onClick={() => setCompareMode(m)}
                    className={`px-2 py-1 rounded text-[11px] font-mono transition cursor-pointer ${
                      compareMode === m
                        ? 'bg-cyan-500/25 text-cyan-200'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Live Scene Telemetry & Headless Playtest Runner */}
        <div className="xl:col-span-4 flex flex-col justify-between bg-[#060a14] p-4 space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-cyan-300">
                <Layers className="w-4 h-4" />
                Active Level Inspector
              </div>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                VALIDATED OK
              </span>
            </div>

            <p className="text-xs text-slate-300 leading-relaxed">{activeLevel.description}</p>

            <div className="grid grid-cols-3 gap-2 font-mono">
              <div className="p-2.5 rounded-lg bg-slate-900/75 border border-slate-800">
                <div className="text-[10px] text-slate-400">CELLS</div>
                <div className="text-sm font-bold text-white">{activeLevel.cells}</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900/75 border border-slate-800">
                <div className="text-[10px] text-slate-400">REACHABLE</div>
                <div className="text-sm font-bold text-emerald-300">{activeLevel.reachable}</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900/75 border border-slate-800">
                <div className="text-[10px] text-slate-400">EXIT STEPS</div>
                <div className="text-sm font-bold text-cyan-300">{activeLevel.exitSteps}</div>
              </div>
            </div>

            <div className="space-y-2 text-xs">
              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/80">
                <div className="text-[10px] font-mono text-slate-400 mb-0.5 flex items-center gap-1.5">
                  <Sparkles className="w-3 h-3 text-cyan-400" />
                  PORTAL-UNFOLDED DYNAMIC LIGHTS
                </div>
                <div className="text-slate-200">{activeLevel.lightsSummary}</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/80">
                <div className="text-[10px] font-mono text-slate-400 mb-0.5 flex items-center gap-1.5">
                  <Sliders className="w-3 h-3 text-amber-400" />
                  DECLARATIVE BLUEPRINT RULES
                </div>
                <div className="text-slate-200 font-mono text-[11px]">{activeLevel.rulesSummary}</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900/60 border border-slate-800/80">
                <div className="text-[10px] font-mono text-slate-400 mb-0.5 flex items-center gap-1.5">
                  <Cpu className="w-3 h-3 text-purple-400" />
                  ACTIVE RENDERER PIPELINE
                </div>
                <div className="text-slate-200 font-mono text-[11px]">
                  {RAY_QUALITIES[rayQualityIdx]} RT · {UPSCALERS[upscalerIdx]} · {PRESETS[presetIdx]}
                </div>
              </div>
            </div>
          </div>

          {/* Interactive Headless Playtest Runner Card */}
          <div className="rounded-xl bg-[#090f1d] border border-cyan-500/25 p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-mono font-semibold text-white">
                <Terminal className="w-3.5 h-3.5 text-cyan-400" />
                manifold playtest
              </div>
              <button
                onClick={runSmokePlaytest}
                disabled={playtestRunning}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 text-[11px] font-mono font-bold transition cursor-pointer"
              >
                {playtestRunning ? (
                  <>
                    <RotateCcw className="w-3 h-3 animate-spin" />
                    RUNNING...
                  </>
                ) : (
                  <>
                    <Play className="w-3 h-3 fill-current" />
                    RUN 48-FRAME TEST
                  </>
                )}
              </button>
            </div>

            <div className="text-[10px] font-mono text-slate-400 truncate">
              $ manifold playtest --script assets/playtests/smoke_test.toml
            </div>

            <div className="h-32 overflow-y-auto rounded-lg bg-[#04070e] border border-slate-800/90 p-2.5 font-mono text-[10px] space-y-1">
              {playtestStep < 0 ? (
                <div className="text-slate-500 leading-relaxed">
                  Click <span className="text-cyan-300">RUN 48-FRAME TEST</span> to step deterministic
                  3D character jumping, swept plasma projectile firing, keycard pickup, and automatic
                  keycard bulkhead unlock with GI light rebaking.
                </div>
              ) : (
                PLAYTEST_FRAMES.slice(0, playtestStep + 1).map((f, i) => (
                  <div key={i} className="flex items-start gap-1.5">
                    <CheckCircle2 className="w-3 h-3 text-emerald-400 shrink-0 mt-0.5" />
                    <span className={i === PLAYTEST_FRAMES.length - 1 ? 'text-emerald-300 font-semibold' : 'text-slate-300'}>
                      [F{String(f.frame).padStart(2, '0')}] {f.log}
                    </span>
                  </div>
                ))
              )}
            </div>

            <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 pt-1">
              <span className="flex items-center gap-1">
                <Save className="w-3 h-3 text-slate-500" />
                Door: {doorOpen ? <b className="text-emerald-300">OPEN</b> : <b className="text-amber-300">LOCKED</b>}
              </span>
              <span>CPU/GPU Ray Parity: <b className="text-cyan-300">100.00%</b></span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
