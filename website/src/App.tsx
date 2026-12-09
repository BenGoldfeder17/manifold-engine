import { useState } from 'react';
import {
  ArrowUpRight,
  Box,
  Check,
  Copy,
  Cpu,
  ExternalLink,
  GitBranch,
  Layers,
  Play,
  Sparkles,
  Terminal,
  Zap,
} from 'lucide-react';
import { LEVELS, type LevelInfo } from './data/catalog';
import { ManifoldStudioGui } from './components/ManifoldStudioGui';
import { PortalPhysicsSandbox } from './components/PortalPhysicsSandbox';
import { AudioCenterMixer } from './components/AudioCenterMixer';
import { AssetBlueprintExplorer } from './components/AssetBlueprintExplorer';
import { CliArchitectureBench } from './components/CliArchitectureBench';

const GITHUB_URL = 'https://github.com/BenGoldfeder17/manifold-engine';
const CLONE_CMD = 'git clone https://github.com/BenGoldfeder17/manifold-engine.git && cd manifold-engine && cargo run -p euclidean-starter';

export function App() {
  const [activeLevel, setActiveLevel] = useState<LevelInfo>(LEVELS[0]);
  const [busVolumes, setBusVolumes] = useState<[number, number, number, number, number]>([
    0.85, 0.65, 0.55, 0.90, 0.85,
  ]);
  const [sfxTrigger, setSfxTrigger] = useState<{ slug: string; seq: number } | null>(null);
  const [copiedClone, setCopiedClone] = useState(false);

  const handleSetBusVolume = (index: number, vol: number) => {
    setBusVolumes((prev) => {
      const next = [...prev] as typeof prev;
      next[index] = vol;
      return next;
    });
  };

  const handleTriggerSfx = (slug: string) => {
    setSfxTrigger((prev) => ({ slug, seq: (prev?.seq ?? 0) + 1 }));
  };

  return (
    <div className="min-h-screen bg-[#05080f] text-slate-100 relative overflow-x-hidden">
      {/* Subtle Ambient Volumetric Backdrops */}
      <div className="fixed inset-0 pointer-events-none bg-grid-pattern opacity-45" />
      <div className="fixed -top-48 left-1/2 -translate-x-1/2 w-[920px] h-[420px] rounded-full bg-cyan-500/12 blur-[140px] pointer-events-none" />
      <div className="fixed top-[42%] -right-40 w-[560px] h-[560px] rounded-full bg-purple-600/10 blur-[150px] pointer-events-none" />

      {/* Sticky Top Navbar */}
      <header className="sticky top-0 z-50 backdrop-blur-xl bg-[#05080f]/82 border-b border-slate-800/80">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <a href="#" className="flex items-center gap-2.5 group">
            <img src="/favicon.svg" alt="Manifold Engine" className="w-8 h-8" />
            <div className="leading-tight">
              <div className="font-display font-bold text-white text-sm sm:text-base tracking-tight flex items-center gap-1.5">
                MANIFOLD ENGINE
                <span className="hidden sm:inline text-[10px] font-mono px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-400/30">
                  v0.1.0
                </span>
              </div>
              <div className="text-[10px] font-mono text-slate-400">manifoldengine.dev</div>
            </div>
          </a>

          <nav className="hidden md:flex items-center gap-6 text-xs font-mono text-slate-300">
            <a href="#studio" className="hover:text-cyan-300 transition">Studio GUI</a>
            <a href="#physics" className="hover:text-purple-300 transition">Non-Euclidean Lab</a>
            <a href="#audio" className="hover:text-emerald-300 transition">Audio Center</a>
            <a href="#assets" className="hover:text-sky-300 transition">218 Assets</a>
            <a href="#architecture" className="hover:text-amber-300 transition">CLI & RHI</a>
          </nav>

          <div className="flex items-center gap-2">
            <a
              href={GITHUB_URL}
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-mono text-slate-200 transition"
            >
              <GitBranch className="w-3.5 h-3.5 text-cyan-400" />
              <span>GitHub</span>
              <ExternalLink className="w-3 h-3 text-slate-400" />
            </a>
            <a
              href="#studio"
              className="hidden sm:flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-cyan-400 hover:bg-cyan-300 text-slate-950 text-xs font-mono font-bold transition"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              Try Studio GUI
            </a>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 pt-12 pb-24 space-y-20">
        {/* HERO SECTION */}
        <section className="text-center max-w-4xl mx-auto space-y-6 pt-4">
          <div className="inline-flex flex-wrap items-center justify-center gap-2 px-3.5 py-1.5 rounded-full bg-cyan-950/50 border border-cyan-400/30 text-xs font-mono text-cyan-200">
            <Sparkles className="w-3.5 h-3.5 text-cyan-300" />
            <span>PURE RUST 2024</span>
            <span className="text-slate-600">·</span>
            <span>EUCLIDEAN & NON-EUCLIDEAN RAY TRACING</span>
            <span className="text-slate-600">·</span>
            <span>DLSS · FSR+RCAS · APPLE METAL</span>
          </div>

          <h1 className="text-4xl sm:text-6xl font-display font-bold tracking-tight text-white leading-[1.06]">
            The Unreal-Class Rust 3D Engine{' '}
            <span className="bg-gradient-to-r from-cyan-300 via-sky-300 to-purple-400 bg-clip-text text-transparent">
              Built for LLMs to Build On
            </span>
          </h1>

          <p className="text-base sm:text-lg text-slate-300 max-w-3xl mx-auto leading-relaxed">
            Clone the repo and ship real ray-traced 3D games in minutes — no bloated GUI editor required.
            Powered by unified Euclidean & Non-Euclidean portal geometry, a 3D portal physics engine,
            dynamic colored lighting, 5-bus Audio Center, Level Manager, deterministic playtest CLI, and a
            218-file Starter Content Pack.
          </p>

          {/* Clone Command Bar */}
          <div className="max-w-3xl mx-auto pt-2">
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 p-2 rounded-xl bg-[#070d18] border border-slate-700/80 shadow-2xl">
              <div className="flex-1 flex items-center gap-2.5 px-3 py-2 text-left font-mono text-xs text-cyan-200 overflow-x-auto whitespace-nowrap">
                <Terminal className="w-4 h-4 text-emerald-400 shrink-0" />
                <span>{CLONE_CMD}</span>
              </div>
              <button
                onClick={() => {
                  void navigator.clipboard?.writeText(CLONE_CMD);
                  setCopiedClone(true);
                  setTimeout(() => setCopiedClone(false), 1800);
                }}
                className="shrink-0 flex items-center justify-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-400 hover:bg-cyan-300 text-slate-950 font-mono text-xs font-bold transition cursor-pointer"
              >
                {copiedClone ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedClone ? 'Copied!' : 'Copy Quick-Start'}
              </button>
            </div>
          </div>

          {/* 4 Verified Telemetry Pillars */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 pt-4 text-left">
            {[
              { icon: Box, value: '218 Files', label: 'Starter Content Pack', sub: '40 .glb · 32 PBR · 28 WAV · 6 Levels', color: 'text-cyan-300' },
              { icon: Zap, value: '100.00%', label: 'CPU / GPU Ray Parity', sub: '57,600/57,600 px (<0.00001 delta)', color: 'text-emerald-300' },
              { icon: Cpu, value: '74.4 FPS', label: '1080p High RT + FSR', sub: '51.2 ms shader compile (Blackwell)', color: 'text-purple-300' },
              { icon: Layers, value: '15 Crates', label: 'Zero-Warning Workspace', sub: '#![forbid(unsafe_code)] · 24/24 Tests', color: 'text-amber-300' },
            ].map((s) => (
              <div
                key={s.label}
                className="p-4 rounded-xl bg-slate-950/75 border border-slate-800/90 hover:border-slate-700 transition"
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className={`text-xl font-display font-bold ${s.color}`}>{s.value}</span>
                  <s.icon className="w-4 h-4 text-slate-500" />
                </div>
                <div className="text-xs font-semibold text-white">{s.label}</div>
                <div className="text-[11px] font-mono text-slate-400 mt-0.5">{s.sub}</div>
              </div>
            ))}
          </div>
        </section>

        {/* SECTION 1: INTERACTIVE MANIFOLD STUDIO WEB GUI */}
        <section id="studio" className="scroll-mt-24 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="text-xs font-mono text-cyan-300 uppercase tracking-widest">
                01 · Interactive Engine GUI & Live Ray-Traced Renders
              </span>
              <h2 className="text-2xl sm:text-3xl font-display font-bold text-white mt-1">
                Operate Manifold Engine&apos;s Live HUD, Menus, G-Buffer & Playtester
              </h2>
            </div>
            <p className="text-xs sm:text-sm text-slate-400 max-w-lg">
              Every render below was ray-traced natively by Manifold Engine&apos;s WGSL pipeline. Drag the
              split-screen divider to inspect World Normals & Diffuse GI, open Pause/Settings menus, or run
              the 48-frame deterministic playtest live.
            </p>
          </div>
          <ManifoldStudioGui
            activeLevel={activeLevel}
            onSelectLevel={setActiveLevel}
            busVolumes={busVolumes}
            onSetBusVolume={handleSetBusVolume}
            onTriggerSfx={handleTriggerSfx}
          />
        </section>

        {/* SECTION 2: NON-EUCLIDEAN GEOMETRY & 3D PORTAL PHYSICS LAB */}
        <section id="physics" className="scroll-mt-24 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="text-xs font-mono text-purple-300 uppercase tracking-widest">
                02 · Portal-Aware 3D Physics & Non-Euclidean Topology
              </span>
              <h2 className="text-2xl sm:text-3xl font-display font-bold text-white mt-1">
                Unified Euclidean R³ & Impossible Spaces — One Physics & Ray Pipeline
              </h2>
            </div>
            <p className="text-xs sm:text-sm text-slate-400 max-w-lg">
              Characters jump with coyote time, crates collide & bounce across Möbius seams, swept
              projectiles invert chirality through mirror portals, and radial explosions launch debris.
            </p>
          </div>
          <PortalPhysicsSandbox onTriggerSfx={handleTriggerSfx} />
        </section>

        {/* SECTION 3: LIVE AUDIO CENTER 5-BUS MIXER */}
        <section id="audio" className="scroll-mt-24 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="text-xs font-mono text-emerald-300 uppercase tracking-widest">
                03 · Centralized Audio Center (`manifold-audio`)
              </span>
              <h2 className="text-2xl sm:text-3xl font-display font-bold text-white mt-1">
                5-Bus Submix, Dual-Deck Crossfades & Real Synthesized .WAV Soundtracks
              </h2>
            </div>
            <p className="text-xs sm:text-sm text-slate-400 max-w-lg">
              Wired directly to Manifold Engine&apos;s actual baked `.wav` music tracks and SFX via the
              browser Web Audio API — including sidechain ducking and adaptive AI pursuit music.
            </p>
          </div>
          <AudioCenterMixer
            busVolumes={busVolumes}
            onSetBusVolume={handleSetBusVolume}
            externalSfxTrigger={sfxTrigger}
          />
        </section>

        {/* SECTION 4: 218-FILE STARTER CONTENT & BLUEPRINT INSPECTOR */}
        <section id="assets" className="scroll-mt-24 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="text-xs font-mono text-sky-300 uppercase tracking-widest">
                04 · Unreal-Style Starter Content & Declarative Blueprints
              </span>
              <h2 className="text-2xl sm:text-3xl font-display font-bold text-white mt-1">
                Inspect All 32 PBR Materials, 40 `.glb` Models & TOML Level Rules
              </h2>
            </div>
            <p className="text-xs sm:text-sm text-slate-400 max-w-lg">
              Drop any `.glb` into `assets/meshes/` or custom `_albedo/_normal/_orm.png` into
              `assets/textures/custom/` — Manifold loads, builds SAH BVHs, and ray-traces them automatically.
            </p>
          </div>
          <AssetBlueprintExplorer />
        </section>

        {/* SECTION 5: HEADLESS CLI, MULTI-VENDOR GPU & 15-CRATE ARCHITECTURE */}
        <section id="architecture" className="scroll-mt-24 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="text-xs font-mono text-amber-300 uppercase tracking-widest">
                05 · Headless LLM Tooling & Multi-Vendor RHI
              </span>
              <h2 className="text-2xl sm:text-3xl font-display font-bold text-white mt-1">
                Clone-and-Build Architecture Across Windows, Linux & Apple Silicon
              </h2>
            </div>
          </div>
          <CliArchitectureBench />
        </section>

        {/* FINAL CTA BANNER */}
        <section className="glass-panel rounded-2xl p-8 sm:p-10 text-center border border-cyan-500/25 relative overflow-hidden">
          <div className="absolute inset-0 bg-gradient-to-r from-cyan-500/8 via-transparent to-purple-500/10 pointer-events-none" />
          <div className="relative z-10 max-w-2xl mx-auto space-y-4">
            <h2 className="text-2xl sm:text-4xl font-display font-bold text-white">
              Ready to Build Your Next 3D World?
            </h2>
            <p className="text-sm sm:text-base text-slate-300">
              Clone Manifold Engine from GitHub, point your favorite LLM coding agent at{' '}
              <code className="text-cyan-300">AGENTS.md</code>, and start building ray-traced Euclidean or
              Non-Euclidean games immediately.
            </p>
            <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
              <a
                href={GITHUB_URL}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-cyan-400 hover:bg-cyan-300 text-slate-950 font-mono text-xs sm:text-sm font-bold transition"
              >
                Clone on GitHub
                <ArrowUpRight className="w-4 h-4" />
              </a>
              <a
                href="#studio"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 font-mono text-xs sm:text-sm transition"
              >
                Back to Studio GUI
              </a>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-[#04070d]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs font-mono text-slate-400">
          <div className="flex items-center gap-2.5">
            <img src="/favicon.svg" alt="" className="w-5 h-5" />
            <span>
              <b className="text-slate-200">manifoldengine.dev</b> · Manifold Engine v0.1.0 (MIT / Apache-2.0)
            </span>
          </div>
          <div className="flex items-center gap-5">
            <span>Hosted on Cloudflare Pages</span>
            <a href={GITHUB_URL} target="_blank" rel="noreferrer" className="text-cyan-300 hover:text-cyan-200">
              github.com/BenGoldfeder17/manifold-engine
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
