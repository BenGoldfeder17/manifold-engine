import { useState } from 'react';
import {
  ArrowDown,
  ArrowUpRight,
  Check,
  Copy,
  Terminal,
} from 'lucide-react';
import { LEVELS, type LevelInfo } from './data/catalog';
import { Reveal, useScrollMetrics } from './components/Reveal';
import { StudioShowcase } from './components/StudioShowcase';
import { MinimalPortalLab } from './components/MinimalPortalLab';
import { MinimalAudioStage } from './components/MinimalAudioStage';
import { PbrMarqueeExplorer } from './components/PbrMarqueeExplorer';
import { AssetForge } from './components/AssetForge';
import { LegalLinks } from './legal/LegalPage';

const GITHUB_URL = 'https://github.com/BenGoldfeder17/manifold-engine';
const CLONE_CMD = 'git clone https://github.com/BenGoldfeder17/manifold-engine.git && cd manifold-engine && cargo run -p euclidean-starter';

const CLI_SNIPPETS = [
  {
    id: 'asset-forge',
    label: 'make asset',
    cmd: 'cargo run -p manifold-cli -- make mesh aether_crystal --template crystal --color "#38ccf8" --accent gold',
    out: `Created 3D mesh 'aether_crystal' (template=crystal, 344 tris, animated=true, height=0.92 cells)
  Recipe : assets/recipes/meshes/aether_crystal.toml
  Binary : assets/meshes/aether_crystal.glb
  Next   : edit recipe TOML & run \`manifold asset build\`, or \`manifold asset preview aether_crystal\``,
  },
  {
    id: 'physics-playtest',
    label: 'physics playtest',
    cmd: 'cargo run -p manifold-cli -- playtest --script assets/playtests/physics_proving_playtest.toml',
    out: `{ "passed": true, "total_frames": 57, "peak_jump_z": 1.407, "npcs_count": 3,
  "constraints_count": 3, "jump_pad_triggered": true, "water_entered": true,
  "talked_npcs": ["npc_cmdr_sato"], "collected_items": ["grapple_pickup"], "failures": [] }`,
  },
  {
    id: 'npc-playtest',
    label: 'npc playtest',
    cmd: 'cargo run -p manifold-cli -- playtest --script assets/playtests/npc_quest_playtest.toml',
    out: `{ "passed": true, "total_frames": 39, "npcs_count": 6,
  "talked_npcs": ["npc_dr_vance"], "completed_quests": ["citadel_data_core"],
  "collected_items": ["archive_data_core", "citadel_passkey"], "open_doors": ["bazaar_gate"], "failures": [] }`,
  },
  {
    id: 'validate',
    label: 'levels validate',
    cmd: 'cargo run -p manifold-cli -- levels validate',
    out: `[OK] physics_proving_grounds (97 cells · Force Fields & Joints) · [OK] zen_garden_sanctuary (87 cells)
[OK] nexus_citadel_hub (70 cells · 6 NPCs) · [OK] arctic_anomaly_observatory (50 cells) · [OK] scifi_reactor_station
All 10 registered levels in LevelManager passed validation.`,
  },
  {
    id: 'agree',
    label: 'agree',
    cmd: 'cargo run -p manifold-cli -- agree --blueprint assets/levels/physics_proving_grounds.toml',
    out: `CPU/GPU Primary Ray Parity [Vulkan]: 57600/57600 pixels matched (100.00%)
Max matched distance delta = 0.00003 cells`,
  },
  {
    id: 'bench',
    label: 'bench',
    cmd: 'cargo run -p manifold-cli -- bench --size 1920x1080 --frames 30',
    out: `1920x1080 High RT + FSR/TSR + RCAS (NVIDIA RTX Spark N1X · Vulkan)
Ultra shader compile: 24.9 ms  ·  Avg frame: 9.04 ms (110.6 FPS)`,
  },
];

export function App() {
  const { scrollY, progress } = useScrollMetrics();
  const [activeLevel, setActiveLevel] = useState<LevelInfo>(LEVELS[0]);
  const [masterVolume, setMasterVolume] = useState(0.8);
  const [sfxTrigger, setSfxTrigger] = useState<{ slug: string; seq: number } | null>(null);
  const [activeCli, setActiveCli] = useState(0);
  const [copied, setCopied] = useState(false);

  const triggerSfx = (slug: string) => {
    setSfxTrigger((prev) => ({ slug, seq: (prev?.seq ?? 0) + 1 }));
  };

  // Smooth scroll-linked hero parallax transforms
  const heroScale = 1 + Math.min(scrollY * 0.00022, 0.16);
  const heroShiftY = Math.min(scrollY * 0.22, 160);
  const heroContentOpacity = Math.max(0, 1 - scrollY / 520);
  const navSolid = scrollY > 40;

  const cli = CLI_SNIPPETS[activeCli];

  return (
    <div className="min-h-screen bg-[#030509] text-slate-100 selection:bg-sky-400/30 selection:text-white">
      {/* Ultra-Thin Reading Progress Bar */}
      <div className="fixed top-0 inset-x-0 h-[2px] z-[60] pointer-events-none bg-white/[0.04]">
        <div
          className="h-full bg-gradient-to-r from-sky-400 via-cyan-300 to-white origin-left"
          style={{ transform: `scaleX(${progress})` }}
        />
      </div>

      {/* Whisper-Clean Floating Header */}
      <header
        className={`fixed top-0 inset-x-0 z-50 transition-all duration-500 ${
          navSolid
            ? 'bg-[#030509]/80 backdrop-blur-xl border-b border-white/[0.07]'
            : 'bg-transparent border-b border-transparent'
        }`}
      >
        <div className="max-w-6xl mx-auto px-6 h-16 flex items-center justify-between">
          <a href="#" className="flex items-center gap-2.5">
            <img src="/favicon.svg" alt="" className="w-7 h-7" />
            <span className="font-display font-bold text-sm tracking-tight text-white">
              MANIFOLD
            </span>
          </a>

          <nav className="hidden md:flex items-center gap-8 text-xs text-slate-400">
            <a href="#studio" className="hover:text-white transition">Studio</a>
            <a href="#physics" className="hover:text-white transition">Physics</a>
            <a href="#audio" className="hover:text-white transition">Audio</a>
            <a href="#assets" className="hover:text-white transition">Assets</a>
            <a href="#forge" className="hover:text-white transition">Asset Forge</a>
            <a href="#hardware" className="hover:text-white transition">RHI & CLI</a>
          </nav>

          <a
            href={GITHUB_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-white text-slate-950 hover:bg-slate-200 text-xs font-semibold transition"
          >
            GitHub
            <ArrowUpRight className="w-3.5 h-3.5" />
          </a>
        </div>
      </header>

      {/* FULL-BLEED CINEMATIC PARALLAX HERO */}
      <section className="relative min-h-[96vh] flex items-center justify-center overflow-hidden">
        {/* Parallax Ray-Traced Backdrop */}
        <div
          className="absolute inset-0 will-change-transform"
          style={{
            transform: `translate3d(0, ${heroShiftY}px, 0) scale(${heroScale})`,
          }}
        >
          <img
            src="/renders/scifi_reactor_station.png"
            alt="Manifold Engine real-time ray-traced scene"
            className="w-full h-full object-cover opacity-50"
          />
        </div>

        {/* Studio Vignette Gradient */}
        <div className="absolute inset-0 bg-gradient-to-b from-[#030509]/70 via-[#030509]/50 to-[#030509]" />
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,rgba(56,189,248,0.12)_0%,rgba(3,5,9,0.75)_72%)]" />

        {/* Centered Monumental Typography */}
        <div
          className="relative z-10 max-w-4xl mx-auto px-6 text-center space-y-7 pt-16 will-change-transform"
          style={{
            opacity: heroContentOpacity,
            transform: `translate3d(0, ${scrollY * 0.12}px, 0)`,
          }}
        >
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white/[0.06] backdrop-blur-md border border-white/10 text-[11px] font-mono text-slate-200">
            <span className="w-1.5 h-1.5 rounded-full bg-sky-400" />
            MANIFOLD ENGINE v0.1 · PURE RUST
          </div>

          <h1 className="text-5xl sm:text-7xl lg:text-[5.25rem] font-display font-bold text-white leading-[0.98] tracking-[-0.04em]">
            Ray-Traced Worlds.
            <br />
            <span className="bg-gradient-to-b from-white via-slate-200 to-slate-500 bg-clip-text text-transparent">
              Built for LLMs.
            </span>
          </h1>

          <p className="text-base sm:text-xl text-slate-300 max-w-2xl mx-auto font-normal leading-relaxed">
            An Unreal-inspired Rust 3D game engine uniting Euclidean &amp; Non-Euclidean geometry,
            advanced portal-aware 3D physics (force fields, buoyancy, joints &amp; stacking),
            live NPCs &amp; branching quests, multi-vendor ray tracing, and 836 starter assets — zero GUI editor required.
          </p>

          <div className="flex flex-wrap items-center justify-center gap-3.5 pt-2">
            <a
              href={GITHUB_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-7 py-3.5 rounded-full bg-white hover:bg-slate-200 text-slate-950 text-sm font-semibold transition shadow-[0_0_40px_rgba(255,255,255,0.2)]"
            >
              Clone on GitHub
              <ArrowUpRight className="w-4 h-4" />
            </a>
            <a
              href="#studio"
              className="inline-flex items-center gap-2 px-7 py-3.5 rounded-full bg-white/[0.07] hover:bg-white/[0.14] backdrop-blur-md border border-white/15 text-white text-sm font-medium transition"
            >
              Interactive Studio
            </a>
          </div>
        </div>

        {/* Gentle Scroll Cue */}
        <a
          href="#studio"
          style={{ opacity: Math.max(0, 1 - scrollY / 220) }}
          className="absolute bottom-8 left-1/2 -translate-x-1/2 flex flex-col items-center gap-2 text-[11px] font-mono text-slate-400 hover:text-white transition"
        >
          <span>SCROLL</span>
          <ArrowDown className="w-4 h-4 animate-bounce" />
        </a>
      </section>

      {/* MAIN EDITORIAL FLOW */}
      <main className="relative z-10">
        {/* ACT I: MUSEUM-GRADE INTERACTIVE ENGINE GUI */}
        <section id="studio" className="max-w-6xl mx-auto px-6 py-28 sm:py-36 scroll-mt-12 space-y-12">
          <Reveal className="max-w-2xl space-y-4">
            <div className="text-xs font-mono text-sky-400 uppercase tracking-[0.2em]">
              01 · Live Engine Viewport, NPCs &amp; Glassmorphic GUI
            </div>
            <h2 className="text-3xl sm:text-5xl font-display font-bold text-white leading-[1.06]">
              Real GPU ray tracing. Portal-aware NPCs &amp; native Rust UI.
            </h2>
            <p className="text-base text-slate-400 leading-relaxed">
              Every frame below was captured natively by Manifold&apos;s WGSL ray tracer and pure-Rust
              glassmorphic UI compositor. Switch between all 10 worlds — including the new Kinetic Physics
              Proving Grounds and Sakura Zen Sanctuary — inspect NPC dialogue, or compare live G-buffers.
            </p>
          </Reveal>

          <Reveal delayMs={120}>
            <StudioShowcase
              activeLevel={activeLevel}
              onSelectLevel={setActiveLevel}
              masterVolume={masterVolume}
              onMasterVolumeChange={setMasterVolume}
              onTriggerSfx={triggerSfx}
            />
          </Reveal>
        </section>

        {/* OPEN MONUMENT METRICS STRIP (NO HEAVY CARDS) */}
        <section className="border-y border-white/[0.06] bg-white/[0.012]">
          <div className="max-w-6xl mx-auto px-6 py-20 grid grid-cols-2 lg:grid-cols-4 gap-10">
            {[
              ['100.00%', 'CPU / GPU Primary Ray Parity'],
              ['110.6 FPS', '1080p High RT · 25 ms Ultra Compile'],
              ['836 Files', '200 GLB · 128 PBR · 64 WAV · 20 NPCs'],
              ['15 Crates', 'Pure Rust · #![forbid(unsafe_code)]'],
            ].map(([num, label], i) => (
              <Reveal key={label} delayMs={i * 80} className="space-y-1.5">
                <div className="text-3xl sm:text-4xl font-display font-bold text-white tracking-tight">
                  {num}
                </div>
                <div className="text-xs text-slate-400">{label}</div>
              </Reveal>
            ))}
          </div>
        </section>

        {/* ACT II: GEOMETRY & 3D PORTAL PHYSICS */}
        <section id="physics" className="max-w-6xl mx-auto px-6 py-28 sm:py-36 scroll-mt-12">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-16 items-center">
            <Reveal className="lg:col-span-5 space-y-6">
              <div className="text-xs font-mono text-sky-400 uppercase tracking-[0.2em]">
                02 · Advanced Portal-Aware 3D Physics
              </div>
              <h2 className="text-3xl sm:text-5xl font-display font-bold text-white leading-[1.06]">
                Force fields, buoyancy &amp; impossible geometry.
              </h2>
              <p className="text-base text-slate-400 leading-relaxed">
                Every material drives real physical friction, bounce, and drag — from glacier ice
                slides and trampoline launch pads to Archimedes water buoyancy, 0.25G gravity zones,
                portal-crossing ropes &amp; springs, 3D rigid-body crate stacking, and fracture debris.
              </p>
              <ul className="space-y-2.5 pt-2 text-sm text-slate-300">
                <li className="flex items-center gap-3">
                  <span className="w-1.5 h-1.5 rounded-full bg-sky-400" />
                  128-material surface physics, wall-jump, double-jump &amp; power-slide
                </li>
                <li className="flex items-center gap-3">
                  <span className="w-1.5 h-1.5 rounded-full bg-sky-400" />
                  Portal-aware Force Fields (0G, Buoyancy, Wind, Vortex, Jump Pads)
                </li>
                <li className="flex items-center gap-3">
                  <span className="w-1.5 h-1.5 rounded-full bg-sky-400" />
                  3D crate stacking, sleeping, CCD, ropes/springs &amp; shatter debris
                </li>
              </ul>
            </Reveal>

            <Reveal delayMs={140} className="lg:col-span-7">
              <MinimalPortalLab onTriggerSfx={triggerSfx} />
            </Reveal>
          </div>
        </section>

        {/* ACT III: LIVE AUDIO CENTER */}
        <section id="audio" className="max-w-6xl mx-auto px-6 py-28 sm:py-36 scroll-mt-12 border-t border-white/[0.06]">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-16 items-center">
            <Reveal delayMs={120} className="lg:col-span-7 order-2 lg:order-1">
              <MinimalAudioStage
                masterVolume={masterVolume}
                onMasterVolumeChange={setMasterVolume}
                externalSfxTrigger={sfxTrigger}
              />
            </Reveal>

            <Reveal className="lg:col-span-5 order-1 lg:order-2 space-y-6">
              <div className="text-xs font-mono text-sky-400 uppercase tracking-[0.2em]">
                03 · Audio Center
              </div>
              <h2 className="text-3xl sm:text-5xl font-display font-bold text-white leading-[1.06]">
                Sound that travels through portals.
              </h2>
              <p className="text-base text-slate-400 leading-relaxed">
                Five submix buses, sidechain ducking and portal-aware spatial playback. Bring your own
                score in TOML: music states that switch on the beat or the bar, stems that follow
                gameplay parameters, stingers, and a sound palette that re-skins every engine sound.
                Ships with 64 `.wav` tracks and effects (music, physics foley, NPC voices) you can
                audition right here.
              </p>
              <div className="pt-2 flex flex-wrap gap-2 text-xs font-mono text-slate-400">
                {['Master', 'Music', 'Ambience', 'Spatial SFX', 'UI'].map((b) => (
                  <span key={b} className="px-3 py-1 rounded-full border border-white/[0.08] bg-white/[0.02]">
                    {b}
                  </span>
                ))}
              </div>
            </Reveal>
          </div>
        </section>

        {/* ACT IV: 836 STARTER ASSETS MARQUEE */}
        <section id="assets" className="py-28 sm:py-36 scroll-mt-12 border-t border-white/[0.06] space-y-12">
          <div className="max-w-6xl mx-auto px-6">
            <Reveal className="max-w-2xl space-y-4">
              <div className="text-xs font-mono text-sky-400 uppercase tracking-[0.2em]">
                04 · 836-File Starter Content Pack
              </div>
              <h2 className="text-3xl sm:text-5xl font-display font-bold text-white leading-[1.06]">
                200 models, 128 PBR materials &amp; 20 NPCs ready out of the box.
              </h2>
              <p className="text-base text-slate-400 leading-relaxed">
                Click any of the 128 baked PBR materials below to inspect its Albedo, Normal, and ORM
                maps, browse all 200 `.glb` meshes (including 24 animated NPCs/creatures, 16 vehicles
                &amp; mechs, 16 weapons/gear) &amp; 20 reusable NPC templates, or inspect live physics TOML.
              </p>
            </Reveal>
          </div>

          <Reveal delayMs={100}>
            <PbrMarqueeExplorer />
          </Reveal>

          {/* UNIVERSAL 1-COMMAND ASSET FORGE */}
          <div id="forge" className="max-w-6xl mx-auto px-6 pt-14 scroll-mt-20 space-y-8">
            <Reveal className="max-w-2xl space-y-3">
              <div className="text-xs font-mono text-sky-400 uppercase tracking-[0.2em]">
                04B · Universal Asset Forge
              </div>
              <h3 className="text-2xl sm:text-4xl font-display font-bold text-white leading-[1.08]">
                Make any new asset in one command — or one TOML file.
              </h3>
              <p className="text-sm sm:text-base text-slate-400 leading-relaxed">
                Compose animated 3D `.glb` models, bake seamless PBR textures from patterns or any
                single photo, synthesize `.wav` SFX &amp; music, auto-rig NPCs, or scaffold validated
                worlds — then inspect them with an instant GPU ray-traced studio preview.
              </p>
            </Reveal>

            <Reveal delayMs={120}>
              <AssetForge />
            </Reveal>
          </div>
        </section>

        {/* ACT V: MULTI-VENDOR HARDWARE & HEADLESS LLM CLI */}
        <section id="hardware" className="max-w-6xl mx-auto px-6 py-28 sm:py-36 scroll-mt-12 border-t border-white/[0.06] space-y-14">
          <Reveal className="max-w-2xl space-y-4">
            <div className="text-xs font-mono text-sky-400 uppercase tracking-[0.2em]">
              05 · Multi-Vendor RHI &amp; Headless CLI
            </div>
            <h2 className="text-3xl sm:text-5xl font-display font-bold text-white leading-[1.06]">
              Every GPU. Zero editor overhead.
            </h2>
            <p className="text-base text-slate-400 leading-relaxed">
              Native DX12, Vulkan, and Apple Metal built cleanly on `wgpu`. LLMs validate topology,
              run scripted physics playtests, and capture G-buffer renders directly from the terminal.
            </p>
          </Reveal>

          {/* Clean Minimal 4-Tile Hardware Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              { name: 'NVIDIA RTX', api: 'DX12 · Vulkan', detail: 'Native DLSS Super Resolution & DLAA (NGX) + WGSL TSR fallback.' },
              { name: 'AMD Radeon', api: 'Vulkan · DX12', detail: 'Cross-vendor WGSL FSR/TSR temporal upscaler + FidelityFX RCAS.' },
              { name: 'Apple Silicon', api: 'Metal Native', detail: 'M1–M4+ Metal TSR within strict 32B/sample tile memory limits.' },
              { name: 'Intel Arc / Xe', api: 'Vulkan · DX12', detail: '100% compliant with universal wgpu::Limits::default() (8 storage buffers).' },
            ].map((hw, i) => (
              <Reveal key={hw.name} delayMs={i * 70}>
                <div className="h-full surface-card rounded-2xl p-6 space-y-3">
                  <div className="text-xs font-mono text-sky-400">{hw.api}</div>
                  <div className="text-lg font-display font-bold text-white">{hw.name}</div>
                  <p className="text-xs text-slate-400 leading-relaxed">{hw.detail}</p>
                </div>
              </Reveal>
            ))}
          </div>

          {/* Single Ultra-Clean CLI Preview Card */}
          <Reveal delayMs={120}>
            <div className="surface-card rounded-3xl overflow-hidden">
              <div className="px-6 py-4 border-b border-white/[0.06] flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
                  <Terminal className="w-4 h-4 text-sky-400" />
                  <span>manifold-cli</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {CLI_SNIPPETS.map((s, i) => (
                    <button
                      key={s.id}
                      onClick={() => setActiveCli(i)}
                      className={`px-3 py-1 rounded-full text-xs font-mono transition cursor-pointer ${
                        activeCli === i
                          ? 'bg-white text-slate-950 font-semibold'
                          : 'text-slate-400 hover:text-white bg-white/[0.03]'
                      }`}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="p-6 font-mono text-xs space-y-3 bg-[#04070e]">
                <div className="text-sky-300">
                  <span className="text-slate-500 mr-2">$</span>
                  {cli.cmd}
                </div>
                <pre className="text-slate-300 leading-relaxed overflow-x-auto">{cli.out}</pre>
              </div>
            </div>
          </Reveal>
        </section>

        {/* FINALE CTA */}
        <section className="max-w-4xl mx-auto px-6 py-32 text-center space-y-8 border-t border-white/[0.06]">
          <Reveal className="space-y-5">
            <h2 className="text-4xl sm:text-6xl font-display font-bold text-white tracking-tight">
              Clone. Prompt. Ship.
            </h2>
            <p className="text-base text-slate-400 max-w-xl mx-auto">
              Point your LLM coding agent at <code className="text-slate-200">AGENTS.md</code> and
              start building ray-traced 3D games in pure Rust today.
            </p>
          </Reveal>

          <Reveal delayMs={100}>
            <div className="max-w-2xl mx-auto flex flex-col sm:flex-row items-center gap-2 p-2 rounded-2xl surface-card">
              <div className="flex-1 px-4 py-2 text-left font-mono text-xs text-slate-300 overflow-x-auto whitespace-nowrap w-full">
                {CLONE_CMD}
              </div>
              <button
                onClick={() => {
                  void navigator.clipboard?.writeText(CLONE_CMD);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1600);
                }}
                className="shrink-0 w-full sm:w-auto inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl bg-white hover:bg-slate-200 text-slate-950 text-xs font-semibold transition cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied' : 'Copy Command'}
              </button>
            </div>
          </Reveal>
        </section>
      </main>

      {/* Whisper-Quiet Footer */}
      <footer className="border-t border-white/[0.06]">
        <div className="max-w-6xl mx-auto px-6 py-10 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <div className="flex items-center gap-2.5">
            <img src="/favicon.svg" alt="" className="w-5 h-5 opacity-80" />
            <span>manifoldengine.dev · MIT / Apache-2.0</span>
          </div>
          <LegalLinks />
          <a
            href={GITHUB_URL}
            target="_blank"
            rel="noreferrer"
            className="hover:text-white transition font-mono"
          >
            github.com/BenGoldfeder17/manifold-engine
          </a>
        </div>
      </footer>
    </div>
  );
}

export default App;
