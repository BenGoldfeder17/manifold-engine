import React, { useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Layers,
  ShieldCheck,
  Terminal,
} from 'lucide-react';
import { HARDWARE_MATRIX, WORKSPACE_CRATES } from '../data/catalog';

const CLI_DEMOS = [
  {
    cmd: 'cargo run -p manifold-cli -- info',
    label: 'info',
    out: `=== Manifold Engine Hardware RHI Discovery ===
Host OS / Arch : windows / aarch64
DLSS NGX Shim  : Not linked in this build (Cross-Vendor WGSL FSR/TSR + RCAS Active)
  [0] NVIDIA RTX Spark N1X | Vendor: NVIDIA (0x10DE) | Backend: Vulkan | HW RayQuery: true | Recommended: FSR/TSR + RCAS (DLSS w/ --features dlss)
  [1] NVIDIA RTX Spark N1X | Vendor: NVIDIA (0x10DE) | Backend: Dx12   | HW RayQuery: true | Recommended: Native NVIDIA DLSS NGX`,
  },
  {
    cmd: 'cargo run -p manifold-cli -- levels validate',
    label: 'levels validate',
    out: `  [OK]   euclidean_facility         | cells=65  | reachable=62  | euclidean=true  | exit_steps=12
  [OK]   scifi_reactor_station      | cells=55  | reachable=54  | euclidean=true  | exit_steps=12
  [OK]   medieval_arcane_sanctum    | cells=55  | reachable=55  | euclidean=false | exit_steps=6
  [OK]   classical_marble_museum    | cells=65  | reachable=64  | euclidean=true  | exit_steps=12
  [OK]   industrial_warehouse_yard  | cells=50  | reachable=48  | euclidean=true  | exit_steps=9
  [OK]   non_euclidean_backrooms    | cells=29  | reachable=29  | euclidean=false | exit_steps=4
All 6 registered levels in LevelManager passed validation.`,
  },
  {
    cmd: 'cargo run -p manifold-cli -- playtest --script assets/playtests/smoke_test.toml',
    label: 'playtest',
    out: `{
  "name": "Helios Reactor Physics & Keycard Rule Smoke Playtest",
  "passed": true,
  "total_frames": 48,
  "peak_jump_z": 0.5914795,
  "final_cell": 5,
  "final_health": 100.0,
  "collected_items": ["clearance_card"],
  "open_doors": ["medbay_bulkhead"],
  "recorded_events": ["PlayerJumped", "PlayerFired", "ActorInteracted:clearance_card", "DoorOpened:medbay_bulkhead"],
  "failures": []
}`,
  },
  {
    cmd: 'cargo run -p manifold-cli -- agree --archetype backrooms',
    label: 'agree (CPU vs GPU)',
    out: `CPU/GPU Primary Ray Parity on 'NVIDIA RTX Spark N1X' [Vulkan]:
  57600/57600 pixels matched (100.00%), max matched distance delta = 0.00001 cells`,
  },
  {
    cmd: 'cargo run -p manifold-cli -- bench --size 1920x1080 --frames 30',
    label: 'bench (1080p RT)',
    out: `Benchmark (1920x1080, High RT + FSR/TSR + RCAS, 30 frames) on NVIDIA RTX Spark N1X [Vulkan]:
  Shader compile : 51.2 ms
  Avg frame time : 13.44 ms (74.4 FPS)`,
  },
  {
    cmd: 'cargo run -p manifold-cli -- new my-sci-fi-game --mode non_euclidean',
    label: 'new <game>',
    out: `Scaffolded new Manifold game 'my-sci-fi-game' (non_euclidean) at 'games/my-sci-fi-game'
  + games/my-sci-fi-game/Cargo.toml
  + games/my-sci-fi-game/levels/main_level.toml
  + games/my-sci-fi-game/src/main.rs (wired to LevelManager, AudioCenter, Physics & UI)`,
  },
];

export const CliArchitectureBench: React.FC = () => {
  const [activeCli, setActiveCli] = useState(2);
  const [crateFilter, setCrateFilter] = useState<string>('All');
  const [copied, setCopied] = useState(false);

  const cur = CLI_DEMOS[activeCli];
  const layers = ['All', 'Core', 'Simulation', 'Rendering', 'Media & UI', 'Apps'];
  const visibleCrates = WORKSPACE_CRATES.filter(
    (c) => crateFilter === 'All' || c.layer === crateFilter
  );

  return (
    <div className="space-y-8">
      {/* Headless LLM CLI Simulator */}
      <div className="glass-panel rounded-2xl overflow-hidden border border-cyan-500/20">
        <div className="px-5 py-4 bg-[#070d18] border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-mono text-cyan-300 uppercase tracking-wider">
              <Terminal className="w-4 h-4" />
              Headless LLM Developer Workflow (`manifold` CLI)
            </div>
            <h3 className="text-xl font-display font-bold text-white mt-0.5">
              Zero GUI Editor Required — Validate, Playtest & Inspect Headlessly
            </h3>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {CLI_DEMOS.map((d, i) => (
              <button
                key={d.label}
                onClick={() => setActiveCli(i)}
                className={`px-2.5 py-1 rounded-lg text-xs font-mono transition cursor-pointer ${
                  activeCli === i
                    ? 'bg-cyan-500/25 text-cyan-100 border border-cyan-400/50'
                    : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200'
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>
        </div>

        <div className="p-5 bg-[#04070e] font-mono text-xs space-y-3">
          <div className="flex items-center justify-between gap-2 px-3.5 py-2.5 rounded-lg bg-slate-950 border border-slate-800">
            <div className="truncate">
              <span className="text-emerald-400 mr-2">$</span>
              <span className="text-cyan-200">{cur.cmd}</span>
            </div>
            <button
              onClick={() => {
                void navigator.clipboard?.writeText(cur.cmd);
                setCopied(true);
                setTimeout(() => setCopied(false), 1600);
              }}
              className="shrink-0 flex items-center gap-1 px-2 py-1 rounded bg-slate-900 hover:bg-slate-800 text-[11px] text-slate-300 cursor-pointer"
            >
              {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
              {copied ? 'Copied' : 'Copy'}
            </button>
          </div>
          <pre className="p-4 rounded-lg bg-[#060b16] border border-slate-800/80 text-slate-200 overflow-x-auto leading-relaxed">
            {cur.out}
          </pre>
        </div>
      </div>

      {/* Multi-Vendor GPU & Upscaling Matrix */}
      <div className="glass-panel rounded-2xl p-5 border border-slate-800">
        <div className="flex items-center gap-2 text-xs font-mono text-amber-300 uppercase tracking-wider mb-1">
          <Cpu className="w-4 h-4" />
          Cross-Vendor Multi-GPU & Upscaling RHI (`wgpu` + WGSL)
        </div>
        <h3 className="text-xl font-display font-bold text-white mb-4">
          Runs Everywhere: NVIDIA DLSS · AMD FSR+RCAS · Apple Silicon Metal · Intel
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
          {HARDWARE_MATRIX.map((hw) => (
            <div
              key={hw.vendor}
              className="p-4 rounded-xl bg-slate-950/75 border border-slate-800 flex flex-col justify-between space-y-3"
            >
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-display font-bold text-white">{hw.vendor}</span>
                  <span className="px-2 py-0.5 rounded bg-cyan-500/15 border border-cyan-400/30 text-[10px] font-mono text-cyan-200">
                    {hw.badge}
                  </span>
                </div>
                <div className="text-[11px] font-mono text-slate-400">{hw.architectures}</div>
                <div className="text-xs text-slate-300 pt-1">{hw.upscaler}</div>
              </div>
              <div className="pt-2.5 border-t border-slate-800/90 space-y-1 text-[11px] font-mono">
                <div className="text-slate-400">Backends: <span className="text-white">{hw.backends}</span></div>
                <div className="text-emerald-300">{hw.status}</div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* 15-Crate Modular Rust Workspace */}
      <div className="glass-panel rounded-2xl p-5 border border-slate-800">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <div className="flex items-center gap-2 text-xs font-mono text-purple-300 uppercase tracking-wider mb-1">
              <Layers className="w-4 h-4" />
              15-Crate Pure-Rust Workspace (`#![forbid(unsafe_code)]`)
            </div>
            <h3 className="text-xl font-display font-bold text-white">
              Modular Engine Architecture — Zero Bloat, Strict Safety
            </h3>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {layers.map((l) => (
              <button
                key={l}
                onClick={() => setCrateFilter(l)}
                className={`px-2.5 py-1 rounded-lg text-xs font-mono transition cursor-pointer ${
                  crateFilter === l
                    ? 'bg-purple-500/25 text-purple-100 border border-purple-400/50'
                    : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200'
                }`}
              >
                {l}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {visibleCrates.map((c) => (
            <div
              key={c.name}
              className="p-3.5 rounded-xl bg-slate-950/75 border border-slate-800 hover:border-purple-400/40 transition flex flex-col justify-between gap-3"
            >
              <div>
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="text-sm font-mono font-bold text-cyan-200">{c.name}</span>
                  <span className="inline-flex items-center gap-1 text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/25">
                    <ShieldCheck className="w-3 h-3" />
                    {c.unsafeCode}
                  </span>
                </div>
                <p className="text-xs text-slate-300 leading-relaxed">{c.role}</p>
              </div>
              <div className="flex flex-wrap gap-1">
                {c.highlights.map((h) => (
                  <span
                    key={h}
                    className="px-2 py-0.5 rounded bg-slate-900 text-[10px] font-mono text-slate-300 border border-slate-800"
                  >
                    {h}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
