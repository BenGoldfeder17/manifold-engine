import React, { useEffect, useState } from 'react';
import {
  Box,
  Check,
  Code2,
  Copy,
  FileCode2,
  Package,
  Palette,
  Search,
  Sparkles,
} from 'lucide-react';
import {
  LEVELS,
  MATERIAL_CATALOG,
  MESH_CATALOG,
  type MaterialAssetInfo,
} from '../data/catalog';

type Tab = 'materials' | 'meshes' | 'blueprints';

const TOML_FILES = [
  { id: 'scifi_reactor_station', label: 'scifi_reactor_station.toml', url: '/starter/levels/scifi_reactor_station.toml', note: 'Dynamic lights + locked bulkhead door + declarative keycard rule' },
  { id: 'medieval_arcane_sanctum', label: 'medieval_arcane_sanctum.toml', url: '/starter/levels/medieval_arcane_sanctum.toml', note: 'Hybrid Non-Euclidean TARDIS vault + torchlights + arcane crystals' },
  { id: 'non_euclidean_backrooms', label: 'non_euclidean_backrooms.toml', url: '/starter/levels/non_euclidean_backrooms.toml', note: 'Möbius mirror flip portals + VHS profile + Stalker AI' },
  { id: 'controls', label: 'config/controls.toml', url: '/starter/config/controls.toml', note: '19 remappable keyboard/mouse/gamepad semantic actions' },
  { id: 'smoke_test', label: 'playtests/smoke_test.toml', url: '/starter/playtests/smoke_test.toml', note: 'Deterministic 48-frame LLM playtest script with assertions' },
];

export const AssetBlueprintExplorer: React.FC = () => {
  const [tab, setTab] = useState<Tab>('materials');
  const [selectedMat, setSelectedMat] = useState<MaterialAssetInfo>(MATERIAL_CATALOG[28]); // scifi_hull
  const [meshSearch, setMeshSearch] = useState('');
  const [meshCategory, setMeshCategory] = useState<string>('All');
  const [selectedToml, setSelectedToml] = useState(TOML_FILES[0]);
  const [tomlSource, setTomlSource] = useState<string>('# Loading starter blueprint...');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    if (tab !== 'blueprints') return;
    let cancelled = false;
    setTomlSource(`# Fetching ${selectedToml.label}...`);
    fetch(selectedToml.url)
      .then((r) => (r.ok ? r.text() : '# Failed to load file'))
      .then((txt) => {
        if (!cancelled) setTomlSource(txt);
      })
      .catch(() => {
        if (!cancelled) setTomlSource('# Unable to fetch TOML file');
      });
    return () => {
      cancelled = true;
    };
  }, [tab, selectedToml]);

  const copyText = (id: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1800);
  };

  const meshCategories = [
    'All',
    'Sci-Fi',
    'Architectural',
    'Industrial',
    'Office & Liminal',
    'Fantasy & Dungeon',
    'Nature & Pawns',
  ];

  const filteredMeshes = MESH_CATALOG.filter((m) => {
    const catOk = meshCategory === 'All' || m.category === meshCategory;
    const q = meshSearch.trim().toLowerCase();
    const qOk = !q || m.id.includes(q) || m.description.toLowerCase().includes(q);
    return catOk && qOk;
  });

  return (
    <div className="glass-panel rounded-2xl p-5 border border-sky-500/20">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-sky-300 uppercase tracking-wider mb-1">
            <Package className="w-4 h-4" />
            218-File Unreal-Style Starter Content Pack (`assets/`)
          </div>
          <h3 className="text-xl font-display font-bold text-white">
            Explore Baked PBR Textures, 40 `.glb` Models & Live TOML Blueprints
          </h3>
        </div>

        <div className="flex flex-wrap gap-1.5 bg-slate-950/90 p-1 rounded-xl border border-slate-800">
          {(
            [
              ['materials', '32 PBR Materials (96 Maps)', Palette],
              ['meshes', '40 .GLB 3D Models', Box],
              ['blueprints', 'Live TOML Blueprints', FileCode2],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono transition cursor-pointer ${
                tab === id
                  ? 'bg-sky-500/25 text-sky-100 border border-sky-400/50'
                  : 'text-slate-400 hover:text-slate-200 border border-transparent'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: 32 PBR Materials with Live Albedo / Normal / ORM Inspection */}
      {tab === 'materials' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-7 grid grid-cols-4 sm:grid-cols-8 gap-2">
            {MATERIAL_CATALOG.map((mat) => {
              const active = mat.id === selectedMat.id;
              return (
                <button
                  key={mat.slug}
                  onClick={() => setSelectedMat(mat)}
                  title={`${mat.slug} (ID ${mat.id})`}
                  className={`group relative rounded-lg overflow-hidden border transition cursor-pointer aspect-square ${
                    active
                      ? 'border-cyan-300 ring-2 ring-cyan-400/50 scale-[1.03] z-10'
                      : 'border-slate-800 hover:border-slate-600'
                  }`}
                >
                  <img
                    src={`/starter/textures/${mat.slug}_albedo.png`}
                    alt={mat.slug}
                    loading="lazy"
                    className="w-full h-full object-cover"
                  />
                  <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/90 via-black/60 to-transparent px-1 py-0.5 text-[9px] font-mono text-slate-200 truncate">
                    {mat.slug}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Right Tri-Channel PBR Inspector */}
          <div className="lg:col-span-5 rounded-xl bg-[#050913] border border-slate-800 p-4 flex flex-col justify-between space-y-4">
            <div>
              <div className="flex items-center justify-between gap-2 mb-3">
                <div>
                  <span className="text-[11px] font-mono text-cyan-300">
                    MATERIAL #{String(selectedMat.id).padStart(2, '0')} · {selectedMat.category.toUpperCase()}
                  </span>
                  <h4 className="text-lg font-display font-bold text-white">{selectedMat.slug}</h4>
                </div>
                <button
                  onClick={() => copyText(selectedMat.slug, `wall_mat = "${selectedMat.slug}"`)}
                  className="flex items-center gap-1 px-2.5 py-1 rounded bg-slate-900 hover:bg-slate-800 border border-slate-700 text-[11px] font-mono text-slate-200 cursor-pointer"
                >
                  {copiedId === selectedMat.slug ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                  Copy Slug
                </button>
              </div>

              <div className="grid grid-cols-3 gap-2.5 mb-4">
                {[
                  { label: 'ALBEDO (RGB)', suffix: 'albedo' },
                  { label: 'NORMAL (TS)', suffix: 'normal' },
                  { label: 'ORM (AO/R/M)', suffix: 'orm' },
                ].map((ch) => (
                  <div key={ch.suffix} className="space-y-1">
                    <img
                      src={`/starter/textures/${selectedMat.slug}_${ch.suffix}.png`}
                      alt={`${selectedMat.slug} ${ch.label}`}
                      className="w-full aspect-square rounded-lg border border-slate-700 object-cover"
                    />
                    <div className="text-[10px] font-mono text-center text-slate-400">{ch.label}</div>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-3 gap-2 font-mono text-xs mb-3">
                <div className="p-2 rounded bg-slate-900/90 border border-slate-800">
                  <div className="text-[10px] text-slate-400">ROUGHNESS</div>
                  <div className="text-white font-bold">{selectedMat.roughness.toFixed(2)}</div>
                </div>
                <div className="p-2 rounded bg-slate-900/90 border border-slate-800">
                  <div className="text-[10px] text-slate-400">METALLIC</div>
                  <div className="text-cyan-300 font-bold">{selectedMat.metallic.toFixed(2)}</div>
                </div>
                <div className="p-2 rounded bg-slate-900/90 border border-slate-800">
                  <div className="text-[10px] text-slate-400">EMISSIVE</div>
                  <div className={selectedMat.emissive ? 'text-amber-300 font-bold' : 'text-slate-400'}>
                    {selectedMat.emissive ? 'YES' : 'NO'}
                  </div>
                </div>
              </div>
            </div>

            <div className="p-3 rounded-lg bg-cyan-950/30 border border-cyan-500/25 text-[11px] font-mono text-cyan-100 leading-relaxed">
              <div className="text-cyan-300 font-semibold mb-1">DROP-IN CUSTOM GPU OVERRIDE:</div>
              Drop <code className="text-amber-200">assets/textures/custom/{selectedMat.slug}_albedo.png</code>{' '}
              (plus optional <code>_normal.png</code> / <code>_orm.png</code>) to override this material in the
              GPU 256×256 texture array automatically!
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: 40 .GLB 3D Models */}
      {tab === 'meshes' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-1.5">
              {meshCategories.map((cat) => (
                <button
                  key={cat}
                  onClick={() => setMeshCategory(cat)}
                  className={`px-2.5 py-1 rounded-lg text-xs font-mono transition cursor-pointer ${
                    meshCategory === cat
                      ? 'bg-sky-500/25 text-sky-100 border border-sky-400/50'
                      : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200'
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={meshSearch}
                onChange={(e) => setMeshSearch(e.target.value)}
                placeholder="Filter 40 .glb models..."
                className="pl-8 pr-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-400/60"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 max-h-[430px] overflow-y-auto pr-1">
            {filteredMeshes.map((m) => (
              <div
                key={m.id}
                className="p-3 rounded-xl bg-slate-950/75 border border-slate-800 hover:border-cyan-500/40 transition flex flex-col justify-between gap-2"
              >
                <div>
                  <div className="flex items-center justify-between gap-1.5 mb-1">
                    <span className="text-xs font-mono font-bold text-white truncate">{m.id}.glb</span>
                    {m.animated && (
                      <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-200 border border-purple-400/30 text-[9px] font-mono">
                        <Sparkles className="w-2.5 h-2.5" />
                        ANIM
                      </span>
                    )}
                  </div>
                  <p className="text-[11px] text-slate-400 leading-snug">{m.description}</p>
                </div>

                <div className="flex items-center justify-between pt-2 border-t border-slate-800/80 text-[10px] font-mono">
                  <span className="text-slate-400">{m.category} · {m.heightMeters.toFixed(2)}m</span>
                  <button
                    onClick={() => copyText(m.id, `mesh_asset = "${m.id}"`)}
                    className="text-cyan-300 hover:text-cyan-100 cursor-pointer flex items-center gap-1"
                  >
                    {copiedId === m.id ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                    {copiedId === m.id ? 'Copied' : 'Use'}
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* TAB 3: Real Blueprint, Controls & Playtest TOML Viewer */}
      {tab === 'blueprints' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-4 space-y-2">
            {TOML_FILES.map((f) => {
              const active = f.id === selectedToml.id;
              return (
                <button
                  key={f.id}
                  onClick={() => setSelectedToml(f)}
                  className={`w-full text-left p-3 rounded-xl border transition cursor-pointer ${
                    active
                      ? 'bg-sky-500/15 border-sky-400/50 text-white'
                      : 'bg-slate-950/70 border-slate-800 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center gap-2 text-xs font-mono font-semibold">
                    <Code2 className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                    <span className="truncate">{f.label}</span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">{f.note}</p>
                </button>
              );
            })}
            <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800 text-[11px] text-slate-400">
              All {LEVELS.length} blueprints compile identically from <code className="text-cyan-300">.toml</code>,{' '}
              <code className="text-cyan-300">.ron</code>, or <code className="text-cyan-300">.json</code> and
              hot-reload in-window with <kbd className="px-1 py-0.5 rounded bg-slate-800 text-slate-200">F8</kbd>.
            </div>
          </div>

          <div className="lg:col-span-8 rounded-xl bg-[#04070f] border border-slate-800 overflow-hidden flex flex-col">
            <div className="flex items-center justify-between px-3.5 py-2 bg-[#070d18] border-b border-slate-800 text-xs font-mono">
              <span className="text-cyan-300">assets/{selectedToml.label}</span>
              <button
                onClick={() => copyText(selectedToml.id, tomlSource)}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 cursor-pointer"
              >
                {copiedId === selectedToml.id ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                {copiedId === selectedToml.id ? 'Copied TOML' : 'Copy File'}
              </button>
            </div>
            <pre className="p-4 text-[11px] font-mono text-slate-200 overflow-auto max-h-[420px] leading-relaxed">
              {tomlSource}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};
