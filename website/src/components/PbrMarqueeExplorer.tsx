import React, { useEffect, useState } from 'react';
import { Box, Check, Code2, Copy, Users, X } from 'lucide-react';
import {
  MATERIAL_CATALOG,
  MESH_CATALOG,
  NPC_TEMPLATES,
  type MaterialAssetInfo,
  type MeshAssetInfo,
} from '../data/catalog';

type DrawerTab = 'none' | 'blueprint' | 'meshes' | 'npcs';
type MeshCategory = 'All' | MeshAssetInfo['category'];

const MESH_CATEGORIES: MeshCategory[] = [
  'All',
  'Articulated NPCs',
  'Vehicles & Mechs',
  'Weapons & Gear',
  'Sci-Fi',
  'Architectural',
  'Industrial',
  'Office & Interior',
  'Fantasy & Dungeon',
  'Nature & Pawns',
];

export const PbrMarqueeExplorer: React.FC = () => {
  const [selected, setSelected] = useState<MaterialAssetInfo | null>(null);
  const [drawer, setDrawer] = useState<DrawerTab>('none');
  const [meshCat, setMeshCat] = useState<MeshCategory>('All');
  const [tomlText, setTomlText] = useState('');
  const [copied, setCopied] = useState(false);

  const rowA = MATERIAL_CATALOG.slice(0, 64);
  const rowB = MATERIAL_CATALOG.slice(64, 128);

  useEffect(() => {
    if (drawer !== 'blueprint' || tomlText) return;
    fetch('/starter/levels/physics_proving_grounds.toml')
      .then((r) => (r.ok ? r.text() : ''))
      .then(setTomlText)
      .catch(() => {});
  }, [drawer, tomlText]);

  const filteredMeshes =
    meshCat === 'All'
      ? MESH_CATALOG
      : MESH_CATALOG.filter((m) => m.category === meshCat);

  const toggleDrawer = (tab: DrawerTab) => {
    setDrawer((cur) => (cur === tab ? 'none' : tab));
  };

  return (
    <div className="space-y-8">
      {/* Dual-Row Seamless Infinite 64-Material PBR Texture Marquee */}
      <div className="marquee-wrap relative space-y-3 overflow-hidden py-2">
        <div className="pointer-events-none absolute inset-y-0 left-0 w-24 sm:w-40 bg-gradient-to-r from-[#030509] to-transparent z-10" />
        <div className="pointer-events-none absolute inset-y-0 right-0 w-24 sm:w-40 bg-gradient-to-l from-[#030509] to-transparent z-10" />

        <div className="flex w-max gap-3 animate-marquee-left">
          {[...rowA, ...rowA].map((m, i) => (
            <button
              key={`a-${m.slug}-${i}`}
              onClick={() => setSelected(m)}
              className="group relative w-28 h-28 sm:w-32 sm:h-32 rounded-2xl overflow-hidden border border-white/[0.08] hover:border-sky-400/70 transition-all duration-300 hover:scale-105 cursor-pointer shrink-0"
            >
              <img
                src={`/starter/textures/${m.slug}_albedo.png`}
                alt={m.slug}
                loading="lazy"
                className="w-full h-full object-cover"
              />
              <div className="absolute inset-x-0 bottom-0 p-2 bg-gradient-to-t from-black/90 via-black/40 to-transparent opacity-0 group-hover:opacity-100 transition text-left">
                <div className="text-[10px] font-mono text-white truncate">{m.slug}</div>
              </div>
            </button>
          ))}
        </div>

        <div className="flex w-max gap-3 animate-marquee-right">
          {[...rowB, ...rowB].map((m, i) => (
            <button
              key={`b-${m.slug}-${i}`}
              onClick={() => setSelected(m)}
              className="group relative w-28 h-28 sm:w-32 sm:h-32 rounded-2xl overflow-hidden border border-white/[0.08] hover:border-sky-400/70 transition-all duration-300 hover:scale-105 cursor-pointer shrink-0"
            >
              <img
                src={`/starter/textures/${m.slug}_albedo.png`}
                alt={m.slug}
                loading="lazy"
                className="w-full h-full object-cover"
              />
              <div className="absolute inset-x-0 bottom-0 p-2 bg-gradient-to-t from-black/90 via-black/40 to-transparent opacity-0 group-hover:opacity-100 transition text-left">
                <div className="text-[10px] font-mono text-white truncate">{m.slug}</div>
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* Expandable Tri-Channel PBR Inspector */}
      {selected && (
        <div className="max-w-3xl mx-auto surface-card rounded-3xl p-6 space-y-5">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-xs font-mono text-sky-300">
                PBR MATERIAL #{String(selected.id).padStart(2, '0')} · {selected.category.toUpperCase()}
              </div>
              <h4 className="text-xl font-display font-bold text-white mt-0.5">{selected.slug}</h4>
            </div>
            <button
              onClick={() => setSelected(null)}
              className="p-2 rounded-full bg-white/[0.05] hover:bg-white/[0.12] text-slate-300 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-3 gap-4">
            {[
              ['Albedo (RGB)', 'albedo'],
              ['Normal (Tangent)', 'normal'],
              ['ORM (AO / Rough / Metal)', 'orm'],
            ].map(([label, suf]) => (
              <div key={suf} className="space-y-2">
                <img
                  src={`/starter/textures/${selected.slug}_${suf}.png`}
                  alt={`${selected.slug} ${label}`}
                  className="w-full aspect-square rounded-2xl border border-white/10 object-cover"
                />
                <div className="text-xs font-mono text-slate-400 text-center">{label}</div>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-white/[0.06] text-xs font-mono text-slate-400">
            <span>
              Roughness <b className="text-white">{selected.roughness.toFixed(2)}</b> · Metallic{' '}
              <b className="text-white">{selected.metallic.toFixed(2)}</b>
              {selected.emissive ? ' · Emissive' : ''}
            </span>
            <span>Override via `assets/textures/custom/{selected.slug}_albedo.png`</span>
          </div>
        </div>
      )}

      {/* Quiet Stat Strip + Interactive Drawers (200 .glb / 20 NPCs / Physics Blueprint TOML) */}
      <div className="max-w-6xl mx-auto flex flex-wrap items-center justify-between gap-5 pt-2 px-6">
        <div className="flex flex-wrap items-center gap-x-7 gap-y-2 text-sm text-slate-300">
          <span><b className="text-white font-display">200</b> .glb 3D Models</span>
          <span><b className="text-white font-display">128</b> PBR Materials</span>
          <span><b className="text-white font-display">64</b> .wav Audio Clips</span>
          <span><b className="text-white font-display">20</b> NPC Templates</span>
          <span><b className="text-white font-display">10</b> Playable Worlds</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => toggleDrawer('meshes')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-full border text-xs font-mono transition cursor-pointer ${
              drawer === 'meshes'
                ? 'bg-white text-slate-950 border-white font-semibold'
                : 'bg-white/[0.05] hover:bg-white/[0.11] border-white/[0.08] text-slate-200'
            }`}
          >
            <Box className="w-3.5 h-3.5" />
            200 .glb Models
          </button>
          <button
            onClick={() => toggleDrawer('npcs')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-full border text-xs font-mono transition cursor-pointer ${
              drawer === 'npcs'
                ? 'bg-white text-slate-950 border-white font-semibold'
                : 'bg-white/[0.05] hover:bg-white/[0.11] border-white/[0.08] text-slate-200'
            }`}
          >
            <Users className="w-3.5 h-3.5" />
            20 NPC Archetypes
          </button>
          <button
            onClick={() => toggleDrawer('blueprint')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-full border text-xs font-mono transition cursor-pointer ${
              drawer === 'blueprint'
                ? 'bg-white text-slate-950 border-white font-semibold'
                : 'bg-white/[0.05] hover:bg-white/[0.11] border-white/[0.08] text-slate-200'
            }`}
          >
            <Code2 className="w-3.5 h-3.5" />
            Physics Blueprint TOML
          </button>
        </div>
      </div>

      {/* Expandable 100 .glb Model Browser */}
      {drawer === 'meshes' && (
        <div className="max-w-6xl mx-auto px-6">
          <div className="surface-card rounded-3xl p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {MESH_CATEGORIES.map((cat) => (
                  <button
                    key={cat}
                    onClick={() => setMeshCat(cat)}
                    className={`px-3 py-1 rounded-full text-xs font-mono transition cursor-pointer ${
                      meshCat === cat
                        ? 'bg-sky-400/20 text-sky-200 border border-sky-400/40'
                        : 'text-slate-400 hover:text-white bg-white/[0.03] border border-white/[0.06]'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
              <span className="text-xs font-mono text-slate-400">
                Showing {filteredMeshes.length} / {MESH_CATALOG.length} .glb assets
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 max-h-80 overflow-y-auto pr-1">
              {filteredMeshes.map((m) => (
                <div
                  key={m.id}
                  className="p-3 rounded-xl bg-white/[0.025] border border-white/[0.06] space-y-1"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-mono font-semibold text-white truncate">
                      {m.id}.glb
                    </span>
                    {m.animated && (
                      <span className="px-1.5 py-0.5 rounded bg-sky-400/15 text-[10px] font-mono text-sky-300 shrink-0">
                        ANIM
                      </span>
                    )}
                  </div>
                  <p className="text-[11px] text-slate-400 leading-snug line-clamp-2">
                    {m.description}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Expandable 12 Declarative NPC Templates */}
      {drawer === 'npcs' && (
        <div className="max-w-6xl mx-auto px-6">
          <div className="surface-card rounded-3xl p-6 space-y-4">
            <div className="flex items-center justify-between text-xs font-mono text-slate-400">
              <span>REUSABLE DECLARATIVE NPC TEMPLATES (`assets/npcs/*.toml`)</span>
              <span>Portal-Aware AI · Branching Dialogue · Quests</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {NPC_TEMPLATES.map((npc) => (
                <div
                  key={npc.id}
                  className="p-3.5 rounded-2xl bg-white/[0.025] border border-white/[0.07] space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-display font-semibold text-white">
                      {npc.name}
                    </span>
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: npc.accentHex }}
                    />
                  </div>
                  <div className="text-[11px] text-slate-300">{npc.title}</div>
                  <div className="flex items-center justify-between pt-1 text-[10px] font-mono text-slate-400">
                    <span>{npc.role} · {npc.faction}</span>
                    <span className="text-sky-300">{npc.mesh}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Live Blueprint TOML Peek */}
      {drawer === 'blueprint' && (
        <div className="max-w-5xl mx-auto px-6">
          <div className="surface-card rounded-3xl overflow-hidden">
            <div className="px-5 py-3 border-b border-white/[0.06] flex items-center justify-between text-xs font-mono">
              <span className="text-slate-300">assets/levels/physics_proving_grounds.toml ([[force_fields]], [[constraints]] &amp; [[npcs]])</span>
              <button
                onClick={() => {
                  void navigator.clipboard?.writeText(tomlText);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                }}
                className="flex items-center gap-1.5 text-sky-300 hover:text-white cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
            </div>
            <pre className="p-5 text-xs font-mono text-slate-300 overflow-auto max-h-80 leading-relaxed">
              {tomlText || '# Loading...'}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};
