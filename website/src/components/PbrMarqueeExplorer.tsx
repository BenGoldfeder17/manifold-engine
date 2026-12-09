import React, { useEffect, useState } from 'react';
import { Check, Code2, Copy, X } from 'lucide-react';
import { MATERIAL_CATALOG, type MaterialAssetInfo } from '../data/catalog';

export const PbrMarqueeExplorer: React.FC = () => {
  const [selected, setSelected] = useState<MaterialAssetInfo | null>(null);
  const [showBlueprint, setShowBlueprint] = useState(false);
  const [tomlText, setTomlText] = useState('');
  const [copied, setCopied] = useState(false);

  const rowA = MATERIAL_CATALOG.slice(0, 16);
  const rowB = MATERIAL_CATALOG.slice(16, 32);

  useEffect(() => {
    if (!showBlueprint || tomlText) return;
    fetch('/starter/levels/scifi_reactor_station.toml')
      .then((r) => (r.ok ? r.text() : ''))
      .then(setTomlText)
      .catch(() => {});
  }, [showBlueprint, tomlText]);

  return (
    <div className="space-y-8">
      {/* Dual-Row Seamless Infinite PBR Texture Marquee */}
      <div className="marquee-wrap relative space-y-3 overflow-hidden py-2">
        {/* Soft edge fade masks */}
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

      {/* Expandable Clean Tri-Channel PBR Inspector (only shown when a user clicks a swatch) */}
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
            </span>
            <span>Override via `assets/textures/custom/{selected.slug}_albedo.png`</span>
          </div>
        </div>
      )}

      {/* Clean Quiet Stat Strip + Optional Live Blueprint Peek */}
      <div className="max-w-4xl mx-auto flex flex-wrap items-center justify-between gap-6 pt-2 px-2">
        <div className="flex flex-wrap items-center gap-x-8 gap-y-2 text-sm text-slate-300">
          <span><b className="text-white font-display">40</b> .glb 3D Models</span>
          <span><b className="text-white font-display">32</b> PBR Materials</span>
          <span><b className="text-white font-display">28</b> .wav Audio Clips</span>
          <span><b className="text-white font-display">6</b> Playable Blueprints</span>
        </div>

        <button
          onClick={() => setShowBlueprint((s) => !s)}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-white/[0.05] hover:bg-white/[0.11] border border-white/[0.08] text-xs font-mono text-slate-200 transition cursor-pointer"
        >
          <Code2 className="w-3.5 h-3.5 text-sky-300" />
          {showBlueprint ? 'Hide Blueprint TOML' : 'Inspect Blueprint TOML'}
        </button>
      </div>

      {showBlueprint && (
        <div className="max-w-4xl mx-auto surface-card rounded-3xl overflow-hidden">
          <div className="px-5 py-3 border-b border-white/[0.06] flex items-center justify-between text-xs font-mono">
            <span className="text-slate-300">assets/levels/scifi_reactor_station.toml</span>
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
      )}
    </div>
  );
};
