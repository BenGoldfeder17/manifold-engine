import { useState } from 'react';
import { MATERIALS } from '../data/catalog';

const MAPS = [
  { suffix: 'albedo', label: 'Albedo' },
  { suffix: 'normal', label: 'Normal' },
  { suffix: 'orm', label: 'ORM' },
] as const;

const tex = (slug: string, suffix: string) => `/starter/textures/${slug}_${suffix}.png`;

/** The 128 built-in PBR materials: pick one to see its three 256x256 maps. */
export function MaterialInspector() {
  const [selected, setSelected] = useState('herringbone_brick');
  const [showAll, setShowAll] = useState(false);
  const shown = showAll ? MATERIALS : MATERIALS.slice(0, 32);

  return (
    <div className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-12">
      <div>
        <div className="grid grid-cols-3 gap-3">
          {MAPS.map((m) => (
            <figure key={m.suffix}>
              <img
                src={tex(selected, m.suffix)}
                alt={`${selected}, ${m.label} map`}
                width={256}
                height={256}
                className="block aspect-square w-full rounded-ui border border-line object-cover"
              />
              <figcaption className="mt-2 text-caption text-muted">{m.label}</figcaption>
            </figure>
          ))}
        </div>
        <p className="mt-4 font-mono text-small text-fg" aria-live="polite">
          {selected}
        </p>
        <p className="mt-1 text-caption text-muted">
          Seamless 256x256 maps. ORM packs ambient occlusion, roughness and metalness.
        </p>
      </div>

      <div>
        <div role="group" aria-label="Choose a material" className="grid grid-cols-6 gap-2 sm:grid-cols-8">
          {shown.map((slug) => {
            const on = slug === selected;
            return (
              <button
                key={slug}
                type="button"
                aria-pressed={on}
                aria-label={slug}
                title={slug}
                onClick={() => setSelected(slug)}
                className={`aspect-square min-h-11 cursor-pointer overflow-hidden rounded-ui border-2 transition-colors ${
                  on ? 'border-accent' : 'border-transparent hover:border-muted'
                }`}
              >
                <img src={tex(slug, 'albedo')} alt="" width={256} height={256} loading="lazy" className="block h-full w-full object-cover" />
              </button>
            );
          })}
        </div>
        {!showAll && (
          <button
            type="button"
            onClick={() => setShowAll(true)}
            className="mt-4 min-h-11 cursor-pointer rounded-ui border border-line px-5 text-small text-fg hover:border-muted"
          >
            Show all 128 materials
          </button>
        )}
      </div>
    </div>
  );
}
