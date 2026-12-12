import { useState } from 'react';
import { MATERIALS } from '../data/catalog';

const MAPS = [
  { suffix: 'albedo', label: 'Albedo' },
  { suffix: 'normal', label: 'Normal' },
  { suffix: 'orm', label: 'ORM' },
] as const;

const tex = (slug: string, suffix: string) => `/starter/textures/${slug}_${suffix}.png`;

/** The 128 built-in PBR materials: pick one to see its three 256x256 maps. 24 swatches sit on the page and a
 *  select reaches all 128, so the section keeps its height. Class names never change on a click. */
export function MaterialInspector() {
  const [selected, setSelected] = useState('herringbone_brick');

  return (
    <div className="mat">
      <div className="mat__maps">
        {MAPS.map((m) => (
          <div key={m.suffix} className="mat__map">
            <span className="mat__label">{m.label}</span>
            <img src={tex(selected, m.suffix)} alt={`${selected}, ${m.label} map`} width={256} height={256} loading="lazy" />
          </div>
        ))}
      </div>
      <div className="mat__pick">
        <div className="field mat__field">
          <label htmlFor="mat-all">All 128 materials</label>
          <select id="mat-all" value={selected} onChange={(e) => setSelected(e.target.value)}>
            {MATERIALS.map((slug) => (
              <option key={slug} value={slug}>
                {slug}
              </option>
            ))}
          </select>
        </div>
        <div className="mat__swatches" role="group" aria-label="Choose a material">
          {MATERIALS.slice(0, 24).map((slug) => (
            <button key={slug} type="button" className="mat__swatch" aria-pressed={slug === selected} aria-label={slug} title={slug} onClick={() => setSelected(slug)}>
              <img src={tex(slug, 'albedo')} alt="" width={256} height={256} loading="lazy" />
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
