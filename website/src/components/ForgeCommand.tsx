import { useId, useState, type KeyboardEvent, type ReactNode } from 'react';
import { MATERIALS } from '../data/catalog';
import { CodeWindow } from './ui';

/** Builds a real `manifold make` / `asset import` command. Option lists match the CLI's usage text
 *  (crates/manifold-cli/src/asset_cmd.rs) and AGENTS.md. */
type Kind = 'mesh' | 'material' | 'sfx' | 'music' | 'npc' | 'sky' | 'level' | 'import';

const KINDS: ReadonlyArray<{ id: Kind; label: string; slug: string; result: string }> = [
  { id: 'mesh', label: 'Mesh', slug: 'plasma_lantern', result: 'Writes an editable recipe in assets/recipes/meshes/ and compiles a .glb with materials and animation clips.' },
  { id: 'material', label: 'Material', slug: 'aether_hex', result: 'Bakes tileable 256x256 albedo, normal and ORM maps. It is drawn in the world when it overrides one of the 128 built-in slots.' },
  { id: 'sfx', label: 'Sound', slug: 'gravity_ping', result: 'Writes a TOML recipe and a .wav, and registers the clip in audio_center.toml.' },
  { id: 'music', label: 'Music', slug: 'neon_lab', result: 'Writes a TOML recipe and a stereo .wav track, and registers it in audio_center.toml.' },
  { id: 'npc', label: 'NPC', slug: 'dr_nova', result: 'Writes an NPC template. Without --mesh it also generates an animated .glb rig.' },
  { id: 'sky', label: 'Sky', slug: 'aurora_dusk', result: 'Writes a sky and atmosphere preset.' },
  { id: 'level', label: 'Level', slug: 'neon_arena', result: 'Scaffolds a level, validates it and adds it to level_playlist.toml, so the Level Manager lists it.' },
  { id: 'import', label: 'Import', slug: 'rust_wall', result: 'Turns one PNG or JPG into tileable albedo, normal and ORM maps. .glb, .gltf, .wav and .ogg files import too.' },
];

/* README.md, the quick start's asset commands: lines copied as written */
const README_MAKE = `# more from the README
cargo run -p manifold-cli -- make material aether_hex --pattern hex --color "#101b2e" --color2 gold --emissive cyan --override concrete
cargo run -p manifold-cli -- make npc dr_nova --role quest_giver --color "#1e3a5f" --accent cyan
cargo run -p manifold-cli -- make sfx gravity_ping --preset portal
cargo run -p manifold-cli -- make music neon_lab --mood synthwave --bpm 122
cargo run -p manifold-cli -- make level neon_arena --mode hybrid --theme physics
cargo run -p manifold-cli -- asset import my_texture.jpg --as rust_wall --override brick
cargo run -p manifold-cli -- asset preview plasma_lantern --out out/preview_lantern.png`;

const OPTIONS = {
  template: ['prop', 'npc', 'vehicle', 'weapon', 'tree', 'crystal', 'pillar', 'creature'],
  pattern: ['hex', 'brick', 'marble', 'wood', 'metal', 'neon', 'organic', 'checker', 'weave', 'stone', 'circuit', 'water', 'tiles'],
  preset: ['laser', 'explosion', 'jump', 'chime', 'footstep', 'portal', 'impact', 'whoosh', 'voice', 'ambient'],
  mood: ['synthwave', 'ambient', 'zen', 'dungeon', 'boss', 'classical', 'cyber', 'ocean'],
  role: ['quest_giver', 'merchant', 'guard', 'companion', 'scholar', 'villager', 'patrol', 'hostile'],
  behavior: ['idle', 'follow', 'patrol', 'wander', 'guard', 'flee', 'chase', 'ranged'],
  skyMood: ['sunset', 'cyberpunk', 'arctic', 'zen', 'volcanic', 'space', 'noir', 'tropical'],
  levelMode: ['euclidean', 'hybrid', 'non_euclidean'],
  theme: ['scifi', 'zen', 'dungeon', 'physics', 'marble', 'arctic', 'backrooms'],
};

/** The kit's field: a label you can see above its control (system.md, Forms). */
function Field({ label, children }: { label: string; children: (id: string) => ReactNode }) {
  const id = useId();
  return (
    <div className="field forge__field">
      <label htmlFor={id}>{label}</label>
      {children(id)}
    </div>
  );
}

function Select({ id, value, onChange, options }: { id: string; value: string; onChange: (v: string) => void; options: string[] }) {
  return (
    <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
      {options.map((o) => (
        <option key={o} value={o}>
          {o || 'none'}
        </option>
      ))}
    </select>
  );
}

function Color({ id, value, onChange }: { id: string; value: string; onChange: (v: string) => void }) {
  return (
    <span className="forge__color">
      <input id={id} type="color" value={value} onChange={(e) => onChange(e.target.value)} />
      <span className="mono">{value}</span>
    </span>
  );
}

export function ForgeCommand({ head }: { head: ReactNode }) {
  const [kind, setKind] = useState<Kind>('mesh');
  const [slugs, setSlugs] = useState<Record<Kind, string>>(
    Object.fromEntries(KINDS.map((k) => [k.id, k.slug])) as Record<Kind, string>
  );
  const [o, setO] = useState({
    template: 'crystal',
    pattern: 'hex',
    preset: 'portal',
    mood: 'synthwave',
    bpm: 122,
    role: 'quest_giver',
    behavior: 'idle',
    skyMood: 'sunset',
    levelMode: 'hybrid',
    theme: 'physics',
    override: 'concrete',
    color: '#38ccf8',
    color2: '#f5c542',
  });
  const set = <K extends keyof typeof o>(k: K) => (v: (typeof o)[K]) => setO((p) => ({ ...p, [k]: v }));

  const meta = KINDS.find((k) => k.id === kind)!;
  const slug = slugs[kind].trim().toLowerCase().replace(/[^a-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || 'my_asset';
  const run = 'cargo run -p manifold-cli --';
  const cmd = {
    mesh: `${run} make mesh ${slug} --template ${o.template} --color "${o.color}" --accent "${o.color2}"`,
    material: `${run} make material ${slug} --pattern ${o.pattern} --color "${o.color}" --color2 "${o.color2}"${o.override ? ` --override ${o.override}` : ''}`,
    sfx: `${run} make sfx ${slug} --preset ${o.preset}`,
    music: `${run} make music ${slug} --mood ${o.mood} --bpm ${o.bpm}`,
    npc: `${run} make npc ${slug} --role ${o.role} --behavior ${o.behavior} --color "${o.color}" --accent "${o.color2}"`,
    sky: `${run} make sky ${slug} --mood ${o.skyMood} --zenith "${o.color}" --horizon "${o.color2}"`,
    level: `${run} make level ${slug} --mode ${o.levelMode} --theme ${o.theme}`,
    import: `${run} asset import my_texture.jpg --as ${slug}${o.override ? ` --override ${o.override}` : ''}`,
  }[kind];

  const colors = kind === 'mesh' || kind === 'material' || kind === 'npc' || kind === 'sky';
  const colorLabels = kind === 'sky' ? ['Zenith', 'Horizon'] : kind === 'material' ? ['Colour', 'Second colour'] : ['Colour', 'Accent'];

  /* system.js wires role=tablist (selection and arrow keys); React follows the same keys, so the fields change too */
  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
    if (d) setKind(KINDS[(i + d + KINDS.length) % KINDS.length].id);
  };

  return (
    <div className="grid grid--top fill forge">
      <div className="span-5 forge__left">
      {head}
      <div className="tabs" role="tablist" aria-label="Asset kind">
        {KINDS.map((k, i) => (
          <button
            key={k.id}
            className="tab"
            type="button"
            role="tab"
            aria-selected={k.id === kind}
            tabIndex={k.id === kind ? 0 : -1}
            onClick={() => setKind(k.id)}
            onKeyDown={(e) => onTabKey(e, i)}
          >
            {k.label}
          </button>
        ))}
      </div>
      <div className="forge__fields">
        <Field label="Name">
          {(id) => <input id={id} value={slugs[kind]} onChange={(e) => setSlugs((p) => ({ ...p, [kind]: e.target.value }))} spellCheck={false} autoComplete="off" />}
        </Field>
        {kind === 'mesh' && <Field label="Template">{(id) => <Select id={id} value={o.template} onChange={set('template')} options={OPTIONS.template} />}</Field>}
        {kind === 'material' && <Field label="Pattern">{(id) => <Select id={id} value={o.pattern} onChange={set('pattern')} options={OPTIONS.pattern} />}</Field>}
        {(kind === 'material' || kind === 'import') && (
          <Field label="Overrides built-in slot">{(id) => <Select id={id} value={o.override} onChange={set('override')} options={['', ...MATERIALS]} />}</Field>
        )}
        {kind === 'sfx' && <Field label="Preset">{(id) => <Select id={id} value={o.preset} onChange={set('preset')} options={OPTIONS.preset} />}</Field>}
        {kind === 'music' && (
          <>
            <Field label="Mood">{(id) => <Select id={id} value={o.mood} onChange={set('mood')} options={OPTIONS.mood} />}</Field>
            <Field label={`Tempo: ${o.bpm} bpm`}>
              {(id) => <input id={id} type="range" min={60} max={180} value={o.bpm} onChange={(e) => set('bpm')(Number(e.target.value))} />}
            </Field>
          </>
        )}
        {kind === 'npc' && (
          <>
            <Field label="Role">{(id) => <Select id={id} value={o.role} onChange={set('role')} options={OPTIONS.role} />}</Field>
            <Field label="Behaviour">{(id) => <Select id={id} value={o.behavior} onChange={set('behavior')} options={OPTIONS.behavior} />}</Field>
          </>
        )}
        {kind === 'sky' && <Field label="Mood">{(id) => <Select id={id} value={o.skyMood} onChange={set('skyMood')} options={OPTIONS.skyMood} />}</Field>}
        {kind === 'level' && (
          <>
            <Field label="Geometry">{(id) => <Select id={id} value={o.levelMode} onChange={set('levelMode')} options={OPTIONS.levelMode} />}</Field>
            <Field label="Theme">{(id) => <Select id={id} value={o.theme} onChange={set('theme')} options={OPTIONS.theme} />}</Field>
          </>
        )}
        {colors && (
          <>
            <Field label={colorLabels[0]}>{(id) => <Color id={id} value={o.color} onChange={set('color')} />}</Field>
            <Field label={colorLabels[1]}>{(id) => <Color id={id} value={o.color2} onChange={set('color2')} />}</Field>
          </>
        )}
      </div>
      </div>
      {/* the command, and what it writes as a shell comment (AGENTS.md); the copy button copies the command alone */}
      <CodeWindow className="span-6 start-7 forge__cmd" title="Command" meta={meta.label} code={`${cmd}\n\n# ${meta.result}`} copyText={cmd} copyLabel="Copy command" extra={README_MAKE} />
    </div>
  );
}
