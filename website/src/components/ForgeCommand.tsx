import { useState, type ReactNode } from 'react';
import { MATERIALS } from '../data/catalog';
import { CodeBlock, Tabs } from './ui';

/** Builds a real `manifold make` / `asset import` command. Option lists match the CLI's usage text
 *  (crates/manifold-cli/src/asset_cmd.rs) and AGENTS.md. */
type Kind = 'mesh' | 'material' | 'sfx' | 'music' | 'npc' | 'sky' | 'level' | 'import';

const KINDS: ReadonlyArray<{ id: Kind; label: string; slug: string; result: string }> = [
  { id: 'mesh', label: 'Mesh', slug: 'plasma_lantern', result: 'Writes an editable recipe in assets/recipes/meshes/ and compiles a .glb with materials and animation clips.' },
  { id: 'material', label: 'Material', slug: 'aether_hex', result: 'Bakes seamless 256x256 albedo, normal and ORM maps. It is drawn in the world when it overrides one of the 128 built-in slots.' },
  { id: 'sfx', label: 'Sound', slug: 'gravity_ping', result: 'Writes a TOML recipe and a .wav, and registers the clip in audio_center.toml.' },
  { id: 'music', label: 'Music', slug: 'neon_lab', result: 'Writes a TOML recipe and a stereo .wav track, and registers it in audio_center.toml.' },
  { id: 'npc', label: 'NPC', slug: 'dr_nova', result: 'Writes an NPC template. Without --mesh it also generates an animated .glb rig.' },
  { id: 'sky', label: 'Sky', slug: 'aurora_dusk', result: 'Writes a sky and atmosphere preset.' },
  { id: 'level', label: 'Level', slug: 'neon_arena', result: 'Scaffolds a level, validates it and adds it to level_playlist.toml, so the Level Manager lists it.' },
  { id: 'import', label: 'Import', slug: 'rust_wall', result: 'Turns one PNG or JPG into seamless albedo, normal and ORM maps. .glb, .gltf, .wav and .ogg files import too.' },
];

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

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="flex flex-col gap-2">
      <span className="text-caption text-muted">{label}</span>
      {children}
    </label>
  );
}

const inputCls =
  'min-h-11 w-full rounded-ui border border-line bg-bg px-3 font-mono text-caption text-fg hover:border-muted';

function Select({ value, onChange, options }: { value: string; onChange: (v: string) => void; options: string[] }) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)} className={`${inputCls} cursor-pointer`}>
      {options.map((o) => (
        <option key={o} value={o}>
          {o || 'none'}
        </option>
      ))}
    </select>
  );
}

function Color({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <span className="flex min-h-11 items-center gap-3 rounded-ui border border-line bg-bg px-2">
      <input
        type="color"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="h-8 w-10 cursor-pointer rounded border-0 bg-transparent"
      />
      <span className="font-mono text-caption text-fg">{value}</span>
    </span>
  );
}

export function ForgeCommand() {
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

  return (
    <div>
      <Tabs label="Asset kind" items={KINDS} value={kind} onChange={setKind} />
      <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Field label="Name">
          <input
            value={slugs[kind]}
            onChange={(e) => setSlugs((p) => ({ ...p, [kind]: e.target.value }))}
            spellCheck={false}
            className={inputCls}
          />
        </Field>
        {kind === 'mesh' && <Field label="Template"><Select value={o.template} onChange={set('template')} options={OPTIONS.template} /></Field>}
        {kind === 'material' && <Field label="Pattern"><Select value={o.pattern} onChange={set('pattern')} options={OPTIONS.pattern} /></Field>}
        {(kind === 'material' || kind === 'import') && (
          <Field label="Overrides built-in slot">
            <Select value={o.override} onChange={set('override')} options={['', ...MATERIALS]} />
          </Field>
        )}
        {kind === 'sfx' && <Field label="Preset"><Select value={o.preset} onChange={set('preset')} options={OPTIONS.preset} /></Field>}
        {kind === 'music' && (
          <>
            <Field label="Mood"><Select value={o.mood} onChange={set('mood')} options={OPTIONS.mood} /></Field>
            <Field label={`Tempo: ${o.bpm} bpm`}>
              <input type="range" min={60} max={180} value={o.bpm} onChange={(e) => set('bpm')(Number(e.target.value))} className="h-11 w-full cursor-pointer" />
            </Field>
          </>
        )}
        {kind === 'npc' && (
          <>
            <Field label="Role"><Select value={o.role} onChange={set('role')} options={OPTIONS.role} /></Field>
            <Field label="Behaviour"><Select value={o.behavior} onChange={set('behavior')} options={OPTIONS.behavior} /></Field>
          </>
        )}
        {kind === 'sky' && <Field label="Mood"><Select value={o.skyMood} onChange={set('skyMood')} options={OPTIONS.skyMood} /></Field>}
        {kind === 'level' && (
          <>
            <Field label="Geometry"><Select value={o.levelMode} onChange={set('levelMode')} options={OPTIONS.levelMode} /></Field>
            <Field label="Theme"><Select value={o.theme} onChange={set('theme')} options={OPTIONS.theme} /></Field>
          </>
        )}
        {colors && (
          <>
            <Field label={colorLabels[0]}><Color value={o.color} onChange={set('color')} /></Field>
            <Field label={colorLabels[1]}><Color value={o.color2} onChange={set('color2')} /></Field>
          </>
        )}
      </div>
      <CodeBlock className="mt-6" title="Command" code={cmd} />
      <p className="mt-3 text-small text-muted">{meta.result}</p>
    </div>
  );
}
