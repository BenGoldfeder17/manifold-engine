import React, { useState } from 'react';
import { Check, Copy, Sparkles, Terminal, Upload } from 'lucide-react';

type AssetKind = 'mesh' | 'material' | 'sfx' | 'music' | 'npc' | 'sky' | 'level' | 'import';

const ASSET_TABS: Array<{ id: AssetKind; label: string }> = [
  { id: 'mesh', label: '3D Mesh' },
  { id: 'material', label: 'PBR Material' },
  { id: 'sfx', label: 'Audio SFX' },
  { id: 'music', label: 'Music Track' },
  { id: 'npc', label: 'NPC' },
  { id: 'sky', label: 'Sky Preset' },
  { id: 'level', label: 'Playable World' },
  { id: 'import', label: 'Import File' },
];

const MESH_TEMPLATES = ['crystal', 'vehicle', 'npc', 'weapon', 'prop', 'tree', 'pillar', 'creature'];
const MAT_PATTERNS = ['hex', 'brick', 'marble', 'wood', 'metal', 'neon', 'circuit', 'stone', 'checker', 'weave', 'water'];
const SFX_PRESETS = ['portal', 'laser', 'explosion', 'jump', 'chime', 'footstep', 'impact', 'whoosh', 'voice', 'ambient'];
const MUSIC_MOODS = ['synthwave', 'zen', 'ambient', 'cyber', 'dungeon', 'boss', 'classical', 'ocean'];
const NPC_ROLES = ['quest_giver', 'merchant', 'guard', 'companion', 'scholar'];
const SKY_MOODS = ['sunset', 'cyberpunk', 'zen', 'arctic', 'volcanic', 'space', 'tropical', 'noir'];
const LEVEL_THEMES = ['physics', 'scifi', 'zen', 'dungeon', 'marble', 'arctic', 'backrooms'];

const STUDIO_PREVIEWS = [
  {
    id: 'crystal',
    label: '3D Crystal Mesh',
    cmd: 'manifold make mesh aether_crystal --template crystal --color "#38ccf8" --accent gold',
    img: '/renders/forge_preview_crystal.png',
    caption: '344 tris · Animated spin_z ring · 26.2ms Ultra RT preview',
  },
  {
    id: 'vehicle',
    label: '3D Hover Vehicle',
    cmd: 'manifold make mesh star_speeder --template vehicle --color "#e11d48" --accent cyan',
    img: '/renders/forge_preview_vehicle.png',
    caption: '576 tris · Animated bob_z thrusters · 26.9ms Ultra RT preview',
  },
  {
    id: 'material',
    label: 'Custom PBR Material',
    cmd: 'manifold make material aether_gold_hex --pattern hex --color "#0f172a" --color2 "#f5c542"',
    img: '/renders/forge_preview_material.png',
    caption: 'Seamless 256×256 Albedo + Sobel Normal + ORM · 24.3ms Ultra RT',
  },
];

export const AssetForge: React.FC = () => {
  const [kind, setKind] = useState<AssetKind>('mesh');
  const [slug, setSlug] = useState('aether_crystal');
  const [meshTpl, setMeshTpl] = useState('crystal');
  const [matPattern, setMatPattern] = useState('hex');
  const [sfxPreset, setSfxPreset] = useState('portal');
  const [musicMood, setMusicMood] = useState('synthwave');
  const [npcRole, setNpcRole] = useState('quest_giver');
  const [skyMood, setSkyMood] = useState('sunset');
  const [levelTheme, setLevelTheme] = useState('physics');
  const [levelMode, setLevelMode] = useState('hybrid');
  const [primaryColor, setPrimaryColor] = useState('#38ccf8');
  const [accentColor, setAccentColor] = useState('#f5c542');
  const [bpm, setBpm] = useState(122);
  const [previewIdx, setPreviewIdx] = useState(0);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [copiedToml, setCopiedToml] = useState(false);

  const safeSlug = slug.trim().toLowerCase().replace(/[^a-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || 'custom_asset';

  const switchKind = (next: AssetKind) => {
    setKind(next);
    const defaults: Record<AssetKind, string> = {
      mesh: 'aether_crystal',
      material: 'aether_gold_hex',
      sfx: 'quantum_ping',
      music: 'neon_horizon',
      npc: 'dr_nova',
      sky: 'aurora_dusk',
      level: 'forge_arena',
      import: 'custom_brick',
    };
    setSlug(defaults[next]);
    if (next === 'material') setPreviewIdx(2);
    if (next === 'mesh') setPreviewIdx(meshTpl === 'vehicle' ? 1 : 0);
  };

  let cliCommand = '';
  let recipePath = '';
  let recipeToml = '';

  switch (kind) {
    case 'mesh':
      cliCommand = `manifold make mesh ${safeSlug} --template ${meshTpl} --color "${primaryColor}" --accent "${accentColor}"`;
      recipePath = `assets/recipes/meshes/${safeSlug}.toml -> assets/meshes/${safeSlug}.glb`;
      recipeToml = `id = "${safeSlug}"
category = "custom"
target_height = 0.92

[[nodes]]
name = "orbit_ring"
parent = "root"
position = [0.0, 0.0, 0.44]
anim = "spin_z"        # spin_z | bob_z | head_look | sway_x
anim_duration = 2.8

[[parts]]
shape = "crystal"      # box | cylinder | cone | frustum | sphere | torus | crystal | pyramid | capsule
node = "root"
pos = [0.0, 0.0, 0.12]
radius = 0.16
height = 0.68
color = "${primaryColor}"
roughness = 0.12
emissive = 1.35

[[parts]]
shape = "torus"
node = "orbit_ring"
radius = 0.26
radius_top = 0.024
color = "${accentColor}"
roughness = 0.18
emissive = 1.25`;
      break;
    case 'material':
      cliCommand = `manifold make material ${safeSlug} --pattern ${matPattern} --color "${primaryColor}" --color2 "${accentColor}" --override concrete`;
      recipePath = `assets/recipes/materials/${safeSlug}.toml -> 3x 256px Albedo/Normal/ORM .png`;
      recipeToml = `slug = "${safeSlug}"
pattern = "${matPattern}"      # hex | brick | marble | wood | metal | neon | circuit | water
base_color = "${primaryColor}"
secondary_color = "${accentColor}"
roughness = 0.22
metallic = 0.78
normal_strength = 1.9
emissive = "${primaryColor}"
tile_scale = 6.0
override_slot = "concrete"  # auto-installs into assets/textures/custom/`;
      break;
    case 'sfx':
      cliCommand = `manifold make sfx ${safeSlug} --preset ${sfxPreset}`;
      recipePath = `assets/recipes/audio/${safeSlug}.toml -> assets/audio/${safeSlug}.wav`;
      recipeToml = `id = "${safeSlug}"
bus = "sfx"             # sfx | ui | ambience
waveform = "bell"       # sine | square | saw | triangle | noise | bell
duration_secs = 0.65
freq_start = 260.0
freq_end = 780.0
harmonic2 = 0.48
decay_rate = 3.2
vibrato_hz = 9.0
gain = 0.75             # auto-registered in audio_center.toml!`;
      break;
    case 'music':
      cliCommand = `manifold make music ${safeSlug} --mood ${musicMood} --bpm ${bpm}`;
      recipePath = `assets/recipes/music/track_${safeSlug}.toml -> assets/music/track_${safeSlug}.wav`;
      recipeToml = `id = "track_${safeSlug}"
category = "${musicMood}"
bpm = ${bpm}.0
duration_secs = 6.0
root_midi = 50
scale = "${musicMood === 'zen' ? 'pentatonic' : musicMood === 'dungeon' ? 'phrygian' : 'minor'}"
progression = [0, 5, 3, 4]
arp_pattern = [0, 2, 4, 7, 4, 2, 5, 4]
pad_level = 0.28
bass_level = 0.34
lead_level = 0.26
drums_level = 0.28`;
      break;
    case 'npc':
      cliCommand = `manifold make npc ${safeSlug} --role ${npcRole} --color "${primaryColor}" --accent "${accentColor}"`;
      recipePath = `assets/npcs/${safeSlug}.toml + auto-rigged assets/meshes/npc_${safeSlug}.glb`;
      recipeToml = `# Generates BOTH a reusable branching-dialogue NPC blueprint
# AND a custom animated articulated 3D .glb rig automatically!
id = "${safeSlug}"
role = "${npcRole}"
mesh_asset = "npc_${safeSlug}"   # auto-forged with head_look animation
voice_sfx = "npc_voice_synth_friendly"
greeting = "Greetings, traveler! Ready for your next objective?"`;
      break;
    case 'sky':
      cliCommand = `manifold make sky ${safeSlug} --mood ${skyMood} --zenith "${primaryColor}" --horizon "${accentColor}"`;
      recipePath = `assets/environments/${safeSlug}.toml`;
      recipeToml = `id = "${safeSlug}"
post_profile = "CinematicFilmic"

[sky]
enabled = true
zenith_color = [0.14, 0.20, 0.44]
horizon_color = [0.98, 0.58, 0.34]
sun_intensity = 2.05`;
      break;
    case 'level':
      cliCommand = `manifold make level ${safeSlug} --mode ${levelMode} --theme ${levelTheme}`;
      recipePath = `assets/levels/${safeSlug}.toml (auto-validated & added to level_playlist.toml)`;
      recipeToml = `# Scaffolds a multi-room playable world, runs topological validation,
# adds NPCs + lights + force fields, and registers it in LevelManager!
# Next:
#   manifold shot --blueprint assets/levels/${safeSlug}.toml --out out/${safeSlug}.png`;
      break;
    case 'import':
      cliCommand = `manifold asset import ./my_texture.jpg --as ${safeSlug} --override brick`;
      recipePath = `Any .glb/.gltf, .png/.jpg/.webp, or .wav/.ogg -> Ready in 1 command`;
      recipeToml = `# 1-Command External Asset Importer:
#   .png / .jpg / .webp -> Resized 256x256 Albedo + auto Sobel Tangent Normal + auto ORM!
#   .glb / .gltf        -> Validated, normalized +Z-up feet-at-zero, SAH BVH verified!
#   .wav / .ogg         -> Copied & auto-registered in AudioCenter (audio_center.toml)!

manifold asset import ./hero_prop.glb --as ${safeSlug} --height 1.15
manifold asset import ./photo.png     --as ${safeSlug}_mat --override concrete
manifold asset import ./theme.wav     --as track_${safeSlug} --music`;
      break;
  }

  const activePreview = STUDIO_PREVIEWS[previewIdx];

  return (
    <div className="surface-card rounded-3xl overflow-hidden">
      {/* Top Asset Kind Selector */}
      <div className="px-6 py-4 border-b border-white/[0.06] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-mono text-sky-300">
          <Sparkles className="w-4 h-4" />
          <span>MANIFOLD ASSET FORGE · ZERO BOILERPLATE</span>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {ASSET_TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => switchKind(t.id)}
              className={`px-3 py-1 rounded-full text-xs font-mono transition cursor-pointer ${
                kind === t.id
                  ? 'bg-white text-slate-950 font-semibold'
                  : 'text-slate-400 hover:text-white bg-white/[0.03] border border-white/[0.06]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-white/[0.06]">
        {/* Left: Interactive Configurator + Generated Command + Live TOML Recipe */}
        <div className="lg:col-span-7 p-6 space-y-5 bg-[#04070e]">
          {/* Controls row */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <label className="space-y-1.5">
              <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                Asset Slug
              </span>
              <input
                value={slug}
                onChange={(e) => setSlug(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-white/[0.04] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
              />
            </label>

            {kind === 'mesh' && (
              <label className="space-y-1.5">
                <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  Template
                </span>
                <select
                  value={meshTpl}
                  onChange={(e) => {
                    setMeshTpl(e.target.value);
                    if (e.target.value === 'vehicle') setPreviewIdx(1);
                    if (e.target.value === 'crystal') setPreviewIdx(0);
                  }}
                  className="w-full px-3 py-2 rounded-xl bg-[#0b1120] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
                >
                  {MESH_TEMPLATES.map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
              </label>
            )}

            {kind === 'material' && (
              <label className="space-y-1.5">
                <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  Procedural Pattern
                </span>
                <select
                  value={matPattern}
                  onChange={(e) => setMatPattern(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-[#0b1120] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
                >
                  {MAT_PATTERNS.map((p) => (
                    <option key={p} value={p}>{p}</option>
                  ))}
                </select>
              </label>
            )}

            {kind === 'sfx' && (
              <label className="space-y-1.5">
                <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  Synth Preset
                </span>
                <select
                  value={sfxPreset}
                  onChange={(e) => setSfxPreset(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-[#0b1120] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
                >
                  {SFX_PRESETS.map((p) => (
                    <option key={p} value={p}>{p}</option>
                  ))}
                </select>
              </label>
            )}

            {kind === 'music' && (
              <>
                <label className="space-y-1.5">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    Genre Mood
                  </span>
                  <select
                    value={musicMood}
                    onChange={(e) => setMusicMood(e.target.value)}
                    className="w-full px-3 py-2 rounded-xl bg-[#0b1120] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
                  >
                    {MUSIC_MOODS.map((m) => (
                      <option key={m} value={m}>{m}</option>
                    ))}
                  </select>
                </label>
                <label className="space-y-1.5">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    Tempo ({bpm} BPM)
                  </span>
                  <input
                    type="range"
                    min={70}
                    max={160}
                    value={bpm}
                    onChange={(e) => setBpm(Number(e.target.value))}
                    className="w-full mt-2.5 minimal-slider"
                  />
                </label>
              </>
            )}

            {kind === 'npc' && (
              <label className="space-y-1.5">
                <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  NPC Role
                </span>
                <select
                  value={npcRole}
                  onChange={(e) => setNpcRole(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-[#0b1120] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
                >
                  {NPC_ROLES.map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
              </label>
            )}

            {kind === 'sky' && (
              <label className="space-y-1.5">
                <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  Atmosphere Mood
                </span>
                <select
                  value={skyMood}
                  onChange={(e) => setSkyMood(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-[#0b1120] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
                >
                  {SKY_MOODS.map((m) => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </label>
            )}

            {kind === 'level' && (
              <>
                <label className="space-y-1.5">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    Geometry
                  </span>
                  <select
                    value={levelMode}
                    onChange={(e) => setLevelMode(e.target.value)}
                    className="w-full px-3 py-2 rounded-xl bg-[#0b1120] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
                  >
                    <option value="hybrid">hybrid</option>
                    <option value="euclidean">euclidean</option>
                    <option value="non_euclidean">non_euclidean</option>
                  </select>
                </label>
                <label className="space-y-1.5">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    Theme
                  </span>
                  <select
                    value={levelTheme}
                    onChange={(e) => setLevelTheme(e.target.value)}
                    className="w-full px-3 py-2 rounded-xl bg-[#0b1120] border border-white/10 text-xs font-mono text-white focus:outline-none focus:border-sky-400/60"
                  >
                    {LEVEL_THEMES.map((t) => (
                      <option key={t} value={t}>{t}</option>
                    ))}
                  </select>
                </label>
              </>
            )}

            {(kind === 'mesh' || kind === 'material' || kind === 'npc' || kind === 'sky') && (
              <div className="space-y-1.5">
                <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  Primary / Accent
                </span>
                <div className="flex items-center gap-2">
                  <input
                    type="color"
                    value={primaryColor}
                    onChange={(e) => setPrimaryColor(e.target.value)}
                    className="w-9 h-9 rounded-lg bg-transparent border border-white/10 cursor-pointer"
                    title="Primary color"
                  />
                  <input
                    type="color"
                    value={accentColor}
                    onChange={(e) => setAccentColor(e.target.value)}
                    className="w-9 h-9 rounded-lg bg-transparent border border-white/10 cursor-pointer"
                    title="Accent color"
                  />
                  <span className="text-[11px] font-mono text-slate-400 truncate">
                    {primaryColor}
                  </span>
                </div>
              </div>
            )}

            {kind === 'import' && (
              <div className="sm:col-span-2 flex items-center gap-2.5 px-3 py-2 rounded-xl bg-sky-400/[0.06] border border-sky-400/20 text-xs text-sky-200">
                <Upload className="w-4 h-4 shrink-0" />
                <span>Drop in any `.glb`, `.png`/`.jpg` (auto Sobel Normal + ORM!), or `.wav`/`.ogg`.</span>
              </div>
            )}
          </div>

          {/* 1-Line CLI Command */}
          <div className="rounded-2xl bg-white/[0.03] border border-white/[0.08] p-3.5 space-y-2">
            <div className="flex items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
              <span className="flex items-center gap-1.5">
                <Terminal className="w-3.5 h-3.5 text-sky-400" />
                1-COMMAND CLI
              </span>
              <button
                onClick={() => {
                  void navigator.clipboard?.writeText(cliCommand);
                  setCopiedCmd(true);
                  setTimeout(() => setCopiedCmd(false), 1500);
                }}
                className="flex items-center gap-1 text-sky-300 hover:text-white cursor-pointer"
              >
                {copiedCmd ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                {copiedCmd ? 'Copied' : 'Copy'}
              </button>
            </div>
            <div className="font-mono text-xs text-sky-200 overflow-x-auto whitespace-nowrap">
              <span className="text-slate-500 mr-2">$</span>
              {cliCommand}
            </div>
          </div>

          {/* Editable TOML Recipe Preview */}
          <div className="rounded-2xl bg-black/50 border border-white/[0.07] overflow-hidden">
            <div className="px-3.5 py-2 border-b border-white/[0.06] flex items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
              <span className="truncate">{recipePath}</span>
              <button
                onClick={() => {
                  void navigator.clipboard?.writeText(recipeToml);
                  setCopiedToml(true);
                  setTimeout(() => setCopiedToml(false), 1500);
                }}
                className="shrink-0 flex items-center gap-1 text-slate-300 hover:text-white cursor-pointer"
              >
                {copiedToml ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                {copiedToml ? 'Copied' : 'Copy TOML'}
              </button>
            </div>
            <pre className="p-3.5 text-[11px] font-mono text-slate-300 leading-relaxed overflow-x-auto max-h-56">
              {recipeToml}
            </pre>
          </div>
        </div>

        {/* Right: Real GPU-Rendered `manifold asset preview` Studio Showcase */}
        <div className="lg:col-span-5 p-6 flex flex-col justify-between gap-4 bg-[#060912]">
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-mono text-slate-400 uppercase tracking-wider">
                Instant GPU Studio Preview
              </span>
              <span className="text-[10px] font-mono text-emerald-400">
                manifold asset preview
              </span>
            </div>

            <div className="relative aspect-video rounded-2xl overflow-hidden border border-white/10 bg-black">
              <img
                src={activePreview.img}
                alt={activePreview.label}
                className="w-full h-full object-cover"
              />
              <div className="absolute bottom-2.5 left-2.5 right-2.5 px-3 py-1.5 rounded-xl bg-black/70 backdrop-blur-md border border-white/10 text-[10px] font-mono text-slate-200 truncate">
                {activePreview.caption}
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {STUDIO_PREVIEWS.map((p, i) => (
                <button
                  key={p.id}
                  onClick={() => setPreviewIdx(i)}
                  className={`px-3 py-1 rounded-full text-[11px] font-mono transition cursor-pointer ${
                    previewIdx === i
                      ? 'bg-sky-400/20 text-sky-200 border border-sky-400/40'
                      : 'text-slate-400 hover:text-white bg-white/[0.03] border border-white/[0.06]'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="p-3.5 rounded-2xl bg-white/[0.025] border border-white/[0.06] space-y-1.5 text-xs text-slate-400 leading-relaxed">
            <div className="font-mono text-[11px] text-white">Live Auto-Discovery</div>
            <p>
              Edit any <code className="text-sky-300">.toml</code> recipe in{' '}
              <code className="text-slate-200">assets/recipes/</code> or drop external{' '}
              <code className="text-slate-200">.glb</code>, <code className="text-slate-200">.png</code>, or{' '}
              <code className="text-slate-200">.wav</code> files straight into <code className="text-slate-200">assets/</code> — Manifold compiles, registers, and ray-traces them automatically.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
