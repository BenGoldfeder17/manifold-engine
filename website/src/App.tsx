import { useState, type ReactNode } from 'react';
import { Footer, Header } from './components/SiteChrome';
import { LevelViewer } from './components/LevelViewer';
import { PortalLab } from './components/PortalLab';
import { AudioPlayer } from './components/AudioPlayer';
import { MaterialInspector } from './components/MaterialInspector';
import { ForgeCommand } from './components/ForgeCommand';
import {
  AGENTS_URL,
  AUDIO_DOC_URL,
  ButtonLink,
  C,
  CodeBlock,
  GITHUB_URL,
  H3,
  LIMITS_URL,
  Section,
  Tabs,
  TextLink,
} from './components/ui';
import { levelImage } from './data/catalog';

/* Every claim below is checkable in README.md, AGENTS.md, docs/ARCHITECTURE.md, docs/AUDIO.md, the CLI
   source or the release run's logs; notes/site-overhaul.md lists where each one comes from. */

const QUICK_START = `git clone https://github.com/BenGoldfeder17/manifold-engine.git
cd manifold-engine

cargo run -p manifold-cli -- bake-assets   # write the 836 starter files into assets/
cargo run -p manifold-cli -- info          # list GPUs, backends and upscalers
cargo run -p euclidean-starter             # play the 10-level campaign
cargo run -p non-euclidean-backrooms       # play the non-Euclidean starter

cargo run -p manifold-cli -- new my-game --mode euclidean   # scaffold your own game in games/`;

/** Commands and the output they printed in this release's verification run. */
const CHECKS = [
  {
    id: 'validate',
    label: 'Validate',
    title: 'Validate every level',
    cmd: 'cargo run -p manifold-cli -- levels validate --strict',
    out: `  [OK]   euclidean_facility         | cells=65  | reachable=62  | euclidean=true  | exit_steps=12
  [OK]   non_euclidean_backrooms    | cells=29  | reachable=29  | euclidean=false | exit_steps=4
  [OK]   physics_proving_grounds    | cells=97  | reachable=95  | euclidean=false | exit_steps=11
  ...
All 10 registered levels in LevelManager passed validation.`,
  },
  {
    id: 'agree',
    label: 'CPU and GPU agree',
    title: 'Compare the CPU and GPU tracers',
    cmd: 'cargo run -p manifold-cli -- agree --blueprint assets/levels/physics_proving_grounds.toml',
    out: `CPU/GPU Primary Ray Parity on 'NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)' [Vulkan]:
57600/57600 pixels matched (100.00%), max matched distance delta = 0.00003 cells`,
  },
  {
    id: 'playtest',
    label: 'Playtest',
    title: 'Run a scripted playtest',
    cmd: 'cargo run -p manifold-cli -- playtest --script assets/playtests/physics_proving_playtest.toml',
    out: `{
  "passed": true,
  "total_frames": 57,
  "jump_pad_triggered": true,
  "water_entered": true,
  ...
  "failures": []
}`,
  },
  {
    id: 'shot',
    label: 'Screenshot',
    title: 'Render a frame headlessly',
    cmd: 'cargo run -p manifold-cli -- shot --blueprint assets/levels/zen_garden_sanctuary.toml --out out/final/shots/zen_garden_sanctuary.png',
    out: `Rendered 'Sakura Zen Garden Sanctuary' (1280x720, quality=High, upscaler=FSR/TSR + RCAS,
shader_compile=129.4ms) on NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU) [Vulkan]
-> out/final/shots/zen_garden_sanctuary.png`,
  },
];

const SCORE_EXCERPT = `[states.hunt]
layers = [
  { clip = "hunt_bass" },
  { clip = "hunt_drums",   param = "intensity",   curve = [[0.3, 0.0], [0.6, 1.0]] },
  { clip = "hunt_strings", param = "warden_near", curve = [[0.0, 0.0], [1.0, 0.9]] },
]

[[transitions]]
from = "explore"
to = "hunt"
sync = "bar"
fade = 0.5
bridge = "bridge_to_hunt"

[[auto]]
param = "threat"
above = 0.5
below = 0.15
state = "hunt"`;

const NEW_IN_RELEASE: ReactNode[] = [
  'Local co-op for up to four players, with split-screen and one gamepad per player.',
  'Data-driven weapons: semi-auto, full-auto and burst fire, magazines and reloads, pellets and spread, recoil, explosive projectiles. Defined in strict TOML.',
  'An Audio Center you can score: music states that switch on the beat or bar, stems driven by parameters, stingers, and a sound palette that re-skins engine sounds.',
  'First-person view models, mesh pitch and roll, 1,024 sprites per frame with tint, and decals on floors, walls and ceilings. New sprite kinds and decals come from PNG files.',
  'Mipmapped mesh textures, opt-in 1024x1024 texture layers, and glTF import at real scale with the authored origin.',
  'Void levels with a kill plane, opt-in wall-running, hostile NPCs that path around low props, and reachability warnings from validate.',
  <>Input per gamepad, 16 ability slots, reload and aim actions, and a <C>--fullscreen</C> flag.</>,
];

const SUBSYSTEMS = [
  {
    title: 'Rendering',
    body: 'A WGSL ray tracer on wgpu: soft area-light and sun shadows, reflections across portals, one-bounce diffuse GI and an edge-aware denoiser. TSR with AMD FidelityFX RCAS sharpening upscales on every GPU.',
  },
  {
    title: 'Worlds',
    body: 'Rooms are cells joined by portals. One model holds ordinary buildings, open-sky courtyards and impossible spaces, in Euclidean, non-Euclidean and hybrid levels.',
  },
  {
    title: 'Physics',
    body: 'Friction and bounce per material, force fields (low gravity, buoyancy, wind, vortices, jump pads), ropes, springs, rails and motors, stacking crates and shatter debris. All of it works through portals.',
  },
  {
    title: 'Gameplay',
    body: 'Levels are TOML blueprints with NPCs, branching dialogue, quests, doors, triggers and event rules. A Level Manager runs the 10-level campaign with checkpoints that restore the whole level.',
  },
  {
    title: 'Meshes',
    body: 'glTF 2.0 import and export with base-colour textures and named animation clips, traced on the GPU through a BVH, up to 65,536 mesh instances per frame.',
  },
  {
    title: 'Tooling',
    body: 'The manifold CLI validates levels, renders frames, runs scripted playtests and compares the CPU and GPU tracers without opening a window. Failures exit non-zero, so they can gate CI.',
  },
];

const COUNTS: Array<[string, string]> = [
  ['200', '.glb models'],
  ['128', 'PBR materials'],
  ['64', 'audio clips'],
  ['20', 'NPC templates'],
  ['20', 'sky presets'],
  ['10', 'levels'],
];

const LIMITS = [
  'NVIDIA DLSS is experimental: CI does not build it, and it upscales the previous frame. TSR with RCAS is the supported upscaler.',
  'Split-screen was verified through the headless multi-view path and unit tests, not yet in a real window.',
  'Audio scores and palettes were verified by offline renders and numeric checks, not yet by listening.',
  "This release's GPU work was tested on Vulkan only.",
  'Portals sit on vertical walls at floor level. There are no floor or ceiling portals.',
  'glTF import has no skinning or morph targets, and there is no translucency.',
  'The ray tracer needs a hardware GPU. Validation, playtests and CPU previews run without one.',
];

/** The headless checks, one at a time: the command and what it printed in the release run. */
function Checks() {
  const [active, setActive] = useState(CHECKS[0].id);
  const c = CHECKS.find((x) => x.id === active)!;
  return (
    <div className="mt-6">
      <Tabs label="Headless check" items={CHECKS} value={active} onChange={setActive} />
      <CodeBlock className="mt-6" title={c.title} code={`$ ${c.cmd}\n${c.out}`} copyText={c.cmd} />
    </div>
  );
}

export function App() {
  return (
    <div id="top" className="min-h-screen">
      <Header />
      <main id="main">
        {/* Hero: what it is, in plain words, next to a real frame. */}
        <section aria-labelledby="hero-title">
          <div className="mx-auto grid max-w-6xl grid-cols-1 items-center gap-10 px-5 pb-16 pt-12 sm:px-6 lg:grid-cols-2 lg:gap-12 lg:pb-24 lg:pt-20">
            <div>
              <h1 id="hero-title" className="text-h1 font-semibold text-fg lg:text-h1-lg">
                A ray-traced 3D engine in Rust, for Euclidean and <span className="whitespace-nowrap">non-Euclidean</span> worlds.
              </h1>
              <p className="mt-6 max-w-[54ch] text-body text-muted sm:text-lead">
                Manifold Engine has no editor. You build a game in Rust and TOML and check it from the command line,
                with screenshots, playtests and validators that need no window. It is made for LLM coding agents and
                the people who work with them.
              </p>
              <div className="mt-8 flex flex-wrap gap-3">
                <ButtonLink href={GITHUB_URL} variant="primary" external>
                  View on GitHub
                </ButtonLink>
                <ButtonLink href="#start">Quick start</ButtonLink>
              </div>
              <p className="mt-6 text-small text-muted">
                Open source, MIT or Apache-2.0. Runs on DX12, Vulkan and Metal through wgpu.
              </p>
            </div>
            <figure>
              <img
                src={levelImage('zen_garden_sanctuary')}
                alt="A courtyard with a marble fountain, a lantern, an NPC in orange robes and doorways into other rooms, with the engine's HUD at the edges."
                width={1280}
                height={720}
                fetchPriority="high"
                className="block aspect-video w-full rounded-ui border border-line object-cover"
              />
              <figcaption className="mt-3 text-caption text-muted">
                Sakura Zen Garden Sanctuary, one of the starter levels, rendered by the engine without a window.
              </figcaption>
            </figure>
          </div>
        </section>

        <Section
          id="levels"
          title="Ten starter levels"
          lead={
            <>
              Each level is a TOML blueprint in <C>assets/levels/</C>. These frames come from this release's
              verification run, rendered headlessly on an NVIDIA RTX Spark N1X laptop GPU with Vulkan.
            </>
          }
        >
          <LevelViewer />
        </Section>

        <Section
          id="engine"
          title="What is in the engine"
          lead="Thirteen Rust crates on wgpu. Library crates do not use unsafe code, apart from the optional DLSS bindings."
        >
          <div className="grid grid-cols-1 gap-10 lg:grid-cols-2 lg:gap-12">
            <figure>
              <img
                src="/renders/release/split_screen_2p.jpg"
                alt="The research facility level split into two views, top and bottom, one per local player, each with its own HUD."
                width={1280}
                height={720}
                loading="lazy"
                className="block aspect-video w-full rounded-ui border border-line object-cover"
              />
              <figcaption className="mt-3 text-caption text-muted">
                Two local players, split top and bottom, captured with <C>--headless-shot</C> and{' '}
                <C>--players 2</C>.
              </figcaption>
            </figure>
            <div>
              <H3>New in this release</H3>
              <ul className="mt-4 space-y-3 text-small text-muted">
                {NEW_IN_RELEASE.map((item, i) => (
                  <li key={i} className="border-l border-line pl-4">
                    {item}
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="mt-16 grid grid-cols-1 gap-x-12 gap-y-10 sm:grid-cols-2 lg:grid-cols-3">
            {SUBSYSTEMS.map((s) => (
              <div key={s.title}>
                <H3>{s.title}</H3>
                <p className="mt-3 text-small text-muted">{s.body}</p>
              </div>
            ))}
          </div>
        </Section>

        <Section
          id="portals"
          title="Space does not have to be Euclidean"
          lead="Glue any wall of a cell to any other wall, and rays, players, NPCs and projectiles follow. Mirror portals, cone singularities, pocket rooms, endless ramps and hyperbolic halls are built this way, and a game can open and close portals while it runs."
        >
          <PortalLab />
        </Section>

        <Section
          id="audio"
          title="Music and sound, scored in TOML"
          lead={
            <>
              The Audio Center mixes five buses and plays 3D sound through portals. A game describes its music in{' '}
              <C>score.toml</C>: states that switch on the beat, bar or loop end, stems that follow parameters such
              as threat or health, and stingers. <C>palette.toml</C> re-skins any engine sound with variation, and{' '}
              <C>manifold audio validate</C> checks both.
            </>
          }
        >
          <div className="grid grid-cols-1 gap-10 lg:grid-cols-2 lg:gap-12">
            <div>
              <CodeBlock title="assets/audio/score.toml (excerpt)" code={SCORE_EXCERPT} />
              <p className="mt-3 text-small text-muted">
                From the worked example in <TextLink href={AUDIO_DOC_URL}>docs/AUDIO.md</TextLink>.
              </p>
            </div>
            <AudioPlayer />
          </div>
        </Section>

        <Section
          id="assets"
          title="Starter content, and a forge for more"
          lead={
            <>
              <C>bake-assets</C> writes 836 files into <C>assets/</C>. Games can use them as they are, replace them,
              or make new ones with one command.
            </>
          }
        >
          <dl className="grid grid-cols-3 gap-x-8 gap-y-6 sm:grid-cols-3 lg:grid-cols-6">
            {COUNTS.map(([n, label]) => (
              <div key={label}>
                <dt className="sr-only">{label}</dt>
                <dd className="text-h2 font-semibold text-fg">{n}</dd>
                <dd className="text-small text-muted">{label}</dd>
              </div>
            ))}
          </dl>

          <div className="mt-16">
            <H3>Materials</H3>
            <p className="mt-2 mb-6 max-w-[62ch] text-small text-muted">
              Every built-in material ships as three seamless maps. Pick one to see them.
            </p>
            <MaterialInspector />
          </div>

          <div className="mt-16">
            <H3>Make your own</H3>
            <p className="mt-2 mb-6 max-w-[62ch] text-small text-muted">
              One command makes a mesh, material, sound, music track, NPC, sky or level. Unknown names are errors that
              list the valid ones, and built-in assets are never replaced without <C>--force</C>.
            </p>
            <ForgeCommand />
          </div>
        </Section>

        <Section
          id="start"
          title="Get started"
          lead="You need a Rust toolchain and a GPU. Clone the repository, write the starter content, and play."
        >
          <CodeBlock title="Quick start" code={QUICK_START} />

          <div className="mt-16 max-w-[62ch]">
            <H3>Checks that need no window</H3>
            <p className="mt-2 text-small text-muted">
              An agent, or CI, runs these after each change and reads the result. The output shown is from this
              release's run. The full loop is in <TextLink href={AGENTS_URL}>AGENTS.md</TextLink>.
            </p>
          </div>
          <Checks />
        </Section>

        <Section
          id="limits"
          title="Limits"
          lead={
            <>
              What is not finished or not yet verified. The full list is under{' '}
              <TextLink href={LIMITS_URL}>Known Limitations</TextLink> in the README.
            </>
          }
        >
          <ul className="grid grid-cols-1 gap-x-12 gap-y-3 text-small text-muted lg:grid-cols-2">
            {LIMITS.map((l) => (
              <li key={l} className="border-l border-line pl-4">
                {l}
              </li>
            ))}
          </ul>
        </Section>
      </main>
      <Footer />
    </div>
  );
}

export default App;
