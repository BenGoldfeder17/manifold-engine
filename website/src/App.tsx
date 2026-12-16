import type { CSSProperties } from 'react';
import { Closing, Header, MainAction } from './components/SiteChrome';
import { LevelViewer } from './components/LevelViewer';
import { PortalLab } from './components/PortalLab';
import { AudioPlayer } from './components/AudioPlayer';
import { MaterialInspector } from './components/MaterialInspector';
import { ForgeCommand } from './components/ForgeCommand';
import { AGENTS_URL, AUDIO_DOC_URL, C, CodeWindow, Dots, GITHUB_URL, LIMITS_URL, README_URL, unbracket, unbracketHtml } from './components/ui';
import { LEVELS } from './data/catalog';

/* Every claim below is checkable in README.md, AGENTS.md, docs/ARCHITECTURE.md, docs/AUDIO.md, the CLI source or
   the release run's logs (issues/out/final); notes/site-overhaul.md lists where each one comes from. Terminal
   output is copied from those logs, with the column padding of the validate table reduced to single spaces and the
   long lines wrapped at 52 columns, as a terminal that wide shows them. */

/* deal (taste-skill): hero centred · palette cool-grey-cobalt · type outfit (the first pairing, funnel, failed hero-lines) · radius sharp · ground sky · nav-centre ·
   footer-dark · close-word · rhythm surface-pairs · buttons arrow · mark arc · effect silk-folds (hero frame) ·
   grounds bg-mist (#checks), bg-band (#portals) · moments pinned-chapters (#build), counter-rolls (#content) */

const QUICK_START = `git clone https://github.com/BenGoldfeder17/manifold-engine.git
cd manifold-engine

cargo run -p manifold-cli -- bake-assets   # write the 837 starter files into assets/
cargo run -p manifold-cli -- info          # list GPUs, backends and upscalers
cargo run -p euclidean-starter             # play the 10-level campaign
cargo run -p non-euclidean-backrooms       # play the non-Euclidean starter

cargo run -p manifold-cli -- new my-game --mode euclidean   # scaffold your own game in games/
cd games/my-game
cargo run -- --headless-shot out/my-game.png                # check that it renders
cargo run`;

/* README.md, the headless workflow: lines copied as written */
const QUICK_START_CHECKS = `# check a change without a window
cargo run -p manifold-cli -- levels validate
cargo run -p manifold-cli -- shot --blueprint assets/levels/zen_garden_sanctuary.toml --quality ultra --no-hud --out out/zen_garden.png
cargo run -p manifold-cli -- playtest --script assets/playtests/physics_proving_playtest.toml
cargo run -p manifold-cli -- agree --fixture all --meshes --shading physical`;

const BLUEPRINT_EXCERPT = `name = "Kinetic Physics Proving Grounds"
geometry_mode = "hybrid"

[[connections]]
from_room = "kinetic_atrium"
to_room = "low_g_dome"

[[force_fields]]
id = "kinetic_jump_pad"
kind = "jump_pad"
strength = 5.4`;

const PLAYTEST_RESULT = `{
  "passed": true,
  "total_frames": 57,
  "jump_pad_triggered": true,
  "water_entered": true,
  "talked_npcs": ["npc_cmdr_sato"],
  "failures": []
}`;

const CONSTRAINT_EXCERPT = `[[constraints]]
id = "pendulum_tether"
kind = "distance_rope"
rest_length = 0.95
break_force = 45.0

[[force_fields]]
kind = "gravity_zone"
strength = 0.25`;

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

/* The list pane of the app frame: the repository's level files, each with its validate result (all ten passed). */
const MODE_TONE: Record<string, string> = { Euclidean: '1', Hybrid: '3', 'Non-Euclidean': '4' };
const icon = (d: string) => `<svg class="ui-icon" viewBox="0 0 16 16">${d}</svg>`;
const FOLDER = '<path d="M2.5 4.5h4l1.2 1.5h5.8v6.5h-11z"/>';
const LEVEL_ROWS = LEVELS.map(
  (l) =>
    `<li class="ui-win__row" data-row><span class="ui-avatar" data-tone="${MODE_TONE[l.mode]}">${l.mode[0]}</span><span class="ui-win__who">${l.id}.toml</span><span class="ui-win__sub">${l.cells} cells · ${l.mode}</span><span class="ui-win__st is-done" data-st>OK</span><span class="ui-win__age">${l.cells}</span></li>`
).join('');
const FILES_WINDOW = `<div class="ui ui-panel ui-win" data-ui="window" data-open="Queued" data-work="Validating" data-done="OK">
  <div class="ui-win__bar">
    <span class="ui-dots" aria-hidden="true"><i></i><i></i><i></i></span>
    <span class="ui-win__crumb"><svg class="ui-brand" aria-hidden="true" viewBox="0 0 24 24" fill="currentColor"><path d="M2.5 21.5V12a9.5 9.5 0 0 1 19 0v9.5h-6V12a3.5 3.5 0 0 0-7 0v9.5z"/></svg>manifold-engine <i>/</i> assets <i>/</i> <b>levels</b></span>
    <span class="ui-spacer"></span>
    <span class="ui-win__search" aria-hidden="true">${icon('<circle cx="7" cy="7" r="4.5"/><path d="m10.5 10.5 3 3"/>')}<span class="ui-win__ph">Search</span><span class="ui-kbd">/</span></span>
  </div>
  <div class="ui-win__body">
    <nav class="ui-win__side" aria-hidden="true">
      <span class="ui-win__label">assets</span>
      <span class="ui-win__nav is-on">${icon(FOLDER)}levels<em>10</em></span>
      <span class="ui-win__nav">${icon(FOLDER)}playtests<em>3</em></span>
      <span class="ui-win__nav">${icon(FOLDER)}materials<em>128</em></span>
      <span class="ui-win__nav">${icon(FOLDER)}meshes<em>200</em></span>
      <span class="ui-win__nav">${icon(FOLDER)}npcs<em>20</em></span>
      <span class="ui-win__nav">${icon(FOLDER)}music<em>16</em></span>
    </nav>
    <div class="ui-win__main">
      <div class="ui-win__cols" aria-hidden="true"><span></span><span>Blueprint</span><span>Cells and geometry</span><span>Validate</span><span>Cells</span></div>
      <ul class="ui-win__rows">${LEVEL_ROWS}</ul>
    </div>
  </div>
</div>`;

/* The open pane: a terminal session from the release run (issues/out/final/levels_strict.log and agree_*.log). */
const VALIDATE = [
  ['euclidean_facility', 'cells=65 | reachable=62', 'euclidean=true | exit_steps=12'],
  ['scifi_reactor_station', 'cells=55 | reachable=54', 'euclidean=true | exit_steps=12'],
  ['medieval_arcane_sanctum', 'cells=55 | reachable=55', 'euclidean=false | exit_steps=6'],
  ['classical_marble_museum', 'cells=65 | reachable=64', 'euclidean=true | exit_steps=12'],
  ['industrial_warehouse_yard', 'cells=50 | reachable=48', 'euclidean=true | exit_steps=9'],
  ['non_euclidean_backrooms', 'cells=29 | reachable=29', 'euclidean=false | exit_steps=4'],
  ['nexus_citadel_hub', 'cells=70 | reachable=64', 'euclidean=false | exit_steps=10'],
  ['arctic_anomaly_observatory', 'cells=50 | reachable=49', 'euclidean=true | exit_steps=9'],
  ['physics_proving_grounds', 'cells=97 | reachable=95', 'euclidean=false | exit_steps=11'],
  ['zen_garden_sanctuary', 'cells=87 | reachable=86', 'euclidean=false | exit_steps=12'],
];
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const CWD = '<span class="ui-term__cwd">~/<span class="ui-term__up">src/</span>manifold-engine</span><span class="ui-term__sig">$</span>';
const out = (inner: string, cls = 'ui-term__log', extra = '') => `<div class="ui-term__ln ${cls}" data-term-out${extra}>${inner}</div>`;
const TERMINAL = `<div class="ui ui-panel ui-term" data-ui="terminal-run">
  <div class="ui-term__head">
    <span class="ui-dots" aria-hidden="true"><i></i><i></i><i></i></span>
    <span class="ui-term__title">manifold-engine</span>
    <span class="ui-meta">Vulkan</span>
    <span class="ui-spacer"></span>
  </div>
  <div class="ui-term__screen" data-term-screen>
    <div class="ui-term__track" data-term-track>
      <div class="ui-term__ln ui-term__cmd">${CWD}<span class="ui-term__typed" data-term-cmd>cargo run -p manifold-cli -- levels validate --strict</span></div>
      ${VALIDATE.map(([id, a, b]) => out(`<span class="ui-term__val">${unbracketHtml('[OK]')} ${id}</span>`, 'ui-term__log', ' data-term-step') + out(`<span class="ui-term__dim">  | ${a} | ${b}</span>`)).join('\n      ')}
      ${out('<span class="ui-term__val">All 10 registered levels in LevelManager passed validation.</span>', 'ui-term__sum')}
      ${out('', 'ui-term__gap', ' aria-hidden="true"')}
      ${out(`${CWD}<span class="ui-term__typed">cargo run -p manifold-cli -- agree</span>`, 'ui-term__cmd')}
      ${out('<span class="ui-term__typed">  --blueprint assets/levels/physics_proving_grounds.toml</span>', 'ui-term__cmd')}
      ${out(`<span class="ui-term__val">${esc("CPU/GPU Primary Ray Parity on 'NVIDIA RTX Spark N1X")}</span>`, 'ui-term__sum')}
      ${out(`<span class="ui-term__val">${unbracketHtml(esc("(6144-core Blackwell RTX GPU)' [Vulkan]: 57600/57600"))}</span>`, 'ui-term__sum')}
      ${out('<span class="ui-term__val">pixels matched (100.00%), max matched distance delta</span>', 'ui-term__sum')}
      ${out('<span class="ui-term__val">= 0.00003 cells</span>', 'ui-term__sum')}
      ${out('<span class="ui-term__ok"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4.5 8.3 2.4 2.4 4.6-5"/></svg></span><b>Passed</b><span class="ui-term__dim">exit code 0</span>', 'ui-term__done', ' data-term-done')}
      <div class="ui-term__ln ui-term__cmd" data-term-next>${CWD}<span class="ui-term__typed"></span><i class="ui-term__caret" aria-hidden="true"></i></div>
    </div>
  </div>
</div>`;

/** The hero's window: the shot command, what it printed, and the frame it wrote (zen_garden_sanctuary.log). */
function HeroWindow() {
  return (
    <div
      className="hero__window"
      data-fx="silk-folds"
      data-fx-seed="7"
      role="img"
      aria-label="A terminal running manifold shot on the Sakura Zen Garden Sanctuary level, beside the frame it rendered: a courtyard with a marble fountain, a lantern and an NPC in orange robes"
    >
      <div className="ly-piece ui ui-panel hero-win" aria-hidden="true">
        <div className="hero-win__bar">
          <Dots />
          <span className="hero-win__title">
            <b>manifold shot</b> · zen_garden_sanctuary.toml
          </span>
          <span className="hero-win__sp"></span>
          <span>Vulkan</span>
        </div>
        <div className="hero-win__body" data-ly-steps="900">
          <div className="hero-win__term">
            <p className="hero-win__cmd">
              <span className="hero-win__sig">$</span> cargo run -p manifold-cli -- shot --blueprint
              assets/levels/zen_garden_sanctuary.toml --out out/final/shots/zen_garden_sanctuary.png
            </p>
            <p data-step>
              {unbracket(
                "Rendered 'Sakura Zen Garden Sanctuary' (1280x720, quality=High, upscaler=FSR/TSR + RCAS, shader_compile=129.4ms) on NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU) [Vulkan]"
              )}
            </p>
            <p data-step className="hero-win__path">-&gt; out/final/shots/zen_garden_sanctuary.png</p>
          </div>
          <div className="hero-win__shot" data-step>
            <img src="/renders/release/zen_garden_sanctuary.jpg" srcSet="/renders/release/zen_garden_sanctuary-480.jpg 480w, /renders/release/zen_garden_sanctuary.jpg 1280w" sizes="(max-width: 639px) 320px, 380px" alt="" width={1280} height={720} fetchPriority="high" />
          </div>
        </div>
      </div>
    </div>
  );
}

const h2 = { '--h': 2 } as CSSProperties;

export function App() {
  return (
    <>
      <Header page="home" />
      <main id="top">
        <section className="hero hero--centred" data-enter aria-labelledby="hero-h">
          <div className="wrap">
            <div className="hero-text">
              <div className="hero__c">
                <a className="pill" href="#engine">
                  <span>New: physical PBR ray tracing, glass &amp; glTF skinning</span>
                  <span className="muted">See what&#39;s new</span>
                </a>
                <h1 id="hero-h">Game engine for LLMs and developers</h1>
                <p className="hero__lead">
                  Manifold Engine ray-traces every pixel on the GPU, in Euclidean and non-Euclidean worlds. You write games in
                  Rust and TOML and check them from the command line.
                </p>
                <div className="btn-row">
                  <MainAction />
                  <a className="btn btn--secondary" href="#start">
                    Read the quick start
                  </a>
                </div>
              </div>
              <HeroWindow />
            </div>
          </div>
        </section>

        {/* app-frame: the repository's level files beside a terminal session of the release run */}
        <section className="bg-mist" id="checks" aria-labelledby="checks-h">
          <div className="wrap">
            <div className="grid grid--top">
              <h2 id="checks-h" className="span-5">
                Every game level checked without a window
              </h2>
              <div className="span-6 start-7 stack-4">
                <p className="t-lead">
                  The <C>manifold</C> CLI validates levels, renders frames, runs scripted playtests and compares the CPU and
                  GPU tracers. Failures exit non-zero, so an agent or CI stops on them.
                </p>
                <a className="link" href={AGENTS_URL}>
                  Read the agent loop
                </a>
              </div>
            </div>
            <div
              className="ui app fill"
              role="img"
              aria-label="The repository's ten level blueprints, each marked OK, beside a terminal where levels validate --strict passes all ten and agree matches 57,600 of 57,600 pixels between the CPU and GPU tracers"
              data-ui-pause-host
            >
              <div className="app__pane app__pane--list" dangerouslySetInnerHTML={{ __html: FILES_WINDOW }} />
              <div className="app__pane app__pane--open" data-ui-loop dangerouslySetInnerHTML={{ __html: TERMINAL }} />
            </div>
          </div>
        </section>

        <section className="section" id="levels" aria-labelledby="levels-h">
          <div className="wrap">
            <LevelViewer
              head={
                <div className="section-head">
                  <h2 id="levels-h">Ten starter levels, rendered by the engine</h2>
                  <p>
                    Each level is a TOML blueprint in <C>assets/levels/</C>. These frames come from this release's headless
                    run on an NVIDIA RTX Spark N1X laptop GPU with Vulkan.
                  </p>
                </div>
              }
            />
          </div>
        </section>

        <section className="section" id="start" aria-labelledby="start-h">
          <div className="wrap">
            <div className="grid grid--top fill start-grid">
              <div className="span-5 split-col">
                <h2 id="start-h">From a clone to the 10-level campaign</h2>
                <p className="t-lead">
                  You need a Rust toolchain and a hardware GPU. Clone the repository, write the 837 starter files into{' '}
                  <C>assets/</C>, and play.
                </p>
                <a className="link" href={README_URL}>
                  Read the README
                </a>
              </div>
              <CodeWindow
                className="span-6 start-7 start-win"
                title="Quick start"
                meta="bash"
                code={QUICK_START}
                extra={QUICK_START_CHECKS}
                copyText={QUICK_START}
                label="Quick start commands"
              />
            </div>
          </div>
        </section>

        <section className="bg-band" id="portals" aria-labelledby="portals-h">
          <div className="wrap">
            <PortalLab />
          </div>
        </section>

        {/* pinned-chapters: one level, written, playtested and rendered, as the stage holds for a screen of scroll */}
        <section className="section" id="build" style={h2} data-moment="pinned-chapters" aria-labelledby="build-h">
          <div className="wrap mo-pc__grid">
            <div className="mo-pc__text">
              <h2 id="build-h">How a game level is written and checked</h2>
              <ol className="mo-pc__steps">
                <li className="mo-pc__step">
                  <h3>Write the game's blueprint in TOML</h3>
                  <p>Rooms, the portals between them, force fields, NPCs and quests go in one file, here the proving grounds' jump pad.</p>
                  <figure className="mo-pc__visual mo-pc__visual--lit">
                    <CodeWindow title="physics_proving_grounds.toml" meta="excerpt" code={BLUEPRINT_EXCERPT} label="An excerpt of the proving grounds blueprint" />
                  </figure>
                </li>
                <li className="mo-pc__step">
                  <h3>Playtest the game from a script</h3>
                  <p>The playtest command drives the player through the level and writes what happened as JSON. Unknown keys in a script are errors.</p>
                  <figure className="mo-pc__visual mo-pc__visual--lit">
                    <CodeWindow title="physics_proving_playtest.json" meta="result" code={PLAYTEST_RESULT} label="The playtest result: passed after 57 frames, with no failures" />
                  </figure>
                </li>
                <li className="mo-pc__step">
                  <h3>Render the game's frame headlessly</h3>
                  <p>The shot command writes the frame to a PNG without a window, and agree checks that the CPU and GPU tracers match.</p>
                  <figure className="mo-pc__visual mo-pc__visual--lit">
                    <img
                      src="/renders/release/physics_proving_grounds.jpg" srcSet="/renders/release/physics_proving_grounds-480.jpg 480w, /renders/release/physics_proving_grounds-800.jpg 800w, /renders/release/physics_proving_grounds.jpg 1280w" sizes="(max-width: 639px) 318px, (max-width: 1023px) 700px, 548px"
                      alt="The Kinetic Physics Proving Grounds rendered by the engine: a tiled atrium lit in teal, with crates, a pillar and NPCs, under the in-game HUD"
                      width={1280}
                      height={720}
                      loading="lazy"
                    />
                  </figure>
                </li>
              </ol>
            </div>
            <div className="mo-pc__visuals frame"></div>
          </div>
        </section>

        {/* features-2x2 over two screens, on the surface band with the audio section */}
        <section className="section g2 ground-surface" id="engine" aria-labelledby="engine-h">
          <div className="wrap">
            <div className="group">
              <div className="section-head">
                <h2 id="engine-h">Thirteen Rust crates on wgpu</h2>
                <p>Library crates do not use unsafe code, apart from the optional DLSS bindings.</p>
              </div>
              <div className="grid feat">
                <article className="card card--row card--open span-6 m-nolift">
                  <h3>Ray-traces every pixel on the GPU</h3>
                  <p>Stylised and physical (cd/m²) WGSL tracing: GGX reflections across portals, refractive glass, multi-bounce probes, RIS lights and an SVGF denoiser.</p>
                  <div className="panel">
                    <img
                      className="frame__img"
                      src="/renders/release/scifi_reactor_station.jpg" srcSet="/renders/release/scifi_reactor_station-480.jpg 480w, /renders/release/scifi_reactor_station.jpg 1280w" sizes="(max-width: 639px) 342px, 820px"
                      alt="The Helios orbital reactor station rendered by the engine: a tiled corridor, a lit reactor chamber through the doorway and an NPC in a yellow suit"
                      width={1280}
                      height={720}
                      loading="lazy"
                    />
                  </div>
                </article>
                <article className="card card--row card--open span-6 m-nolift">
                  <h3>Splits the screen for up to 4 players</h3>
                  <p>One renderer, HUD and gamepad per player; <C>--split vertical</C> sets the views side by side.</p>
                  <div className="panel">
                    <img
                      className="frame__img"
                      src="/renders/release/split_screen_2p.jpg" srcSet="/renders/release/split_screen_2p-480.jpg 480w, /renders/release/split_screen_2p.jpg 1280w" sizes="(max-width: 639px) 342px, 820px"
                      alt="The research facility level split into two views, top and bottom, one per local player, each with its own HUD"
                      width={1280}
                      height={720}
                      loading="lazy"
                    />
                  </div>
                </article>
              </div>
            </div>
            <div className="grid feat">
              <article className="card card--row card--open span-6 m-nolift">
                <h3>Moves bodies through portals</h3>
                <p>Friction and bounce per material, force fields, ropes, springs, motors, and crates that stack and shatter.</p>
                <div className="panel panel--code">
                  <div className="stage stage--fade-b">
                    <div className="at-rise fit to-edge" style={{ '--fit-max': '440px', '--ax': 'max(24px, 50% - 220px)', '--ay': '40px', '--ay-sm': '16px' } as CSSProperties}>
                      <CodeWindow title="physics_proving_grounds.toml" meta="excerpt" code={CONSTRAINT_EXCERPT} label="A rope constraint and a low-gravity zone from the proving grounds blueprint" />
                    </div>
                  </div>
                </div>
              </article>
              <article className="card card--row card--open span-6 m-nolift">
                <h3>Upscales on DX12, Vulkan and Metal</h3>
                <p>glTF 2.0 skinning with BVH refit, 2048 PBR maps, opacity micromaps, and TSR + RCAS upscaling on every GPU through wgpu.</p>
                <div className="panel">
                  <img
                    className="frame__img"
                    src="/renders/release/arctic_anomaly_observatory.jpg" srcSet="/renders/release/arctic_anomaly_observatory-480.jpg 480w, /renders/release/arctic_anomaly_observatory.jpg 1280w" sizes="(max-width: 639px) 342px, 1080px"
                    alt="The Borealis arctic observatory rendered by the engine: frosted blue walls, an NPC in a yellow suit and a lit doorway"
                    width={1280}
                    height={720}
                    loading="lazy"
                  />
                </div>
              </article>
            </div>
          </div>
        </section>

        <section className="section ground-surface" id="audio" aria-labelledby="audio-h">
          <div className="wrap">
            <div className="grid grid--top">
              <div className="span-5 audio-col">
                <h2 id="audio-h">Game music and sound, scored in TOML</h2>
                <p className="t-lead">
                  The Audio Center mixes five buses and plays 3D sound through portals. <C>score.toml</C> switches music on the
                  beat or bar; <C>palette.toml</C> re-skins engine sounds.
                </p>
                <a className="link" href={AUDIO_DOC_URL}>
                  Read the audio guide
                </a>
                <AudioPlayer />
              </div>
              <CodeWindow className="span-6 start-7 score-win" title="assets/audio/score.toml" meta="excerpt" code={SCORE_EXCERPT} label="An excerpt of a score from docs/AUDIO.md" />
            </div>
          </div>
        </section>

        <section className="section" id="content" aria-labelledby="content-h">
          <div className="wrap">
            <div className="grid grid--top">
              <div className="span-5 section-head content-head">
                <h2 id="content-h">837 starter files from one command</h2>
                <p>
                  <C>bake-assets</C> writes them into <C>assets/</C>. Games use them as they are, replace them, or make new ones
                  with the forge.
                </p>
              </div>
              <div className="span-6 start-7">
                <MaterialInspector />
              </div>
            </div>
            <div className="grid content-stats" data-moment="counter-rolls">
              <div className="span-3">
                <p className="t-stat">200</p>
                <p className="t-small muted">3D models in .glb, including 24 animated NPCs and creatures</p>
              </div>
              <div className="span-3">
                <p className="t-stat">128</p>
                <p className="t-small muted">PBR materials, each with three tileable 256x256 maps</p>
              </div>
              <div className="span-3">
                <p className="t-stat">65</p>
                <p className="t-small muted">audio clips: 49 sounds and 16 music tracks</p>
              </div>
              <div className="span-3">
                <p className="t-stat">20</p>
                <p className="t-small muted">sky and atmosphere presets</p>
              </div>
            </div>
          </div>
        </section>

        <section className="section" id="questions" aria-labelledby="questions-h">
          <div className="wrap">
            <div className="grid grid--top">
              <div className="span-5 section-head">
                <h2 id="questions-h">Questions and known limits</h2>
                <p>What is not finished, or not yet verified, in this release.</p>
                <a className="link" href={LIMITS_URL}>
                  Read the full list
                </a>
              </div>
              <div className="span-6 start-7 faq">
                <div className="faq__item">
                  <h3>Does DLSS work in the engine?</h3>
                  <p>It is experimental: CI does not build it, and it upscales the previous frame. TSR with RCAS is the supported upscaler.</p>
                </div>
                <div className="faq__item">
                  <h3>Which GPUs was this engine release tested on?</h3>
                  <p>Its GPU work was tested on Vulkan only. Both stylised and physical ray tracers need a hardware GPU; validation, playtests and the CPU path-traced reference run without one.</p>
                </div>
                <div className="faq__item">
                  <h3>Has split-screen run in a game window, or music been heard?</h3>
                  <p>Not yet. Split-screen was verified through the headless multi-view path and unit tests; scores and palettes by offline renders and numeric checks.</p>
                </div>
                <div className="faq__item">
                  <h3>Can engine portals go in floors or ceilings?</h3>
                  <p>No. Portals sit on vertical walls at floor level.</p>
                </div>
                <div className="faq__item">
                  <h3>What license is the engine under?</h3>
                  <p>Free for personal and non-commercial projects (nothing sold or monetized). Commercial products and business use require a separate commercial license exclusively from Ben Goldfeder. See the <a href="/license">License</a>.</p>
                </div>
                <div className="faq__item">
                  <h3>Does the engine support glTF skinning and glass?</h3>
                  <p>Yes. glTF 2.0 import supports linear-blend skinning with BVH refit, tangent-space normal/ORM/emissive maps, texture transforms, and physical thin or solid glass transmission. Morph targets are not supported yet.</p>
                </div>
              </div>
            </div>
          </div>
        </section>
        <section className="section" id="forge" aria-labelledby="forge-h">
          <div className="wrap">
            <ForgeCommand
              head={
                <div className="section-head">
                  <h2 id="forge-h">One engine command makes a mesh, sound or level</h2>
                  <p>Unknown names are errors that list the valid ones, and built-in assets are never replaced without <C>--force</C>.</p>
                </div>
              }
            />
          </div>
        </section>

      </main>
      <Closing />
    </>
  );
}

export default App;

export { GITHUB_URL };
