# games/

Game crates scaffolded with `manifold new <slug>` are created here.

Each game is a **workspace of its own** (its own `[workspace]` and `Cargo.lock`). The engine's
root `Cargo.toml` excludes `games/`, so building a game never changes the engine's `Cargo.lock`.
Build and run a game from inside its folder:

```bash
cargo run -p manifold-cli -- new my-dream-game --mode euclidean
cd games/my-dream-game
cargo run -- --headless-shot out/my-dream-game.png   # check it renders
cargo run -- --export-audio out/game_audio          # sounds made in code, for `manifold audio ... --dir`
cargo run                                            # play it
```

What `manifold new` writes for a game inside this checkout (`games/<slug>`, or any `--dir`
inside the checkout):

- `Cargo.toml` with `[workspace]`, the engine crates by relative path
  (`manifold-app = { path = "../../crates/manifold-app" }`) and a copy of the engine's
  `[profile.*]` tables.
- `Cargo.lock`: a copy of the engine's, so the game builds with the engine's pinned versions
  (offline too). Cargo drops the entries the game does not use on the first build.
- `.cargo/config.toml` with `[build] target-dir = "../../target"`: the game builds into the
  engine's `target/`, so the third-party crates the engine has already built (wgpu, naga, winit,
  image, ...) are reused. Cargo reads this file only when it runs inside the game's folder (or
  below), not with `--manifest-path` from the engine root. The engine crates themselves are
  compiled once more for games (about 30 s on the development machine): outside the engine
  workspace cargo passes their sources to rustc by a different path, so it cannot reuse the
  engine workspace's own builds of them. All games in the checkout then share that build.
- `src/main.rs`, which falls back to the engine's `assets/` through
  `concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets")`, and `levels/main_level.toml`.

A game with an assets folder of its own runs with `cargo run -- --assets assets --assets
../../assets` from its folder: its sounds and `config/controls.toml` come first and the engine's
fill in the rest (meshes, textures and levels are read from one folder; see AGENTS.md, *Assets
folder*).

To keep a game outside this repository, pass `--dir <path>` to `manifold new`: the generated
`Cargo.toml` points at this engine checkout by absolute path, the game has its own `target/`
(a `.gitignore` lists it) and no `Cargo.lock` until its first build.

`manifold new <slug> --member` scaffolds the old layout instead: a member of the engine
workspace (the folder must be directly under `games/`), using the workspace's dependencies and
profiles. Add `"games/<slug>"` to `members` in the root `Cargo.toml` by hand (an explicit member
wins over `exclude`), then `cargo run -p <slug>`; building it adds the game to the engine's
`Cargo.lock`, so leave that change out of engine commits.

This file keeps the folder in git; it is not a crate and is ignored by Cargo.
