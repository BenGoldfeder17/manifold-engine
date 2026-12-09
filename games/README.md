# games/

Game crates scaffolded with `manifold new <slug>` are created here.

Every folder in `games/` that holds a `Cargo.toml` is a member of the engine workspace
(`"games/*"` in the root `Cargo.toml`), so a new game builds against the engine crates and shares
the workspace `target/` directory:

```bash
cargo run -p manifold-cli -- new my-dream-game --mode euclidean
cargo run -p my-dream-game
```

To keep a game outside this repository, pass `--dir <path>` to `manifold new`: the generated
`Cargo.toml` is then a standalone workspace that points at this engine checkout by absolute path.

This file keeps the folder in git; it is not a crate and is ignored by Cargo.
