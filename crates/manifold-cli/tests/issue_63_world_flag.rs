//! `--world <file.ron|.json>` on the world-source subcommands and the playtest `world` key
//! (GitHub issue 63: the verification CLI accepted only blueprints).

use std::path::{Path, PathBuf};
use std::process::Command;

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{LevelMeta, Plane, Pose, World};

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_cli_issue63_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// A 3x3 lit room with one sloped floor cell, something only `WorldBuilder` can make.
fn small_world() -> World {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(3, 3, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 1);
    b.cell_mut(r.at(2, 2)).floor = Plane::sloped(0.0, 0.2, 0.0);
    b.finish(LevelMeta {
        name: "issue63 room".into(),
        spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

fn run(cwd: &Path, args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_manifold"))
        .args(args)
        .current_dir(cwd)
        .env_remove("MANIFOLD_ASSETS_DIR")
        .output()
        .expect("run the manifold binary");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn validate_accepts_a_world_file() {
    let dir = scratch_dir("validate");
    let w = small_world();
    std::fs::write(dir.join("w.ron"), w.to_ron_string().unwrap()).unwrap();
    std::fs::write(dir.join("w.json"), w.to_json_string().unwrap()).unwrap();

    for file in ["w.ron", "w.json"] {
        let (ok, stdout, stderr) = run(&dir, &["validate", "--world", file]);
        assert!(ok, "validate --world {file} failed:\n{stdout}\n{stderr}");
        let report: serde_json::Value =
            serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("not a JSON report ({e}):\n{stdout}"));
        assert_eq!(report["errors"].as_array().map(Vec::len), Some(0), "{stdout}");
        // The report is of the world in the file (9 cells), not of the procedural default.
        assert_eq!(report["stats"]["cells"].as_u64(), Some(9), "{stdout}");
    }

    std::fs::write(dir.join("w.txt"), "whatever").unwrap();
    let (ok, stdout, stderr) = run(&dir, &["validate", "--world", "w.txt"]);
    assert!(!ok, "a .txt world must fail:\n{stdout}");
    assert!(stderr.contains(".ron") && stderr.contains(".json"), "{stderr}");

    let (ok, _, stderr) = run(&dir, &["validate", "--world", "w.ron", "--blueprint", "b.toml"]);
    assert!(!ok);
    assert!(stderr.contains("--world") && stderr.contains("--blueprint"), "{stderr}");

    // A garbled file is an error naming the format, not a panic or the default world.
    std::fs::write(dir.join("bad.json"), "{\"cells\": 3}").unwrap();
    let (ok, _, stderr) = run(&dir, &["validate", "--world", "bad.json"]);
    assert!(!ok);
    assert!(stderr.contains("JSON"), "{stderr}");

    // A world with a NaN floor written to RON reads back and fails validation (exit 1).
    let mut nan = small_world();
    nan.cells[4].floor.z = f32::NAN;
    if let Ok(text) = nan.to_ron_string() {
        std::fs::write(dir.join("nan.ron"), text).unwrap();
        let (ok, stdout, stderr) = run(&dir, &["validate", "--world", "nan.ron"]);
        assert!(!ok, "a NaN world must not validate:\n{stdout}\n{stderr}");
    }

    let (ok, stdout, _) = run(&dir, &["validate", "--help"]);
    assert!(ok && stdout.contains("--world <file.ron|.json>"), "{stdout}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn playtest_script_with_world_key() {
    let dir = scratch_dir("playtest");
    std::fs::create_dir_all(dir.join("levels")).unwrap();
    std::fs::create_dir_all(dir.join("playtests")).unwrap();
    std::fs::write(dir.join("levels/room.ron"), small_world().to_ron_string().unwrap()).unwrap();

    // Found relative to the script's folder's parent, as blueprints are.
    let script = "name = \"world key\"\nworld = \"levels/room.ron\"\n\
        [[steps]]\nlabel = \"walk\"\nframes = 30\nmove_forward = 0.5\n\
        [[steps]]\njump = true\nframes = 20\n\
        [expect]\nplayer_alive = true\nevents = [\"PlayerJumped\"]\n";
    std::fs::write(dir.join("playtests/world.toml"), script).unwrap();
    let (ok, stdout, stderr) = run(&dir, &["playtest", "--script", "playtests/world.toml"]);
    assert!(ok, "playtest with a world file failed:\n{stdout}\n{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("JSON report");
    assert_eq!(report["passed"], serde_json::Value::Bool(true), "{stdout}");
    assert_eq!(report["total_frames"].as_u64(), Some(50), "{stdout}");

    let both = "name = \"both\"\nworld = \"levels/room.ron\"\nblueprint = \"levels/x.toml\"\n";
    std::fs::write(dir.join("playtests/both.toml"), both).unwrap();
    let (ok, _, stderr) = run(&dir, &["playtest", "--script", "playtests/both.toml"]);
    assert!(!ok, "a script with both keys must fail");
    assert!(stderr.contains("world") && stderr.contains("blueprint"), "{stderr}");

    std::fs::write(dir.join("playtests/neither.toml"), "name = \"neither\"\n").unwrap();
    let (ok, _, stderr) = run(&dir, &["playtest", "--script", "playtests/neither.toml"]);
    assert!(!ok, "a script with neither key must fail");
    assert!(stderr.contains("world") && stderr.contains("blueprint"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Writes `empty.ron` (no cells) and `spawn_oob.ron` (spawn cell 99 of 9) into `dir`.
fn write_unhostable_worlds(dir: &Path) {
    std::fs::write(dir.join("empty.ron"), World::default().to_ron_string().unwrap()).unwrap();
    let mut oob = small_world();
    oob.meta.spawn.cell = 99;
    std::fs::write(dir.join("spawn_oob.ron"), oob.to_ron_string().unwrap()).unwrap();
}

#[test]
fn world_with_no_cells_or_spawn_outside_is_not_run() {
    let dir = scratch_dir("unhostable");
    std::fs::create_dir_all(dir.join("levels")).unwrap();
    std::fs::create_dir_all(dir.join("playtests")).unwrap();
    write_unhostable_worlds(&dir.join("levels"));

    for (file, expect) in [("empty.ron", "no cells"), ("spawn_oob.ron", "outside the world")] {
        let script = format!(
            "name = \"bad world\"\nworld = \"levels/{file}\"\n[[steps]]\nframes = 5\nmove_forward = 0.5\n"
        );
        std::fs::write(dir.join("playtests/bad.toml"), script).unwrap();
        let (ok, stdout, stderr) = run(&dir, &["playtest", "--script", "playtests/bad.toml"]);
        assert!(!ok, "a playtest on {file} must fail:\n{stdout}\n{stderr}");
        assert!(stderr.contains(expect), "playtest {file}: {stderr}");

        let world = format!("levels/{file}");
        // Refused before any GPU work, so the message is the same with or without a GPU.
        for cmd in [
            vec!["shot", "--world", world.as_str(), "--out", "out/x.png", "--size", "64x36"],
            vec!["agree", "--world", world.as_str()],
            vec!["bench", "--world", world.as_str(), "--frames", "1"],
        ] {
            let (ok, stdout, stderr) = run(&dir, &cmd);
            assert!(!ok, "{cmd:?} must fail:\n{stdout}\n{stderr}");
            assert!(stderr.contains(expect), "{cmd:?}: {stderr}");
        }

        // validate still reports on such a world rather than refusing to read it.
        let (_, stdout, stderr) = run(&dir, &["validate", "--world", world.as_str()]);
        assert!(serde_json::from_str::<serde_json::Value>(&stdout).is_ok(), "{stdout}\n{stderr}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn world_or_blueprint_flag_without_a_value_is_an_error() {
    let dir = scratch_dir("novalue");
    for (cmd, flag) in [("validate", "--world"), ("agree", "--world"), ("validate", "--blueprint")] {
        let (ok, stdout, stderr) = run(&dir, &[cmd, flag]);
        assert!(!ok, "`{cmd} {flag}` with no file must fail, not check the default world:\n{stdout}");
        assert!(stderr.contains(&format!("{flag} needs a file")), "`{cmd} {flag}`: {stderr}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
