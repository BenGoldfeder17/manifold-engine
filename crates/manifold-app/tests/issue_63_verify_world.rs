//! `manifold_app::verify_world`: the validate / map / agree / shot loop for a world built in Rust
//! (GitHub issue 63).

use std::path::PathBuf;

use manifold_app::verify_world;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Light, Plane, Pose, World};
use manifold_render::BackendPreference;

fn out_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("manifold_issue63_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// Two lit rooms joined by a mirrored seam, one sloped floor cell.
fn world() -> World {
    let mut b = WorldBuilder::new();
    let a = b.euclidean_room(3, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 1);
    let r = b.euclidean_room(2, 2, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 1);
    b.cell_mut(a.at(1, 1)).floor = Plane::sloped(0.0, 0.15, 0.0);
    b.cell_mut(r.at(1, 1)).light = Light::On;
    b.seam(&a, 0, 0, &r, 2, 0, 2, EdgeKind::Open, true, 0.0);
    b.finish(LevelMeta {
        name: "verify".into(),
        geometry_mode: GeometryMode::NonEuclidean,
        spawn: Pose::new(a.at(0, 0), 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    })
}

/// Luma spread (95th minus 5th percentile, 0..255) of a PNG: a frame showing the room (floor,
/// walls, ceiling, a lit cell) has a wide one; an empty or fog-only frame a narrow one.
fn luma_spread(path: &std::path::Path) -> f32 {
    let rgba = manifold_assets::load_rgba_256(path).expect("decode the shot");
    let mut luma: Vec<f32> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32)
        .collect();
    luma.sort_by(f32::total_cmp);
    luma[luma.len() * 95 / 100] - luma[luma.len() * 5 / 100]
}

#[test]
fn verify_world_reports_validation_and_map_without_needing_a_gpu() {
    let w = world();
    let dir = out_dir("ok");
    // The spawn view, and one looking through the mirrored seam from the other room.
    let poses = [w.meta.spawn, Pose::new(6, 0.5, 0.5, std::f32::consts::PI)];
    let rep = verify_world(&w, &poses, &dir, BackendPreference::Auto).expect("no I/O error");
    assert!(rep.validation.ok(), "{:?}", rep.validation.errors);
    let map = rep.map_png.clone().expect("a map");
    assert_eq!(map, dir.join("map.png"));
    assert!(std::fs::metadata(&map).map(|m| m.len() > 100).unwrap_or(false));
    assert!(rep.bad_poses.is_empty(), "{:?}", rep.bad_poses);
    assert_eq!(rep.poses.len(), 2);
    match &rep.gpu {
        Ok(adapter) => {
            assert!(!adapter.is_empty());
            for (i, (pose, parity, shot)) in rep.poses.iter().enumerate() {
                assert_eq!(*pose, poses[i]);
                let p = parity.expect("parity ran");
                assert!(p.agreement_ratio >= 0.995, "pose {i}: {p:?}");
                let shot = shot.clone().expect("a shot");
                assert_eq!(shot, dir.join(format!("shot_{i}.png")));
                let png = std::fs::read(&shot).expect("shot written");
                assert_eq!(&png[1..4], b"PNG");
                let spread = luma_spread(&shot);
                assert!(spread > 40.0, "pose {i}: the shot is near uniform (luma p5..p95 {spread})");
            }
            assert!(rep.ok());
        }
        Err(why) => {
            eprintln!("GPU checks skipped: {why}");
            assert!(rep.poses.iter().all(|(_, p, s)| p.is_none() && s.is_none()));
            assert!(rep.ok(), "without a GPU, ok() follows validation");
        }
    }

    // No poses means the spawn.
    let rep = verify_world(&w, &[], &dir, BackendPreference::Auto).unwrap();
    assert_eq!(rep.poses.len(), 1);
    assert_eq!(rep.poses[0].0, w.meta.spawn);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nan_world_is_not_ok() {
    let mut w = world();
    w.cells[2].floor.z = f32::NAN;
    let dir = out_dir("nan");
    let rep = verify_world(&w, &[], &dir, BackendPreference::Auto).expect("no I/O error");
    assert!(!rep.ok());
    assert!(rep.map_png.is_none());
    assert!(!dir.join("map.png").exists(), "nothing is rendered");
    assert!(rep.poses.iter().all(|(_, p, s)| p.is_none() && s.is_none()));
    let gpu = rep.gpu.clone().unwrap_err();
    assert!(gpu.starts_with("skipped: world has validation errors"), "{gpu}");
    assert!(
        rep.validation.errors.iter().any(|e| e.contains("cell 2") && e.contains("NaN")),
        "{:?}",
        rep.validation.errors
    );

    // An empty world is not rendered either.
    let rep = verify_world(&World::default(), &[], &dir, BackendPreference::Auto).unwrap();
    assert!(!rep.ok() && rep.map_png.is_none() && rep.gpu.is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_pose_is_reported_not_a_panic() {
    let w = world();
    let dir = out_dir("bad_pose");
    let poses = [
        Pose::new(9999, 0.5, 0.5, 0.0),
        Pose::new(0, f32::NAN, 0.5, 0.0),
        w.meta.spawn,
    ];
    let rep = verify_world(&w, &poses, &dir, BackendPreference::Auto).expect("no I/O error");
    assert!(rep.validation.ok());
    let bad: Vec<usize> = rep.bad_poses.iter().map(|(i, _)| *i).collect();
    assert_eq!(bad, vec![0, 1], "{:?}", rep.bad_poses);
    assert!(rep.bad_poses[0].1.contains("9999"), "{:?}", rep.bad_poses);
    assert!(!rep.ok());
    // The good pose is still checked.
    assert_eq!(rep.poses.len(), 1);
    assert_eq!(rep.poses[0].0, w.meta.spawn);
    let _ = std::fs::remove_dir_all(&dir);
}
