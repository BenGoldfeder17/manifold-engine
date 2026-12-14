//! Game-triggered positional sounds reach as far as they are audible, measured as straight-line
//! distance, not 10 cell crossings (#74).

use manifold_assets::AssetRegistry;
use manifold_core::builder::{Patch, WorldBuilder};
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose, World};
use manifold_gameplay::{AudioCommand, GameSession};

/// Open-sky rectangular room; returns the builder and the patch.
fn room(b: &mut WorldBuilder, w: u32, h: u32, floor_z: f32) -> Patch {
    b.euclidean_room(w, h, floor_z, floor_z + 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
}

/// A 30 x 30 open room with the player at x = 0.25 of cell (2, 15), facing east.
fn open_session() -> (GameSession, Patch) {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 30, 30, 0.0);
    let spawn = Pose::new(r.at(2, 15), 0.25, 0.5, 0.0);
    let world: World = b.finish(LevelMeta { spawn, ..LevelMeta::default() });
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.player.pose = spawn;
    (s, r)
}

#[test]
fn explosion_twenty_five_metres_ahead_is_heard() {
    let (mut s, r) = open_session();
    // 12.5 cells (25 m) straight ahead: 12 cell crossings.
    let ahead = r.at(14, 15);
    assert!(s.play_sfx_at(ahead, [0.75, 0.5, 0.5], "explosion", 1.0), "25 m straight ahead not queued");
    let q = s.queued_positional_sfx.last().unwrap();
    assert!((q.distance - 12.5).abs() < 1.0e-3, "distance {}", q.distance);
    // 9 x 9 cells diagonally (about 12.7 cells, 18 crossings).
    let diag = r.at(11, 24);
    assert!(s.play_sfx_at(diag, [0.25, 0.5, 0.5], "explosion", 1.0), "9 x 9 cells diagonal not queued");
    let q = s.queued_positional_sfx.last().unwrap();
    assert!((q.distance - (81.0f32 + 81.0).sqrt()).abs() < 1.0e-3, "distance {}", q.distance);
    // The palette path follows the same rule.
    assert!(s.play_sound_event_at(ahead, [0.75, 0.5, 0.5], "explosion", 1.0), "play_sound_event_at not queued");
    match s.audio.commands.last() {
        Some(AudioCommand::Sound { distance, .. }) => assert!((distance - 12.5).abs() < 1.0e-3, "distance {distance}"),
        other => panic!("expected a Sound command, got {other:?}"),
    }
    let n = s.queued_positional_sfx.len();
    // An explicit range shorter than the distance cuts it.
    assert!(!s.play_sfx_at_range(ahead, [0.75, 0.5, 0.5], "explosion", 1.0, 5.0), "queued beyond max_dist 5");
    assert_eq!(s.queued_positional_sfx.len(), n);
    // Gain matters: a faint sound (audible to about 5.7 cells) is not queued 12.5 cells away.
    assert!(!s.play_sfx_at(ahead, [0.75, 0.5, 0.5], "explosion", 0.05), "faint sound queued 12.5 cells away");
    assert!(!s.play_sound_event_at(ahead, [0.75, 0.5, 0.5], "explosion", 0.05), "faint palette sound queued");
    assert_eq!(s.queued_positional_sfx.len(), n);
}

#[test]
fn same_cell_respects_max_dist() {
    let (mut s, _) = open_session();
    s.player.pose.x = 0.1;
    let here = s.player.pose.cell;
    // The sound 0.8 cells east of the player, in the player's own cell.
    assert!(!s.play_sfx_at_range(here, [0.9, 0.5, 0.5], "knock", 1.0, 0.5), "queued beyond max_dist 0.5");
    assert!(s.queued_positional_sfx.is_empty());
    assert!(s.play_sfx_at_range(here, [0.9, 0.5, 0.5], "knock", 1.0, 1.0), "not queued within max_dist 1");
    let q = s.queued_positional_sfx.last().unwrap();
    assert!((q.distance - 0.8).abs() < 1.0e-4, "distance {}", q.distance);
}
