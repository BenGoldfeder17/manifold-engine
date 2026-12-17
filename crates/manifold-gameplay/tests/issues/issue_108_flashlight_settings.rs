//! Issue #108: the flashlight's strength (in candela for physical shading), cone, colour and
//! reach are session settings, with a sane physical default, and it can be a shadow-casting
//! handheld spot instead of the camera headlamp.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::{FlashlightMode, GameSession, ViewMode};
use manifold_render::{DEFAULT_FLASHLIGHT_CANDELA, DynamicLightInput, FlashlightState, LightUnits};

fn session() -> GameSession {
    let mut b = WorldBuilder::new();
    let r = b.euclidean_room(6, 3, 0.0, 2.0, mat::CONCRETE, mat::BRICK, mat::CEIL_TILE, false, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(r.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    let s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    assert!(s.build_dynamic_lights().is_empty(), "the test room has no lights of its own");
    s
}

fn spots(s: &GameSession) -> Vec<DynamicLightInput> {
    s.build_dynamic_lights().into_iter().filter(|l| l.spot_cos > 0.0).collect()
}

#[test]
fn the_default_is_a_handheld_torch_not_a_high_beam() {
    let d = FlashlightState::default();
    assert_eq!(d.candela, DEFAULT_FLASHLIGHT_CANDELA);
    assert!((500.0..=5_000.0).contains(&d.candela), "default {} cd", d.candela);
    // Stylised frames keep the strength, cone, reach and colour they always had.
    assert_eq!((d.intensity, d.range, d.spot_cos, d.color), (2.2, 12.0, 0.86, [1.0, 0.94, 0.82]));

    let s = session();
    assert_eq!(s.flashlight, FlashlightState::default());
    assert_eq!(s.flashlight_mode, FlashlightMode::Headlamp);
}

#[test]
fn session_settings_reach_the_headlamp() {
    let mut s = session();
    s.flashlight = FlashlightState {
        candela: 1_800.0,
        spot_cos: 0.97,
        color: [1.0, 0.9, 0.7],
        range: 20.0,
        intensity: 1.4,
        // Ignored: the player's own switch decides.
        enabled: true,
    };
    assert!(!s.flashlight_state_for(0).enabled, "the player's flashlight is off");
    s.player.flashlight_on = true;
    let expect = FlashlightState { enabled: true, ..s.flashlight };
    assert_eq!(s.flashlight_state_for(0), expect);
    assert_eq!(s.flashlight_state(), expect);
    assert!(spots(&s).is_empty(), "the headlamp is no dynamic light");
}

#[test]
fn third_person_spot_uses_the_session_settings() {
    let mut s = session();
    s.flashlight =
        FlashlightState { candela: 1_800.0, spot_cos: 0.97, color: [1.0, 0.9, 0.7], range: 20.0, ..s.flashlight };
    s.player.flashlight_on = true;
    assert!(s.set_view_mode(0, ViewMode::ThirdPerson));
    s.player_mut(0).snap_view();
    assert!(s.third_person_active(0));
    assert!(!s.flashlight_state_for(0).enabled);
    let l = spots(&s);
    assert_eq!(l.len(), 1);
    assert_eq!((l[0].units, l[0].intensity, l[0].stylised_intensity), (LightUnits::Candela, 1_800.0, 2.2));
    assert_eq!((l[0].spot_cos, l[0].radius, l[0].color), (0.97, 20.0, [1.0, 0.9, 0.7]));
    assert!(l[0].casts_shadow);
}

#[test]
fn handheld_mode_is_a_shadowed_spot_away_from_the_eye() {
    let mut s = session();
    s.flashlight.candela = 1_800.0;
    s.flashlight_mode = FlashlightMode::Handheld { forward: 0.2, right: 0.1, up: -0.1 };
    assert!(spots(&s).is_empty(), "flashlight off: no light");
    s.player.flashlight_on = true;
    assert!(!s.flashlight_state_for(0).enabled, "handheld: the camera headlamp is off");

    let l = spots(&s);
    assert_eq!(l.len(), 1);
    let l = l[0];
    let cam = s.aim_camera(0);
    let (f, r, u) = cam.basis();
    let want = [0, 1, 2].map(|k| cam.pos[k] + 0.2 * f[k] + 0.1 * r[k] - 0.1 * u[k]);
    assert_eq!(l.cell, cam.cell);
    for k in 0..3 {
        assert!((l.pos[k] - want[k]).abs() < 1.0e-4, "spot at {:?}, want {want:?}", l.pos);
        assert!((l.spot_dir[k] - f[k]).abs() < 1.0e-4, "spot along the view: {:?} vs {f:?}", l.spot_dir);
    }
    assert_eq!((l.units, l.intensity, l.stylised_intensity), (LightUnits::Candela, 1_800.0, s.flashlight.intensity));
    assert_eq!((l.radius, l.spot_cos, l.color), (s.flashlight.range, s.flashlight.spot_cos, s.flashlight.color));
    assert!(l.casts_shadow, "a handheld flashlight is shadowed in physical shading");

    // Facing a wall point-blank, the spot stays on the player's side of it.
    let mut pose = s.player.pose;
    pose.x = 0.9;
    pose.yaw = 0.0;
    pose.cell = s.world.meta.spawn.cell + 4;
    s.player.pose = pose;
    s.flashlight_mode = FlashlightMode::Handheld { forward: 0.5, right: 0.0, up: 0.0 };
    let l = spots(&s);
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].cell, pose.cell, "the wall stops the spot");
    assert!(l[0].pos[0] < 0.94, "the spot is in front of the wall surface: {:?}", l[0].pos);

    // A zero offset is a spot at the eye.
    s.flashlight_mode = FlashlightMode::Handheld { forward: 0.0, right: 0.0, up: 0.0 };
    let l = spots(&s);
    assert_eq!(l[0].pos, s.aim_camera(0).pos);
}
