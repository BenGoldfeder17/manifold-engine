//! The flashlight's battery drain is a setting of the controller: `battery_drain` (fraction of a
//! full battery per second, default `DEFAULT_BATTERY_DRAIN`) and `battery_drains` (off = the
//! flashlight never uses the battery).

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{LevelMeta, Pose};
use manifold_gameplay::{DEFAULT_BATTERY_DRAIN, GameSession, PlayerInput};

const DT: f32 = 1.0 / 60.0;

fn session() -> GameSession {
    let mut b = WorldBuilder::new();
    let room = b.euclidean_room(3, 3, 0.0, 1.4, mat::CONCRETE, mat::BRICK, mat::CONCRETE, false, 0);
    let world = b.finish(LevelMeta { spawn: Pose::new(room.at(1, 1), 0.5, 0.5, 0.0), ..LevelMeta::default() });
    GameSession::new(world, AssetRegistry::empty(), PostProfile::CleanModern)
}

/// Step `secs` seconds with no input.
fn run(s: &mut GameSession, secs: f32) {
    for _ in 0..(secs / DT).round() as usize {
        s.step(&PlayerInput::default(), DT);
    }
}

#[test]
fn default_rate_is_one_battery_per_hundred_seconds() {
    let mut s = session();
    assert_eq!(s.player.battery_drain, DEFAULT_BATTERY_DRAIN);
    assert_eq!(DEFAULT_BATTERY_DRAIN, 0.010);
    assert!(s.player.battery_drains);
    assert!((s.player.battery_seconds() - 100.0).abs() < 1e-3);
    s.player.flashlight_on = true;
    run(&mut s, 10.0);
    assert!((s.player.battery - 0.90).abs() < 1e-3, "battery {}", s.player.battery);
    assert!(s.player.flashlight_on);
}

#[test]
fn a_lower_rate_outlasts_a_four_minute_night() {
    let mut s = session();
    s.player.battery_drain = 0.0025;
    s.player.flashlight_on = true;
    run(&mut s, 10.0);
    assert!((s.player.battery - 0.975).abs() < 1e-3, "battery {}", s.player.battery);
    assert!((s.player.battery_seconds() - 390.0).abs() < 0.5);

    let mut s = session();
    s.player.battery_drain = 0.004;
    s.player.flashlight_on = true;
    run(&mut s, 240.0);
    assert!(s.player.battery > 0.03, "battery {}", s.player.battery);
    assert!(s.player.flashlight_on, "the light is still on after four minutes");

    // The default rate does not last that long: the light switches itself off.
    let mut s = session();
    s.player.flashlight_on = true;
    run(&mut s, 240.0);
    assert_eq!(s.player.battery, 0.0);
    assert!(!s.player.flashlight_on);
}

#[test]
fn draining_can_be_switched_off() {
    let mut s = session();
    s.player.battery_drains = false;
    s.player.flashlight_on = true;
    run(&mut s, 60.0);
    assert_eq!(s.player.battery, 1.0);
    assert!(s.player.flashlight_on);
    assert_eq!(s.player.battery_seconds(), f32::INFINITY);

    // An empty battery does not switch the light off while draining is off.
    s.player.battery = 0.0;
    run(&mut s, 1.0);
    assert!(s.player.flashlight_on);
    assert_eq!(s.player.battery, 0.0);

    // With draining back on, the empty battery switches it off at the next step.
    s.player.battery_drains = true;
    run(&mut s, DT);
    assert!(!s.player.flashlight_on);
}

#[test]
fn bad_rates_neither_drain_nor_charge() {
    for rate in [0.0, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut s = session();
        s.player.battery = 0.5;
        s.player.battery_drain = rate;
        s.player.flashlight_on = true;
        run(&mut s, 5.0);
        assert_eq!(s.player.battery, 0.5, "rate {rate}");
        assert!(s.player.flashlight_on, "rate {rate}");
        assert_eq!(s.player.battery_seconds(), f32::INFINITY, "rate {rate}");

        // A rate that uses nothing leaves an empty battery alone too: the light stays on, as
        // `battery_seconds` (infinite) says.
        s.player.battery = 0.0;
        run(&mut s, 1.0);
        assert!(s.player.flashlight_on, "rate {rate}: an empty battery switched the light off");
        assert_eq!(s.player.battery, 0.0, "rate {rate}");
        assert_eq!(s.player.battery_seconds(), f32::INFINITY, "rate {rate}");
    }
}

#[test]
fn nothing_drains_while_the_light_is_off() {
    let mut s = session();
    s.player.battery_drain = 0.5;
    run(&mut s, 5.0);
    assert_eq!(s.player.battery, 1.0);
}

#[test]
fn a_guest_copies_the_rate_and_drains_its_own_battery() {
    let mut s = session();
    s.player.battery_drain = 0.02;
    let spawn = s.default_guest_spawn(1);
    assert_eq!(s.add_guest(spawn).expect("a guest"), 1);
    assert_eq!(s.guests[0].battery_drain, 0.02);
    assert!(s.guests[0].battery_drains);
    s.guests[0].flashlight_on = true;
    run(&mut s, 10.0);
    assert!((s.guests[0].battery - 0.80).abs() < 1e-3, "guest battery {}", s.guests[0].battery);
    assert_eq!(s.player.battery, 1.0, "player 0's light is off");

    // The switch is copied too.
    let mut s = session();
    s.player.battery_drains = false;
    let spawn = s.default_guest_spawn(1);
    s.add_guest(spawn).expect("a guest");
    assert!(!s.guests[0].battery_drains);
}
