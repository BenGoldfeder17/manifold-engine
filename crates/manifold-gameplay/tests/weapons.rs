//! Player weapons: the default loadout reproduces the old hard-coded plasma bolt exactly.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{
    ActorPhysicsDef, ActorSpawnDef, LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef,
    NpcTuning, Pose, World,
};
use manifold_gameplay::{FireMode, GameEvent, GameSession, PlayerInput, WeaponDef};

const DT: f32 = 1.0 / 60.0;

fn session(world: World) -> GameSession {
    GameSession::new(
        world,
        AssetRegistry::builtin_starter(),
        PostProfile::CleanModern,
    )
}

/// Open-sky rectangular room.
fn room(b: &mut WorldBuilder, w: u32, h: u32, floor_z: f32) -> manifold_core::builder::Patch {
    b.euclidean_room(
        w,
        h,
        floor_z,
        floor_z + 2.5,
        mat::CONCRETE,
        mat::BRICK,
        mat::SKY,
        true,
        0,
    )
}

fn npc_def(id: &str, pose: Pose, disposition: NpcDisposition, health: f32) -> NpcSpawnDef {
    NpcSpawnDef {
        id: id.into(),
        name: format!("Npc {id}"),
        title: String::new(),
        faction: String::new(),
        role: NpcRole::Villager,
        disposition,
        behavior: NpcBehavior::Idle,
        pose,
        scale: 1.0,
        mesh_asset: "npc_guard".into(),
        health,
        move_speed: 1.25,
        interact_radius: 1.85,
        sight_range: 6.0,
        waypoints: Vec::new(),
        greeting: String::new(),
        dialogue: Vec::new(),
        quest_id: None,
        quest_title: None,
        quest_objective: None,
        voice_sfx: None,
        portrait_color: [200, 200, 200],
        tuning: NpcTuning::default(),
    }
}

fn actor_def(id: &str, pose: Pose, mesh: &str) -> ActorSpawnDef {
    ActorSpawnDef {
        id: id.into(),
        archetype: "prop".into(),
        pose,
        z_offset: 0.0,
        scale: 1.0,
        mesh_asset: Some(mesh.into()),
        audio_asset: None,
        tag: None,
        physics: ActorPhysicsDef::default(),
        pitch: 0.0,
        roll: 0.0,
        ..ActorSpawnDef::default()
    }
}

// ---------------------------------------------------------------------------------------------
// Legacy trace: the plasma bolt that `GameSession::step` hard-coded before weapons were data
// ---------------------------------------------------------------------------------------------

/// A 6x1 corridor: the player at the west end facing east, a hostile NPC, a barrel and a crate
/// further east, so bolts hit an NPC, destroy a barrel (explosion) and bounce off walls.
fn trace_world() -> World {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 6, 1, 0.0);
    b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        npcs: vec![npc_def(
            "raider",
            Pose::new(r.at(2, 0), 0.5, 0.5, std::f32::consts::PI),
            NpcDisposition::Hostile,
            100.0,
        )],
        actors: vec![
            actor_def("barrel", Pose::new(r.at(4, 0), 0.5, 0.5, 0.0), "explosive_barrel"),
            actor_def("crate", Pose::new(r.at(3, 0), 0.5, 0.2, 0.0), "cargo_crate"),
        ],
        seed: 7,
        ..LevelMeta::default()
    })
}

/// The scripted input and frame time of frame `i` of the trace.
fn trace_input(i: usize) -> (PlayerInput, f32) {
    // Hold the trigger every frame (cooldown-limited), then every third frame (empties the
    // magazine), then every frame again with an empty magazine (regenerated rounds go at once).
    let mut inp = PlayerInput {
        fire: i < 120 || ((120..400).contains(&i) && i.is_multiple_of(3)) || (400..520).contains(&i),
        ..PlayerInput::default()
    };
    inp.fire |= (900..960).contains(&i) && i.is_multiple_of(2);
    inp.fire |= (966..976).contains(&i) || (1000..1100).contains(&i);
    inp.fire_held = inp.fire;
    if (200..230).contains(&i) {
        inp.look_yaw_delta = 0.02;
    }
    if (230..260).contains(&i) {
        inp.look_yaw_delta = -0.02;
    }
    if (260..275).contains(&i) {
        inp.look_pitch_delta = 0.02; // look down at the barrel
    }
    if (450..500).contains(&i) {
        inp.move_forward = 0.5;
    }
    if (520..560).contains(&i) {
        inp.look_pitch_delta = -0.01;
    }
    let dt = if (300..360).contains(&i) {
        1.0 / 30.0
    } else if (600..620).contains(&i) {
        0.05
    } else if (1000..1010).contains(&i) {
        0.2 // clamped to 0.1 by the session
    } else {
        DT
    };
    (inp, dt)
}

/// Events as the old engine reported them (variants added later are left out).
fn legacy_event(ev: &GameEvent) -> Option<String> {
    match ev {
        GameEvent::Explosion {
            cell, pos, radius, ..
        } => Some(format!(
            "Explosion {{ cell: {cell:?}, pos: {pos:?}, radius: {radius:?} }}"
        )),
        GameEvent::NpcDamaged { .. }
        | GameEvent::WeaponFired { .. }
        | GameEvent::WeaponDryFired { .. }
        | GameEvent::WeaponReloadStarted { .. }
        | GameEvent::WeaponReloadFinished { .. }
        | GameEvent::WeaponEquipped { .. } => None,
        other => Some(format!("{other:?}")),
    }
}

fn trace_frame(s: &GameSession, out_events: &[GameEvent], sfx_before: usize) -> String {
    let p = &s.player;
    let mut rng = s.rng;
    let mut t = format!(
        " ammo={} max={} cd={:?} regen={:?} pitch={:?} yaw={:?} pos=({},{:?},{:?},{:?}) hp={:?} rng={}\n",
        p.ammo,
        p.max_ammo,
        p.fire_cooldown,
        p.ammo_regen_accum,
        p.pitch,
        p.pose.yaw,
        p.pose.cell,
        p.pose.x,
        p.pose.y,
        p.phys.z,
        p.health,
        rng.next_u64()
    );
    t += &format!(" status={}\n", s.hud.status_line);
    for pr in &s.physics.projectiles {
        t += &format!(
            " proj id={} owner={} at=({},{:?},{:?},{:?},{}) z={:?} vel={:?} r={:?} g={:?} dmg={:?} b={} rest={:?} blast=({:?},{:?},{:?}) life={:?} col={:?} tag={}\n",
            pr.id,
            pr.owner_id,
            pr.pose.cell,
            pr.pose.x,
            pr.pose.y,
            pr.pose.yaw,
            pr.pose.mirror,
            pr.z,
            pr.vel,
            pr.radius,
            pr.gravity_scale,
            pr.damage,
            pr.bounces_left,
            pr.restitution,
            pr.explosion_radius,
            pr.explosion_force,
            pr.explosion_damage,
            pr.lifetime,
            pr.color,
            pr.tag
        );
    }
    for l in s.build_dynamic_lights() {
        t += &format!(" light {l:?}\n");
    }
    for sfx in &s.queued_sfx[sfx_before..] {
        t += &format!(" sfx {sfx}\n");
    }
    for ev in out_events.iter().filter_map(legacy_event) {
        t += &format!(" ev {ev}\n");
    }
    for n in &s.npcs {
        t += &format!(" npc {} hp={:?} alive={}\n", n.id, n.health, n.alive);
    }
    for a in &s.actors {
        t += &format!(" actor {} hp={:?} alive={}\n", a.id, a.health, a.alive);
    }
    t
}

/// Run the scripted input and return the frame-by-frame trace. Exercises writes to
/// `player.ammo` / `player.max_ammo` and a checkpoint restore along the way.
fn legacy_trace() -> (String, Vec<GameEvent>) {
    let mut s = session(trace_world());
    let mut trace = String::new();
    let mut all_events = Vec::new();
    let mut checkpoint = None;
    for i in 0..1150 {
        match i {
            640 => checkpoint = Some(s.capture_state()),
            680 => s.restore_state(checkpoint.as_ref().unwrap()),
            700 => s.player.ammo = 3,
            760 => s.player.max_ammo = 10,
            820 => s.player.max_ammo = 24,
            830 => s.player.ammo = 23,
            965 => s.player.ammo = 30,
            980 => s.player.ammo = 0,
            _ => {}
        }
        let (inp, dt) = trace_input(i);
        let sfx_before = s.queued_sfx.len();
        let out = s.step(&inp, dt);
        trace += &format!("f{i}\n");
        trace += &trace_frame(&s, &out.events, sfx_before);
        all_events.extend(out.events);
    }
    (trace, all_events)
}

#[test]
fn the_default_weapon_reproduces_the_old_plasma_bolt_frame_by_frame() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("legacy_plasma_trace.txt");
    let (got, events) = legacy_trace();
    let fired = events.iter().filter(|e| **e == GameEvent::PlayerFired).count();
    let weapon_fired = events
        .iter()
        .filter(|e| matches!(e, GameEvent::WeaponFired { weapon_id, pellets: 1, .. } if weapon_id == "plasma"))
        .count();
    assert_eq!(fired, weapon_fired, "every PlayerFired comes with a WeaponFired");
    assert!(
        !events.iter().any(|e| matches!(e, GameEvent::WeaponReloadStarted { .. })),
        "the plasma bolt never reloads"
    );
    // The scenario must actually exercise hits, kills, explosions and an empty magazine.
    for needle in [
        "NpcDefeated",
        "ActorDestroyed",
        "Explosion",
        "PlayerFired",
        " ammo=0 ",
    ] {
        assert!(got.contains(needle), "the trace never shows {needle}");
    }
    let platform = format!(
        "# recorded on {}-{}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    if std::env::var_os("MANIFOLD_BLESS_WEAPON_TRACE").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, format!("{platform}\n{got}")).unwrap();
        return;
    }
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
        .replace('\r', "");
    let (header, want) = raw.split_once('\n').unwrap();
    // `sin`/`cos`/`atan2` come from the platform's maths library, so floats are compared
    // bit for bit only on the platform the trace was recorded on (see AGENTS.md section 5).
    let exact = header == platform;
    let mut frame = "start";
    for (n, (w, g)) in want.lines().zip(got.lines()).enumerate() {
        if w.starts_with('f') {
            frame = w;
        }
        if exact {
            assert_eq!(w, g, "trace differs at line {} ({frame})", n + 1);
        } else {
            assert!(
                lines_match_approx(w, g),
                "trace differs at line {} ({frame}):\n want {w}\n  got {g}",
                n + 1
            );
        }
    }
    assert_eq!(
        want.lines().count(),
        got.lines().count(),
        "trace length differs"
    );
}

/// Same words and integers, floats within 1e-3 (relative above 1). A heading of `-pi` equals one
/// of `+pi`: `atan2` of a velocity pointing exactly west returns either, depending on the sign
/// of a zero that the platform's maths library produced.
fn lines_match_approx(a: &str, b: &str) -> bool {
    let half_turn = |v: f64| (v.abs() - std::f64::consts::PI).abs() <= 1e-3;
    let split = |s: &str| -> Vec<String> {
        s.split(|c: char| c.is_whitespace() || "[](){},=:".contains(c))
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect()
    };
    let (ta, tb) = (split(a), split(b));
    ta.len() == tb.len()
        && ta.iter().zip(&tb).all(|(x, y)| {
            if x.parse::<i128>().is_ok() {
                return x == y;
            }
            match (x.parse::<f64>(), y.parse::<f64>()) {
                (Ok(fx), Ok(fy)) => {
                    (fx - fy).abs() <= 1e-3 * fx.abs().max(1.0) || (half_turn(fx) && half_turn(fy))
                }
                _ => x == y,
            }
        })
}

#[test]
fn the_approximate_trace_comparison_accepts_only_what_it_should() {
    let line = " proj id=5 owner=player at=(4,0.857,0.5,-3.1415925,false) z=0.746 life=2.48 tag=plasma_bolt";
    // The same heading written as +pi, and noise below the tolerance.
    assert!(lines_match_approx(line, &line.replace("-3.1415925", "3.1415925")));
    assert!(lines_match_approx(line, &line.replace("0.746", "0.7461")));
    // A different heading, a different integer, a different word and a real float change are not.
    assert!(!lines_match_approx(line, &line.replace("-3.1415925", "3.0")));
    assert!(!lines_match_approx(line, &line.replace("id=5", "id=6")));
    assert!(!lines_match_approx(line, &line.replace("false", "true")));
    assert!(!lines_match_approx(line, &line.replace("0.746", "0.76")));
    assert!(!lines_match_approx(line, &line.replace(" life=2.48", "")));
}

// ---------------------------------------------------------------------------------------------
// The weapon model
// ---------------------------------------------------------------------------------------------

/// A long empty corridor with the player at its west end facing east.
fn range_session() -> GameSession {
    let mut b = WorldBuilder::new();
    let r = room(&mut b, 8, 1, 0.0);
    session(b.finish(LevelMeta {
        spawn: Pose::new(r.at(0, 0), 0.5, 0.5, 0.0),
        seed: 11,
        ..LevelMeta::default()
    }))
}

fn press() -> PlayerInput {
    PlayerInput {
        fire: true,
        fire_held: true,
        ..PlayerInput::default()
    }
}

fn hold() -> PlayerInput {
    PlayerInput {
        fire_held: true,
        ..PlayerInput::default()
    }
}

fn reload() -> PlayerInput {
    PlayerInput {
        reload: true,
        ..PlayerInput::default()
    }
}

fn shots(ev: &[GameEvent]) -> usize {
    ev.iter()
        .filter(|e| matches!(e, GameEvent::WeaponFired { .. }))
        .count()
}

fn has(ev: &[GameEvent], f: impl Fn(&GameEvent) -> bool) -> bool {
    ev.iter().any(f)
}

/// Step `frames` frames with `input` and collect the events.
fn run_frames(s: &mut GameSession, input: &PlayerInput, frames: usize) -> Vec<GameEvent> {
    let mut all = Vec::new();
    for _ in 0..frames {
        all.extend(s.step(input, DT).events);
    }
    all
}

/// Give `def` to the player, equip it, and take the equip event.
fn equip(s: &mut GameSession, def: WeaponDef) {
    let i = s.give_weapon(def);
    assert!(s.equip_weapon(i));
}

#[test]
fn the_default_loadout_is_the_plasma_bolt_and_the_hud_shows_its_name() {
    let s = range_session();
    assert_eq!(s.player.weapons.len(), 1);
    assert_eq!(s.player.equipped, 0);
    let w = s.player.equipped_weapon().unwrap();
    assert_eq!(w.def, WeaponDef::plasma_bolt());
    assert_eq!(w.def, WeaponDef::default());
    assert_eq!((w.def.id.as_str(), w.def.name.as_str()), ("plasma", "PLASMA"));
    assert_eq!((w.rounds, w.reserve), (24, 0));
    assert_eq!((s.player.ammo, s.player.max_ammo), (24, 24));
    let ui = s.build_ui_context(Vec::new(), Default::default(), None);
    assert_eq!(ui.weapon_label, "PLASMA");
    assert_eq!((ui.ammo, ui.max_ammo, ui.reserve_ammo), (24, 24, None));
}

#[test]
fn every_shot_reports_the_weapon_and_its_muzzle_and_still_emits_player_fired() {
    let mut s = range_session();
    let ev = s.step(&press(), DT).events;
    let fired = ev
        .iter()
        .find_map(|e| match e {
            GameEvent::WeaponFired {
                weapon_id,
                pellets,
                cell,
                pos,
                dir,
            } => Some((weapon_id.clone(), *pellets, *cell, *pos, *dir)),
            _ => None,
        })
        .expect("WeaponFired");
    assert!(ev.contains(&GameEvent::PlayerFired));
    assert_eq!(fired.0, "plasma");
    assert_eq!(fired.1, 1);
    assert_eq!(fired.2, s.player.pose.cell);
    let p = &s.physics.projectiles[0];
    assert!((fired.4[0] - 1.0).abs() < 1e-4, "facing east: {:?}", fired.4);
    assert!(fired.3[0] > 0.5 && fired.3[2] > 0.5, "muzzle at eye height ahead of the player: {:?}", fired.3);
    assert_eq!(p.tag, "plasma_bolt");
}

#[test]
fn a_semi_automatic_weapon_needs_a_press_per_shot_and_a_full_automatic_one_fires_while_held() {
    // Semi-automatic: holding the trigger after the first press fires nothing more.
    let mut s = range_session();
    let mut ev = s.step(&press(), DT).events;
    ev.extend(run_frames(&mut s, &hold(), 60));
    assert_eq!(shots(&ev), 1);

    // Full-automatic: one shot per fire interval while held.
    let mut s = range_session();
    let smg = WeaponDef::smg();
    let interval = smg.fire_interval;
    equip(&mut s, smg);
    let mut ev = s.step(&press(), DT).events;
    ev.extend(run_frames(&mut s, &hold(), 59));
    let frames_per_shot = (interval / DT).ceil();
    let want = (60.0 / frames_per_shot).ceil() as usize;
    assert!(
        (want - 1..=want).contains(&shots(&ev)),
        "{} shots in 1 s, expected about {want}",
        shots(&ev)
    );
    // Releasing stops it.
    assert_eq!(shots(&run_frames(&mut s, &PlayerInput::default(), 30)), 0);
}

#[test]
fn a_burst_weapon_fires_its_burst_from_one_press() {
    let mut s = range_session();
    let burst = WeaponDef::burst_rifle();
    assert_eq!(burst.fire_mode, FireMode::Burst);
    let n = burst.burst_count as usize;
    equip(&mut s, burst);
    let mut ev = s.step(&press(), DT).events;
    ev.extend(run_frames(&mut s, &PlayerInput::default(), 60));
    assert_eq!(shots(&ev), n);
    assert_eq!(s.player.ammo, 24 - n as u32);
}

#[test]
fn an_empty_magazine_reloads_from_the_reserve_and_the_reserve_runs_out() {
    let mut s = range_session();
    let mut smg = WeaponDef::smg();
    smg.magazine = 5;
    smg.reserve = 7;
    smg.reload_secs = 0.5;
    equip(&mut s, smg);
    s.step(&PlayerInput::default(), DT);

    // Empty the magazine: the last shot starts the automatic reload.
    let mut ev = run_frames(&mut s, &press(), 1);
    ev.extend(run_frames(&mut s, &hold(), 40));
    assert_eq!(shots(&ev), 5, "a reload takes 0.5 s, so only the magazine is fired");
    assert!(s.player.equipped_weapon().unwrap().reloading);
    ev.extend(run_frames(&mut s, &PlayerInput::default(), 30));
    let started = ev
        .iter()
        .position(|e| matches!(e, GameEvent::WeaponReloadStarted { weapon_id } if weapon_id == "smg"))
        .expect("reload started");
    let finished = ev
        .iter()
        .position(|e| matches!(e, GameEvent::WeaponReloadFinished { weapon_id } if weapon_id == "smg"))
        .expect("reload finished");
    assert!(started < finished);
    let w = s.player.equipped_weapon().unwrap();
    assert_eq!((w.rounds, w.reserve), (5, 2));
    assert!(count_sfx(&s, "ui_back_whoosh") >= 1, "reload start sound");
    assert!(count_sfx(&s, "ui_click_confirm") >= 1, "reload end sound");

    // Fire 3, reload by hand: only the 2 rounds left in reserve go in.
    s.player.equipped_weapon_mut().unwrap().def.fire_mode = FireMode::SemiAuto;
    for _ in 0..3 {
        run_frames(&mut s, &press(), 1);
        run_frames(&mut s, &PlayerInput::default(), 10);
    }
    assert_eq!(s.player.ammo, 2);
    let ev = run_frames(&mut s, &reload(), 1);
    assert!(has(&ev, |e| matches!(e, GameEvent::WeaponReloadStarted { .. })));
    run_frames(&mut s, &PlayerInput::default(), 40);
    let w = s.player.equipped_weapon().unwrap();
    assert_eq!((w.rounds, w.reserve), (4, 0));

    // No reserve: R does nothing, and an empty trigger pull dry-fires.
    for _ in 0..4 {
        run_frames(&mut s, &press(), 1);
        run_frames(&mut s, &PlayerInput::default(), 10);
    }
    assert_eq!(s.player.ammo, 0);
    let ev = run_frames(&mut s, &reload(), 1);
    assert!(!has(&ev, |e| matches!(e, GameEvent::WeaponReloadStarted { .. })));
    let projectiles = s.physics.projectiles.len();
    let before = count_sfx(&s, "ui_hover_tick");
    let ev = run_frames(&mut s, &press(), 1);
    assert!(has(&ev, |e| matches!(e, GameEvent::WeaponDryFired { weapon_id } if weapon_id == "smg")));
    assert!(!ev.contains(&GameEvent::PlayerFired));
    assert!(s.physics.projectiles.len() <= projectiles, "a dry fire spawns nothing");
    assert_eq!(count_sfx(&s, "ui_hover_tick"), before + 1, "dry fire sound");
}

#[test]
fn an_infinite_reserve_never_runs_out_and_refill_restores_everything() {
    let mut s = range_session();
    let mut smg = WeaponDef::smg();
    smg.magazine = 3;
    smg.infinite_reserve = true;
    smg.reserve = 0;
    smg.reload_secs = 0.1;
    equip(&mut s, smg);
    for _ in 0..4 {
        run_frames(&mut s, &press(), 1);
        run_frames(&mut s, &hold(), 40);
    }
    let w = s.player.equipped_weapon().unwrap();
    assert!(w.rounds > 0, "always reloaded");
    let ui = s.build_ui_context(Vec::new(), Default::default(), None);
    assert!(ui.reserve_infinite);

    let mut rocket = WeaponDef::rocket_launcher();
    rocket.reserve = 4;
    let r = s.give_weapon(rocket);
    s.player.weapons[r].rounds = 0;
    s.player.weapons[r].reserve = 1;
    s.refill_weapons();
    assert_eq!((s.player.weapons[r].rounds, s.player.weapons[r].reserve), (1, 4));
}

#[test]
fn pellets_spread_inside_the_cone_deterministically() {
    let fire_shotgun = || {
        let mut s = range_session();
        equip(&mut s, WeaponDef::shotgun());
        s.step(&PlayerInput::default(), DT);
        let rng_before = s.rng;
        let ev = s.step(&press(), DT).events;
        assert_ne!(s.rng, rng_before, "spread draws from the session RNG");
        (s, ev)
    };
    let (s, ev) = fire_shotgun();
    let def = WeaponDef::shotgun();
    assert!(def.pellets > 1 && def.spread_deg > 0.0);
    assert_eq!(s.physics.projectiles.len(), def.pellets as usize);
    assert!(ev.iter().any(|e| matches!(e, GameEvent::WeaponFired { pellets, .. } if *pellets == def.pellets)));
    assert_eq!(shots(&ev), 1, "one shot of many pellets");
    assert_eq!(s.player.ammo, def.magazine - 1, "one round per shot");
    let cone = def.spread_deg.to_radians();
    let mut dirs = Vec::new();
    for p in &s.physics.projectiles {
        let v = p.vel;
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let along = v[0] / len; // the player faces +x
        assert!(along >= cone.cos() - 1e-3, "pellet outside the cone: {v:?}");
        dirs.push(v);
    }
    dirs.dedup();
    assert!(dirs.len() > def.pellets as usize / 2, "pellets fly in different directions");
    // Same seed, same input: the same pellets.
    let (s2, _) = fire_shotgun();
    let v1: Vec<_> = s.physics.projectiles.iter().map(|p| p.vel).collect();
    let v2: Vec<_> = s2.physics.projectiles.iter().map(|p| p.vel).collect();
    assert_eq!(v1, v2);
}

#[test]
fn recoil_kicks_the_view_up_and_recovers() {
    let mut s = range_session();
    let shotgun = WeaponDef::shotgun();
    let kick = shotgun.recoil.pitch_kick_deg.to_radians();
    assert!(kick > 0.0 && shotgun.recoil.recovery_deg_per_sec > 0.0);
    equip(&mut s, shotgun);
    s.step(&PlayerInput::default(), DT);
    let pitch0 = s.player.pitch;
    s.step(&press(), DT);
    assert!(
        (s.player.pitch - pitch0 - kick).abs() < 1e-4,
        "kicked by {kick}, pitch went {pitch0} -> {}",
        s.player.pitch
    );
    run_frames(&mut s, &PlayerInput::default(), 120);
    assert!((s.player.pitch - pitch0).abs() < 1e-4, "recovered to {pitch0}, at {}", s.player.pitch);
}

#[test]
fn switching_weapons_reports_it_cancels_a_reload_and_keeps_each_magazine() {
    let mut s = range_session();
    let mut smg = WeaponDef::smg();
    smg.reload_secs = 1.0;
    let i = s.give_weapon(smg);
    assert_eq!(i, 1);
    assert_eq!(s.player.equipped, 0, "giving does not equip");
    assert!(s.equip_weapon_by_id("smg"));
    let ev = run_frames(&mut s, &PlayerInput::default(), 1);
    assert!(has(&ev, |e| matches!(e, GameEvent::WeaponEquipped { weapon_id } if weapon_id == "smg")));
    assert_eq!((s.player.ammo, s.player.max_ammo), (30, 30));
    let ui = s.build_ui_context(Vec::new(), Default::default(), None);
    assert_eq!(ui.weapon_label, "SMG");
    assert_eq!(ui.reserve_ammo, Some(WeaponDef::smg().reserve));

    run_frames(&mut s, &press(), 1);
    run_frames(&mut s, &PlayerInput::default(), 20);
    assert_eq!(s.player.ammo, 29);
    assert!(s.reload_weapon());
    assert!(s.player.equipped_weapon().unwrap().reloading);
    assert!(s.equip_weapon(0));
    assert_eq!((s.player.ammo, s.player.max_ammo), (24, 24));
    assert!(!s.player.weapons[1].reloading, "switching away cancels the reload");
    run_frames(&mut s, &PlayerInput::default(), 90);
    assert_eq!(s.player.weapons[1].rounds, 29, "the cancelled reload put nothing in");
    assert!(!s.equip_weapon(7));
    assert!(!s.equip_weapon_by_id("nope"));
}

#[test]
fn player_ammo_and_max_ammo_read_and_write_the_equipped_magazine() {
    let mut s = range_session();
    equip(&mut s, WeaponDef::smg());
    s.player.ammo = 3;
    s.player.max_ammo = 40;
    run_frames(&mut s, &PlayerInput::default(), 1);
    let w = s.player.equipped_weapon().unwrap();
    assert_eq!((w.rounds, w.def.magazine), (3, 40));
    // Writing the weapon state directly is seen through the fields after the next step.
    s.player.equipped_weapon_mut().unwrap().rounds = 9;
    run_frames(&mut s, &PlayerInput::default(), 1);
    assert_eq!(s.player.ammo, 9);
    // The plasma bolt in the holster kept its own magazine.
    assert_eq!(s.player.weapons[0].rounds, 24);
    // Without any weapon the fields read 0 and the trigger does nothing.
    s.player.weapons.clear();
    let ev = run_frames(&mut s, &press(), 1);
    assert_eq!((s.player.ammo, s.player.max_ammo), (0, 0));
    assert!(!ev.contains(&GameEvent::PlayerFired));
    assert!(s.physics.projectiles.is_empty());
}

#[test]
fn a_checkpoint_carries_the_loadout() {
    let mut s = range_session();
    equip(&mut s, WeaponDef::smg());
    run_frames(&mut s, &press(), 1);
    run_frames(&mut s, &PlayerInput::default(), 5);
    let saved = s.capture_state();
    let before = s.player.clone();
    s.equip_weapon(0);
    s.give_weapon(WeaponDef::shotgun());
    run_frames(&mut s, &press(), 1);
    s.equip_weapon_by_id("shotgun");
    s.restore_state(&saved);
    assert_eq!(s.player.weapons, before.weapons);
    assert_eq!(s.player.equipped, 1);
    assert_eq!(s.player.ammo, 29);
    // What happened after the checkpoint is not reported after restoring it.
    let ev = run_frames(&mut s, &PlayerInput::default(), 1);
    assert!(!has(&ev, |e| matches!(e, GameEvent::WeaponEquipped { .. })), "{ev:?}");
}

#[test]
fn an_explosive_weapon_blows_up_where_its_projectile_lands() {
    let mut s = range_session();
    let rocket = WeaponDef::rocket_launcher();
    assert!(rocket.blast.radius > 0.0);
    equip(&mut s, rocket);
    let ev = run_frames(&mut s, &press(), 1);
    assert_eq!(s.physics.projectiles[0].explosion_radius, WeaponDef::rocket_launcher().blast.radius);
    let ev2 = run_frames(&mut s, &PlayerInput::default(), 180);
    assert!(shots(&ev) == 1);
    assert!(
        has(&ev2, |e| matches!(e, GameEvent::Explosion { .. })),
        "the rocket must explode on the far wall"
    );
}

const EXAMPLE_TOML: &str = r#"
id = "nailgun"
name = "NAILGUN"
fire_mode = "full_auto"
fire_interval = 0.1
magazine = 40
reserve = 200
reload_secs = 2.0
regen_secs = 0.0
auto_reload = true
pellets = 2
spread_deg = 1.5

[recoil]
pitch_kick_deg = 0.4
yaw_jitter_deg = 0.2
recovery_deg_per_sec = 6.0

[projectile]
speed = 18.0
damage = 7.0
radius = 0.03
gravity_scale = 0.1
bounces = 0
restitution = 0.3
lifetime = 1.2
color = [0.8, 0.8, 0.9]
tag = "nail"

[blast]
radius = 0.0

[muzzle_flash]
color = [1.0, 0.9, 0.6]
intensity = 1.5
radius = 2.0
lifetime = 0.05

[sounds]
fire = "laser_turret_pulse"
dry_fire = "ui_hover_tick"
reload_start = "ui_back_whoosh"
reload_end = "ui_click_confirm"
"#;

#[test]
fn weapons_load_from_toml_strictly_and_missing_keys_take_the_plasma_bolts_values() {
    let w = WeaponDef::from_toml_str(EXAMPLE_TOML).unwrap();
    assert_eq!(w.id, "nailgun");
    assert_eq!(w.fire_mode, FireMode::FullAuto);
    assert_eq!((w.magazine, w.reserve, w.pellets), (40, 200, 2));
    assert_eq!(w.projectile.tag, "nail");
    assert_eq!(w.sounds.dry_fire, "ui_hover_tick");

    let minimal = WeaponDef::from_toml_str("id = \"pea\"\nname = \"PEA\"\nmagazine = 6\n").unwrap();
    let mut want = WeaponDef::plasma_bolt();
    want.id = "pea".into();
    want.name = "PEA".into();
    want.magazine = 6;
    assert_eq!(minimal, want);

    for bad in [
        format!("{EXAMPLE_TOML}\nmagazin = 3\n"),
        EXAMPLE_TOML.replace("[recoil]", "[recoil]\nkick = 1.0"),
        EXAMPLE_TOML.replace("full_auto", "automatic"),
    ] {
        assert!(WeaponDef::from_toml_str(&bad).is_err(), "{bad}");
    }
    for bad in ["id = \"\"", "id = \"x\"\nmagazine = 0", "id = \"x\"\npellets = 0"] {
        assert!(WeaponDef::from_toml_str(bad).is_err(), "{bad}");
    }

    for preset in WeaponDef::presets() {
        let text = preset.to_toml_string();
        assert_eq!(WeaponDef::from_toml_str(&text).unwrap(), preset, "{text}");
        assert_eq!(WeaponDef::preset(&preset.id), Some(preset.clone()));
    }
    assert!(WeaponDef::preset("bfg").is_none());
}

#[test]
fn weapons_load_from_a_folder_in_file_name_order() {
    let dir = std::env::temp_dir().join(format!("manifold_weapons_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("b_nailgun.toml"), EXAMPLE_TOML).unwrap();
    std::fs::write(dir.join("a_smg.toml"), WeaponDef::smg().to_toml_string()).unwrap();
    std::fs::write(dir.join("notes.txt"), "not a weapon").unwrap();
    let defs = WeaponDef::load_dir(&dir).unwrap();
    assert_eq!(
        defs.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
        ["smg", "nailgun"]
    );
    std::fs::write(dir.join("c_bad.toml"), "id = \"x\"\nbogus = 1\n").unwrap();
    let err = WeaponDef::load_dir(&dir).unwrap_err();
    assert!(err.contains("c_bad.toml"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

fn count_sfx(s: &GameSession, slug: &str) -> usize {
    s.queued_sfx.iter().filter(|x| *x == slug).count()
}

#[test]
fn a_weapon_with_a_non_finite_or_out_of_range_number_is_rejected_naming_the_field() {
    // `key = value` lines placed in their table; each must be refused with the field named.
    let cases: &[(&str, &str, &str)] = &[
        ("", "fire_interval = nan", "fire_interval"),
        ("", "reload_secs = inf", "reload_secs"),
        ("", "spread_deg = -1.0", "spread_deg"),
        ("[recoil]", "yaw_jitter_deg = inf", "recoil.yaw_jitter_deg"),
        ("[recoil]", "pitch_kick_deg = -2.0", "recoil.pitch_kick_deg"),
        ("[recoil]", "recovery_deg_per_sec = nan", "recoil.recovery_deg_per_sec"),
        ("[projectile]", "damage = nan", "projectile.damage"),
        ("[projectile]", "damage = -5.0", "projectile.damage"),
        ("[projectile]", "gravity_scale = inf", "projectile.gravity_scale"),
        ("[projectile]", "restitution = 1.5", "projectile.restitution"),
        ("[projectile]", "restitution = -0.1", "projectile.restitution"),
        ("[projectile]", "color = [0.5, nan, 0.5]", "projectile.color"),
        ("[projectile]", "color = [2.0, 0.5, 0.5]", "projectile.color"),
        ("[blast]", "force = -1.0", "blast.force"),
        ("[blast]", "player_damage = inf", "blast.player_damage"),
        ("[blast]", "splash_damage = nan", "blast.splash_damage"),
        ("[muzzle_flash]", "intensity = -3.0", "muzzle_flash.intensity"),
        ("[muzzle_flash]", "radius = inf", "muzzle_flash.radius"),
        ("[muzzle_flash]", "lifetime = nan", "muzzle_flash.lifetime"),
        ("[muzzle_flash]", "color = [0.5, 0.5, -1.0]", "muzzle_flash.color"),
    ];
    for (table, line, field) in cases {
        let text = format!("id = \"bad\"\n{table}\n{line}\n");
        let err = WeaponDef::from_toml_str(&text)
            .expect_err(&format!("{line} in {table:?} must be rejected"));
        assert!(err.contains(field), "error for {line} must name {field}: {err}");
    }
    // Negative gravity (a projectile that rises) is allowed, and every preset validates.
    assert!(WeaponDef::from_toml_str("id = \"up\"\n[projectile]\ngravity_scale = -0.5\n").is_ok());
    for p in WeaponDef::presets() {
        p.validate().unwrap();
    }
}

#[test]
fn recoil_recovers_at_the_kicking_weapons_rate_after_switching_weapons() {
    let mut s = range_session();
    let shotgun = WeaponDef::shotgun();
    let (kick, rate) = (
        shotgun.recoil.pitch_kick_deg.to_radians(),
        shotgun.recoil.recovery_deg_per_sec.to_radians(),
    );
    equip(&mut s, shotgun);
    s.step(&PlayerInput::default(), DT);
    let pitch0 = s.player.pitch;
    s.step(&press(), DT);
    assert!((s.player.pitch - pitch0 - kick).abs() < 1e-4);
    // Switch to the plasma bolt (which has no recoil) right after the shot.
    assert!(s.equip_weapon_by_id("plasma"));
    let frames = (kick / rate / DT).ceil() as usize + 2;
    run_frames(&mut s, &PlayerInput::default(), frames);
    assert!(
        (s.player.pitch - pitch0).abs() < 1e-4,
        "the shotgun's kick recovers at the shotgun's rate under the plasma bolt too: pitch {} -> {}",
        pitch0,
        s.player.pitch
    );
    assert!(s.player.recoil_pitch.abs() < 1e-6);
    // Switching back does not move the view.
    assert!(s.equip_weapon_by_id("shotgun"));
    run_frames(&mut s, &PlayerInput::default(), 60);
    assert!((s.player.pitch - pitch0).abs() < 1e-4, "pitch {}", s.player.pitch);
}
