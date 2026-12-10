//! Player weapons: the default loadout reproduces the old hard-coded plasma bolt exactly.

use manifold_assets::AssetRegistry;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{
    ActorPhysicsDef, ActorSpawnDef, LevelMeta, NpcBehavior, NpcDisposition, NpcRole, NpcSpawnDef,
    NpcTuning, Pose, World,
};
use manifold_gameplay::{GameEvent, GameSession, PlayerInput};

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
    let mut inp = PlayerInput::default();
    // Hold the trigger every frame (cooldown-limited), then every third frame (empties the
    // magazine), then every frame again with an empty magazine (regenerated rounds go at once).
    inp.fire = i < 120 || ((120..400).contains(&i) && i % 3 == 0) || (400..520).contains(&i);
    inp.fire |= (900..960).contains(&i) && i % 2 == 0;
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
fn legacy_trace() -> String {
    let mut s = session(trace_world());
    let mut trace = String::new();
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
    }
    trace
}

#[test]
fn the_default_weapon_reproduces_the_old_plasma_bolt_frame_by_frame() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("legacy_plasma_trace.txt");
    let got = legacy_trace();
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

/// Same words and integers, floats within 1e-3 (relative above 1).
fn lines_match_approx(a: &str, b: &str) -> bool {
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
                (Ok(fx), Ok(fy)) => (fx - fy).abs() <= 1e-3 * fx.abs().max(1.0),
                _ => x == y,
            }
        })
}
