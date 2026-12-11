//! Actors have a display name and a custom prompt text, and every message the engine shows by
//! itself goes through a table a game can override, hide or switch off (#53).

use manifold_assets::AssetRegistry;
use manifold_core::LevelBlueprint;
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::PostProfile;
use manifold_core::world::{EdgeKind, GeometryMode, LevelMeta, Pose};
use manifold_gameplay::{
    BUILTIN_MESSAGE_KEYS, BuiltinMessages, GameEvent, GameSession, LevelDescriptor, LevelManager,
    LevelSource, PlayerInput,
};

const DT: f32 = 1.0 / 60.0;

/// A 3x1 room `a`, the player at (0.5, 0.5) facing east, and the `[[actors]]` / `[[rules]]`
/// tables of `extra` appended.
fn blueprint(extra: &str) -> LevelBlueprint {
    let src = format!(
        r#"
name = "messages"
geometry_mode = "euclidean"
[spawn]
room = "a"
x = 0.5
y = 0.5
[[rooms]]
id = "a"
width = 3
depth = 1
{extra}
"#
    );
    LevelBlueprint::from_toml_str(&src).expect("the blueprint parses")
}

fn session_of(bp: &LevelBlueprint) -> GameSession {
    let world = bp.compile().expect("the blueprint compiles");
    GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern)
}

/// A pickup `id` one cell east of the player, with extra keys.
fn pickup_toml(id: &str, keys: &str) -> String {
    format!(
        r#"
[[actors]]
id = "{id}"
archetype = "static_prop"
room = "a"
x = 1.5
y = 0.5
tag = "pickup"
{keys}
"#
    )
}

/// One frame without input; the label of player 0's interaction prompt.
fn prompt(s: &mut GameSession) -> Option<String> {
    s.step(&PlayerInput::default(), DT);
    s.nearby_prompt.as_ref().map(|p| p.label.clone())
}

/// Press interact once; the ids interacted with and the HUD message after the frame.
fn interact(s: &mut GameSession) -> (Vec<String>, Option<String>) {
    let out = s.step(
        &PlayerInput {
            interact: true,
            ..PlayerInput::default()
        },
        DT,
    );
    let ids = out
        .events
        .iter()
        .filter_map(|e| match e {
            GameEvent::ActorInteracted { actor_id, .. } => Some(actor_id.clone()),
            _ => None,
        })
        .collect();
    (ids, s.hud.message.clone())
}

/// Two one-cell rooms, A's east edge glued mirrored to C's west edge; the player in A walking
/// east. Returns the HUD message of the frame the player crosses the mirror seam.
fn cross_mirror(messages: BuiltinMessages) -> Option<String> {
    let mut b = WorldBuilder::new();
    let a = b
        .euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
        .at(0, 0);
    let c = b
        .euclidean_room(1, 1, 0.0, 2.5, mat::CONCRETE, mat::BRICK, mat::SKY, true, 0)
        .at(0, 0);
    b.link_ex(a, 0, c, 2, EdgeKind::Open, true, 0.0);
    let world = b.finish(LevelMeta {
        spawn: Pose::new(a, 0.5, 0.5, 0.0),
        ..LevelMeta::default()
    });
    let mut s = GameSession::new(world, AssetRegistry::builtin_starter(), PostProfile::CleanModern);
    s.messages = messages;
    let walk = PlayerInput {
        move_forward: 1.0,
        ..PlayerInput::default()
    };
    for _ in 0..240 {
        let out = s.step(&walk, DT);
        if out
            .events
            .iter()
            .any(|e| matches!(e, GameEvent::PortalMirrored { .. }))
        {
            return s.hud.message.clone();
        }
    }
    panic!("the player never crossed the mirror seam");
}

const CHIRALITY: &str = "SPATIAL CHIRALITY INVERTED [MIRROR PORTAL]";

#[test]
fn defaults_are_unchanged() {
    let mut s = session_of(&blueprint(&pickup_toml("lantern_barn", "")));
    assert_eq!(prompt(&mut s).as_deref(), Some("Collect lantern barn"));
    let (ids, msg) = interact(&mut s);
    assert_eq!(ids, vec!["lantern_barn".to_string()]);
    assert_eq!(msg.as_deref(), Some("COLLECTED lantern_barn"));

    // A non-pickup actor is activated.
    let mut s = session_of(&blueprint(
        &pickup_toml("console_a", "").replace("tag = \"pickup\"", "tag = \"interactable\""),
    ));
    assert_eq!(prompt(&mut s).as_deref(), Some("Interact with console a"));
    assert_eq!(interact(&mut s).1.as_deref(), Some("ACTIVATED console_a"));

    assert_eq!(cross_mirror(BuiltinMessages::default()).as_deref(), Some(CHIRALITY));
}

#[test]
fn display_name_is_used_in_prompt_and_message() {
    let bp = blueprint(&pickup_toml("lantern_barn", "display_name = \"Old Lantern\""));
    // The key is written back only when set.
    let toml = bp.to_toml_string().expect("the blueprint serialises");
    assert_eq!(toml.matches("display_name").count(), 1, "{toml}");
    assert!(!toml.contains("interact_prompt"), "{toml}");

    let mut s = session_of(&bp);
    let actor = &s.actors[0];
    assert_eq!(actor.display_name.as_deref(), Some("Old Lantern"));
    assert_eq!(actor.display_label(), "Old Lantern");
    assert_eq!(prompt(&mut s).as_deref(), Some("Collect Old Lantern"));
    let (ids, msg) = interact(&mut s);
    // The id stays the item's identity; only what the player reads changes.
    assert_eq!(ids, vec!["lantern_barn".to_string()]);
    assert!(s.collected_items.contains("lantern_barn"));
    assert_eq!(msg.as_deref(), Some("COLLECTED Old Lantern"));
}

#[test]
fn display_name_names_the_shooter() {
    let mut s = session_of(&blueprint(
        &pickup_toml("turret_7", "display_name = \"Old Gun\"").replace("tag = \"pickup\"", ""),
    ));
    assert_eq!(s.shooter_name("turret_7"), "OLD GUN");
    s.actors[0].display_name = None;
    assert_eq!(s.shooter_name("turret_7"), "TURRET 7");
}

#[test]
fn override_and_hide() {
    let mut s = session_of(&blueprint(&pickup_toml("lantern_barn", "display_name = \"a lantern\"")));
    s.messages.set("collected", "You found {name}").unwrap();
    assert_eq!(s.messages.template("collected"), Some("You found {name}"));
    let (_, msg) = interact(&mut s);
    assert_eq!(msg.as_deref(), Some("You found a lantern"));

    let mut hidden = BuiltinMessages::default();
    hidden.hide("mirror_crossed").unwrap();
    assert_eq!(hidden.template("mirror_crossed"), Some(""));
    assert_eq!(cross_mirror(hidden), None, "a hidden message is not shown");

    // All built-in messages off: neither the pickup nor the mirror says anything ...
    let off = BuiltinMessages {
        enabled: false,
        ..BuiltinMessages::default()
    };
    assert_eq!(cross_mirror(off.clone()), None);
    let mut s = session_of(&blueprint(&pickup_toml("lantern_barn", "")));
    s.messages = off.clone();
    let (ids, msg) = interact(&mut s);
    assert_eq!(ids, vec!["lantern_barn".to_string()]);
    assert_eq!(msg, None, "no built-in message while they are off");
    // ... while a game's own message still shows,
    s.show_message("THE BARN IS COLD", 2.0);
    assert_eq!(s.hud.message.as_deref(), Some("THE BARN IS COLD"));

    // ... and so does a blueprint rule's.
    let rule = r#"
[[rules]]
id = "cold"
[rules.when]
type = "on_actor_interacted"
actor_id = "lantern_barn"
[[rules.actions]]
type = "show_message"
text = "THE LANTERN IS WARM"
duration = 2.0
"#;
    let mut s = session_of(&blueprint(&format!("{}{rule}", pickup_toml("lantern_barn", ""))));
    s.messages = off;
    interact(&mut s);
    for _ in 0..3 {
        s.step(&PlayerInput::default(), DT);
    }
    assert_eq!(s.hud.message.as_deref(), Some("THE LANTERN IS WARM"));
}

#[test]
fn unknown_key_is_an_error() {
    let mut m = BuiltinMessages::default();
    let err = m.set("nope", "x").unwrap_err();
    assert!(err.contains("nope"), "{err}");
    for key in BUILTIN_MESSAGE_KEYS {
        assert!(err.contains(key), "the error lists '{key}': {err}");
    }
    assert!(m.hide("nope").is_err());
    assert_eq!(m.template("nope"), None);
    assert_eq!(m, BuiltinMessages::default(), "a refused key changes nothing");

    // Showing an unknown key shows nothing and is reported once.
    let mut s = session_of(&blueprint(""));
    let before = s.setup_warnings.len();
    s.builtin_message("nope", &[], 2.0);
    s.builtin_message("nope", &[], 2.0);
    assert_eq!(s.hud.message, None);
    assert_eq!(s.setup_warnings.len(), before + 1, "{:?}", s.setup_warnings);
    assert!(s.setup_warnings.last().unwrap().contains("nope"));
}

#[test]
fn every_key_has_a_default() {
    let m = BuiltinMessages::default();
    assert!(m.enabled);
    assert_eq!(BUILTIN_MESSAGE_KEYS.len(), 21);
    for key in BUILTIN_MESSAGE_KEYS {
        let t = m.template(key);
        assert!(t.is_some_and(|t| !t.is_empty()), "'{key}' has no default: {t:?}");
    }
    assert_eq!(m.template("collected"), Some("COLLECTED {name}"));
    assert_eq!(m.template("exit_reached"), Some("EXIT REACHED - LEVEL COMPLETE"));
    assert_eq!(m.template("mirror_crossed"), Some(CHIRALITY));
}

/// A level of one 2x1 room whose title is `title`.
fn level(id: &str, title: &str, next: Option<&str>) -> LevelDescriptor {
    LevelDescriptor {
        id: id.into(),
        title: title.into(),
        description: String::new(),
        geometry_mode: GeometryMode::Euclidean,
        music_track: None,
        ambience_track: None,
        next_level: next.map(str::to_string),
        source: LevelSource::InlineBlueprint(Box::new(blueprint(""))),
    }
}

fn manager() -> LevelManager {
    LevelManager::from_descriptors(
        "messages",
        AssetRegistry::builtin_starter(),
        vec![
            level("first", "First Room", Some("second")),
            level("second", "Second Room", None),
        ],
        Some("first"),
        true,
    )
    .expect("the levels compile")
}

#[test]
fn level_manager_messages_follow_the_table() {
    // Default: the load is announced as before.
    let mut mgr = manager();
    assert!(mgr.load_next_level().unwrap());
    assert_eq!(
        mgr.session().hud.message.as_deref(),
        Some("LOADED [2/2] Second Room")
    );

    let mut table = BuiltinMessages::default();
    table.hide("level_loaded").unwrap();
    table.set("checkpoint_restored", "Back at {nothing}").unwrap();
    let mut mgr = manager();
    mgr.set_messages(table.clone());
    assert_eq!(mgr.messages(), &table);
    assert_eq!(mgr.session().messages, table, "the current session gets the table");
    assert!(mgr.load_next_level().unwrap());
    assert_eq!(mgr.current_level().id, "second");
    assert_eq!(mgr.session().hud.message, None, "level_loaded is hidden");
    assert_eq!(mgr.session().messages, table, "the new session carries the table");

    // The manager's other messages use the table too (an unknown placeholder stays literal).
    assert!(mgr.restore_checkpoint().unwrap());
    assert_eq!(mgr.session().hud.message.as_deref(), Some("Back at {nothing}"));
    assert_eq!(mgr.session().messages, table);

    // A hot reload makes a new session with the manager's table (a change made only on the old
    // session does not carry over).
    mgr.set_messages(BuiltinMessages::default());
    mgr.session_mut().messages.hide("level_reloaded").unwrap();
    mgr.reload_current_level().unwrap();
    assert_eq!(mgr.session().hud.message.as_deref(), Some("HOT-RELOADED 'second'"));
}

#[test]
fn custom_prompt_text() {
    let mut s = session_of(&blueprint(&pickup_toml(
        "cat",
        "display_name = \"Tabby\"\ninteract_prompt = \"Hold to pet\"",
    )));
    assert_eq!(s.actors[0].interact_prompt.as_deref(), Some("Hold to pet"));
    assert_eq!(prompt(&mut s).as_deref(), Some("Hold to pet"));
    // The messages keep the display name.
    assert_eq!(interact(&mut s).1.as_deref(), Some("COLLECTED Tabby"));
}

#[test]
fn substitution_is_single_pass() {
    let mut s = session_of(&blueprint(&pickup_toml("odd", "display_name = \"{item}\"")));
    s.messages.set("collected", "{name} / {item} / {name").unwrap();
    let (_, msg) = interact(&mut s);
    assert_eq!(msg.as_deref(), Some("{item} / {item} / {name"));

    let mut s = session_of(&blueprint(""));
    s.builtin_message("door_locked_key", &[("item", "{door}"), ("door", "x")], 2.0);
    assert_eq!(s.hud.message.as_deref(), Some("LOCKED — REQUIRES '{door}'"));
}
