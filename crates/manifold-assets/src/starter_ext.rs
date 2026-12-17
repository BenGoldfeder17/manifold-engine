//! Extended Starter Content Pack Generators:
//! - 16 New Spatial `.wav` SFX & Ambience Synthesizers (total 36 SFX/ambience + 12 music = 48 audio files)
//! - 6 New Sky & Atmosphere `.toml` Environment Presets (total 14)
//! - 12 Reusable Declarative NPC Blueprint Presets (`assets/npcs/*.toml`)
//! - 2 New Flagship Playable Level Blueprints (`nexus_citadel_hub`, `arctic_anomaly_observatory`, total 8)

use crate::starter::EnvironmentPreset;
use manifold_core::blueprint::{
    BlueprintActorDef, BlueprintDoorDef, BlueprintLightDef, BlueprintNpcDef, BlueprintTriggerDef, CardinalSide,
    ConnectionBlueprint, ExitBlueprint, LevelBlueprint, RoomBlueprint, RoomDecalDef, RoomPoseBlueprint, RoomPropDef,
    ShowcaseBlueprint, WallSignBlueprint,
};
use manifold_core::view::PostProfile;
use manifold_core::world::{
    ActorPhysicsDef, DialogueChoiceDef, DialogueNodeDef, EdgeKind, EventRuleDef, GeometryMode, NpcBehavior,
    NpcDisposition, NpcRole, RuleAction, RuleCondition, SkySettings,
};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Reusable declarative NPC template written to `assets/npcs/<id>.toml` for drop-in LLM authoring.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpcTemplateAsset {
    pub id: String,
    pub display_name: String,
    pub title: String,
    pub faction: String,
    pub role: NpcRole,
    pub disposition: NpcDisposition,
    pub default_behavior: NpcBehavior,
    pub mesh_asset: String,
    pub health: f32,
    pub move_speed: f32,
    pub voice_sfx: String,
    pub portrait_color: [u8; 3],
    pub greeting: String,
    pub sample_dialogue: Vec<DialogueNodeDef>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpcTemplateManifestEntry {
    pub id: String,
    pub role: NpcRole,
    pub mesh_asset: String,
    pub path: String,
    pub description: String,
}

pub fn builtin_npc_templates() -> Vec<NpcTemplateAsset> {
    let mk = |id: &str,
              name: &str,
              title: &str,
              faction: &str,
              role: NpcRole,
              disposition: NpcDisposition,
              behavior: NpcBehavior,
              mesh: &str,
              hp: f32,
              spd: f32,
              voice: &str,
              color: [u8; 3],
              greeting: &str,
              nodes: Vec<DialogueNodeDef>| NpcTemplateAsset {
        id: id.into(),
        display_name: name.into(),
        title: title.into(),
        faction: faction.into(),
        role,
        disposition,
        default_behavior: behavior,
        mesh_asset: mesh.into(),
        health: hp,
        move_speed: spd,
        voice_sfx: voice.into(),
        portrait_color: color,
        greeting: greeting.into(),
        sample_dialogue: nodes,
    };

    vec![
        mk(
            "scientist_researcher",
            "Dr. Elena Vance",
            "Lead Manifold Physicist",
            "Aether Science",
            NpcRole::QuestGiver,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_scientist",
            100.0,
            1.15,
            "npc_voice_synth_friendly",
            [56, 204, 248],
            "Welcome to Aether. Our portal telemetry needs field calibration.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Our manifold sensors detected metric distortion in the eastern wing. Can you inspect the Obelisk Core?".into(),
                choices: vec![
                    DialogueChoiceDef {
                        label: "I will calibrate the Obelisk Core.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![RuleAction::StartQuest {
                            quest_id: "calibrate_manifold".into(),
                            title: "Calibrate the Manifold Core".into(),
                            objective: "Interact with the Obelisk Core in the east chamber".into(),
                        }],
                    },
                    DialogueChoiceDef {
                        label: "Just passing through.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![],
                    },
                ],
            }],
        ),
        mk(
            "station_engineer",
            "Chief Kael Mercer",
            "Fusion Reactor Engineer",
            "Helios Operations",
            NpcRole::QuestGiver,
            NpcDisposition::Friendly,
            NpcBehavior::Wander,
            "npc_engineer",
            120.0,
            1.20,
            "npc_voice_synth_friendly",
            [248, 162, 42],
            "Keep your visor sealed near the plasma conduits.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Cryo-Medbay bulkhead is locked down. Grab the clearance card in Airlock Bay and I will vent the seal.".into(),
                choices: vec![
                    DialogueChoiceDef {
                        label: "Understood. I'll recover the keycard.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![RuleAction::PlaySfx { slug: "npc_quest_accepted".into() }],
                    },
                ],
            }],
        ),
        mk(
            "cyber_merchant",
            "Vex Solari",
            "Quartermaster & Relics Trader",
            "Free Traders",
            NpcRole::Merchant,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_merchant",
            110.0,
            1.05,
            "npc_voice_synth_merchant",
            [245, 198, 66],
            "Fine gear, field medkits, and calibrated energy cells.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Looking for supplies before stepping through a non-Euclidean portal? I keep spare trauma kits and plasma cells.".into(),
                choices: vec![
                    DialogueChoiceDef {
                        label: "Patch me up (+50 HP)".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![
                            RuleAction::HealPlayer { amount: 50.0 },
                            RuleAction::PlaySfx { slug: "heal_chime".into() },
                        ],
                    },
                    DialogueChoiceDef {
                        label: "Maybe later.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![],
                    },
                ],
            }],
        ),
        mk(
            "sanctum_archivist",
            "Archivist Orin",
            "Keeper of Impossible Halls",
            "Arcane Order",
            NpcRole::Scholar,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_archivist",
            100.0,
            1.0,
            "npc_voice_synth_scholar",
            [180, 110, 255],
            "The north archway folds five rooms into one. Step lightly.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Ordinary compasses spin inside the TARDIS Reliquary. Claim the ancient blade to harmonize the threshold.".into(),
                choices: vec![],
            }],
        ),
        mk(
            "security_guard",
            "Officer Dax Sterling",
            "Citadel Perimeter Security",
            "Citadel Guard",
            NpcRole::Guard,
            NpcDisposition::Friendly,
            NpcBehavior::Patrol,
            "npc_guard",
            160.0,
            1.40,
            "npc_voice_synth_friendly",
            [82, 162, 245],
            "All sectors green. Report any rogue sentinels immediately.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Perimeter sensors are locked to friendly IDs. Need an escort through the station?".into(),
                choices: vec![],
            }],
        ),
        mk(
            "field_medic",
            "Dr. Maya Lin",
            "Trauma Corps Specialist",
            "Medical Division",
            NpcRole::Merchant,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_medic",
            100.0,
            1.15,
            "npc_voice_synth_friendly",
            [62, 224, 152],
            "Vitals check? Step closer for a bio-scan.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Portal chirality flips can disorient inner-ear balance. Let me top off your vitals.".into(),
                choices: vec![DialogueChoiceDef {
                    label: "Restore full health".into(),
                    next_node: None,
                    require_item: None,
                    actions: vec![
                        RuleAction::HealPlayer { amount: 100.0 },
                        RuleAction::PlaySfx { slug: "heal_chime".into() },
                    ],
                }],
            }],
        ),
        mk(
            "paladin_knight",
            "Sir Rowan Vale",
            "Oathbound Sanctum Sentinel",
            "Order of the Vault",
            NpcRole::Guard,
            NpcDisposition::Neutral,
            NpcBehavior::GuardPost,
            "npc_knight",
            180.0,
            1.25,
            "npc_voice_synth_scholar",
            [218, 196, 120],
            "Stand fast, traveler. Only the worthy enter the inner vault.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "I guard the sandstone nave against shadow constructs emerging from folded corridors.".into(),
                choices: vec![],
            }],
        ),
        mk(
            "concierge_android",
            "AURA-7",
            "Holographic Plaza Concierge",
            "Nexus Citadel",
            NpcRole::Villager,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_android_guide",
            90.0,
            1.10,
            "npc_greet_chime",
            [42, 232, 255],
            "Welcome to Nexus Citadel. How may I orient your journey?",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "All 100 starter 3D meshes and 64 PBR materials are active across our Euclidean and Non-Euclidean wings.".into(),
                choices: vec![],
            }],
        ),
        mk(
            "hazmat_scout",
            "Scout T. Mercer",
            "Async Liminal Recon",
            "Threshold Survey",
            NpcRole::QuestGiver,
            NpcDisposition::Cautious,
            NpcBehavior::Wander,
            "npc_hazmat_scout",
            110.0,
            1.30,
            "npc_voice_synth_friendly",
            [248, 212, 54],
            "Don't trust the east corridor—it mirrored my compass twice!",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Listen closely: if the fluorescent hum pitches down, a Sentinel is patrolling the pocket chamber.".into(),
                choices: vec![],
            }],
        ),
        mk(
            "portal_wanderer",
            "Kira the Cartographer",
            "Non-Euclidean Wayfinder",
            "Wayfinders",
            NpcRole::Companion,
            NpcDisposition::Friendly,
            NpcBehavior::Wander,
            "npc_wanderer",
            125.0,
            1.55,
            "npc_voice_synth_scholar",
            [74, 236, 198],
            "Five right turns bring you home if you know which pillar to circle.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Want me to follow along and map the portal seams with you?".into(),
                choices: vec![],
            }],
        ),
        mk(
            "netrunner_hacker",
            "Zero-Bit",
            "Cyber-Deck Signal Analyst",
            "Neon Syndicate",
            NpcRole::Scholar,
            NpcDisposition::Neutral,
            NpcBehavior::Idle,
            "npc_cyber_hacker",
            95.0,
            1.35,
            "npc_voice_synth_merchant",
            [248, 74, 192],
            "I'm decrypting the station's bulkheads. Give me a second.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "The security grid runs pure declarative rules—flip one trigger and every light rebakes in real time.".into(),
                choices: vec![],
            }],
        ),
        mk(
            "companion_drone",
            "ECHO-9",
            "Autonomous Portal Companion",
            "Player Ally",
            NpcRole::Companion,
            NpcDisposition::Friendly,
            NpcBehavior::FollowPlayer,
            "npc_companion_drone",
            140.0,
            1.95,
            "npc_greet_chime",
            [56, 245, 192],
            "ECHO-9 online! Following your lead through Euclidean and Non-Euclidean space.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Telemetry synced! I can stay close on patrol or hold position while you scout ahead.".into(),
                choices: vec![],
            }],
        ),
    ]
}

/// 6 Additional Sky & Atmosphere Environment Presets (total 14).
pub fn extended_environment_presets() -> Vec<EnvironmentPreset> {
    vec![
        EnvironmentPreset {
            id: "arctic_aurora".into(),
            display_name: "Arctic Borealis Aurora".into(),
            description: "Crisp polar twilight sky washed in emerald-cyan northern aurora glow".into(),
            post_profile: PostProfile::CinematicFilmic,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.03, 0.14, 0.24],
                horizon_color: [0.22, 0.62, 0.66],
                sun_dir: [-0.42, 0.56, 0.7138627],
                sun_color: [0.76, 0.96, 1.0],
                sun_intensity: 1.95,
                ..SkySettings::default()
            },
            fog_color: [0.06, 0.11, 0.14],
            fog_density: 0.026,
            light_color: [0.86, 0.97, 1.0],
        },
        EnvironmentPreset {
            id: "emerald_forest_mist".into(),
            display_name: "Emerald Botanical Mist".into(),
            description: "Soft morning shafts through humid botanical sanctuary haze".into(),
            post_profile: PostProfile::CleanModern,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.16, 0.36, 0.44],
                horizon_color: [0.64, 0.80, 0.72],
                sun_dir: [0.50, 0.42, 0.7573638],
                sun_color: [0.98, 1.0, 0.88],
                sun_intensity: 2.35,
                ..SkySettings::default()
            },
            fog_color: [0.07, 0.11, 0.09],
            fog_density: 0.032,
            light_color: [0.96, 1.0, 0.92],
        },
        EnvironmentPreset {
            id: "neon_rain_midnight".into(),
            display_name: "Neon Rain Cyberpunk Midnight".into(),
            description: "Electric indigo rainstorm reflecting magenta and cyan skyline neon".into(),
            post_profile: PostProfile::HighContrastSciFi,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.02, 0.03, 0.09],
                horizon_color: [0.18, 0.08, 0.26],
                sun_dir: [-0.30, 0.52, 0.7997499],
                sun_color: [0.58, 0.82, 1.0],
                sun_intensity: 1.05,
                ..SkySettings::default()
            },
            fog_color: [0.03, 0.04, 0.09],
            fog_density: 0.048,
            light_color: [0.82, 0.92, 1.0],
        },
        EnvironmentPreset {
            id: "golden_desert_noon".into(),
            display_name: "Golden Desert Oasis Noon".into(),
            description: "Blazing high-contrast azure zenith over sun-bleached sandstone dunes".into(),
            post_profile: PostProfile::CleanModern,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.08, 0.30, 0.74],
                horizon_color: [0.92, 0.80, 0.58],
                sun_dir: [0.30, 0.24, 0.9232551],
                sun_color: [1.0, 0.95, 0.82],
                sun_intensity: 3.25,
                ..SkySettings::default()
            },
            fog_color: [0.14, 0.11, 0.07],
            fog_density: 0.016,
            light_color: [1.0, 0.95, 0.84],
        },
        EnvironmentPreset {
            id: "violet_void_nebula".into(),
            display_name: "Violet Non-Euclidean Nebula".into(),
            description: "Surreal deep-space violet twilight for impossible TARDIS arenas".into(),
            post_profile: PostProfile::HighContrastSciFi,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.07, 0.02, 0.16],
                horizon_color: [0.36, 0.14, 0.54],
                sun_dir: [0.58, -0.34, 0.7402702],
                sun_color: [0.84, 0.66, 1.0],
                sun_intensity: 1.85,
                ..SkySettings::default()
            },
            fog_color: [0.05, 0.02, 0.09],
            fog_density: 0.042,
            light_color: [0.92, 0.84, 1.0],
        },
        EnvironmentPreset {
            id: "warm_tavern_hearth".into(),
            display_name: "Warm Sanctuary Hearth".into(),
            description: "Cozy candlelit mahogany and stone hall atmosphere".into(),
            post_profile: PostProfile::CinematicFilmic,
            sky: SkySettings { enabled: false, ..SkySettings::default() },
            fog_color: [0.06, 0.04, 0.025],
            fog_density: 0.045,
            light_color: [1.0, 0.86, 0.64],
        },
    ]
}

// ============================================================================
// 2 NEW FLAGSHIP PLAYABLE LEVEL BLUEPRINTS (Levels 7 & 8)
// ============================================================================

/// 7. Nexus Citadel — Living NPC Hub, Trade Plaza & TARDIS Archive (`GeometryMode::Hybrid`).
pub fn starter_nexus_citadel_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Nexus Citadel — Living NPC Hub & Archive".into(),
        geometry_mode: GeometryMode::Hybrid,
        seed: 3001,
        unit_meters: 2.0,
        post_profile: PostProfile::CinematicFilmic,
        sky: SkySettings {
            enabled: true,
            zenith_color: [0.06, 0.16, 0.42],
            horizon_color: [0.46, 0.62, 0.82],
            sun_dir: [0.46, 0.38, 0.8024961],
            sun_color: [1.0, 0.92, 0.78],
            sun_intensity: 1.55,
            ..SkySettings::default()
        },
        fog_color: [0.05, 0.08, 0.12],
        fog_density: 0.016,
        light_color: [1.0, 0.97, 0.92],
        spawn: RoomPoseBlueprint {
            room: "citadel_concourse".into(),
            x: 0.7,
            y: 2.5,
            yaw_deg: 0.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "citadel_concourse".into(),
                width: 6,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 2.10,
                floor_mat: "terrazzo".into(),
                wall_mat: "travertine".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 0,
                zone: 0,
                pillars: vec![[2, 1], [4, 1], [2, 4], [4, 4]],
                props: vec![
                    RoomPropDef { x: 1, y: 0, kind: "kiosk_booth".into(), rotation_quarter_turns: 0 },
                    RoomPropDef { x: 4, y: 0, kind: "counter".into(), rotation_quarter_turns: 0 },
                ],
                decals: vec![
                    RoomDecalDef { x: 3, y: 2, kind: "helipad_h".into(), seed: 0 },
                    RoomDecalDef { x: 2, y: 3, kind: "petal_scatter".into(), seed: 1 },
                ],
            },
            RoomBlueprint {
                id: "cyber_bazaar".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.75,
                floor_mat: "basalt_hex".into(),
                wall_mat: "anodized_titanium".into(),
                ceil_mat: "hex_energy_grid".into(),
                open_sky: false,
                light_every: 2,
                zone: 1,
                pillars: vec![[2, 2], [3, 3]],
                props: vec![
                    RoomPropDef { x: 1, y: 4, kind: "display_case".into(), rotation_quarter_turns: 0 },
                    RoomPropDef { x: 3, y: 0, kind: "counter".into(), rotation_quarter_turns: 2 },
                ],
                decals: vec![
                    RoomDecalDef { x: 2, y: 1, kind: "cable_bundle".into(), seed: 0 },
                    RoomDecalDef { x: 1, y: 2, kind: "energy_scorch".into(), seed: 2 },
                ],
            },
            RoomBlueprint {
                id: "folded_archive".into(),
                width: 5,
                depth: 3,
                floor_z: 0.0,
                ceil_z: 1.80,
                floor_mat: "mosaic_tile".into(),
                wall_mat: "mahogany".into(),
                ceil_mat: "brass_trim".into(),
                open_sky: false,
                light_every: 2,
                zone: 2,
                pillars: vec![[2, 1]],
                props: vec![
                    RoomPropDef { x: 0, y: 2, kind: "bookcase".into(), rotation_quarter_turns: 0 },
                    RoomPropDef { x: 4, y: 2, kind: "bookcase".into(), rotation_quarter_turns: 0 },
                ],
                decals: vec![RoomDecalDef { x: 2, y: 1, kind: "summon_sigil".into(), seed: 3 }],
            },
        ],
        connections: vec![
            ConnectionBlueprint {
                from_room: "citadel_concourse".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "cyber_bazaar".into(),
                to_side: CardinalSide::West,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            // Non-Euclidean mirrored archive vault on the North side of Citadel Concourse
            ConnectionBlueprint {
                from_room: "citadel_concourse".into(),
                from_side: CardinalSide::North,
                from_offset: 3,
                to_room: "folded_archive".into(),
                to_side: CardinalSide::South,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Arch,
                flip: true,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
        ],
        exits: vec![ExitBlueprint {
            room: "cyber_bazaar".into(),
            side: CardinalSide::East,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![
            WallSignBlueprint { room: "citadel_concourse".into(), side: CardinalSide::South, offset: 2, decor: "npc_bulletin".into(), seed: 0 },
            WallSignBlueprint { room: "citadel_concourse".into(), side: CardinalSide::West, offset: 3, decor: "sector_map".into(), seed: 1 },
            WallSignBlueprint { room: "cyber_bazaar".into(), side: CardinalSide::North, offset: 2, decor: "neon_sign".into(), seed: 2 },
            WallSignBlueprint { room: "folded_archive".into(), side: CardinalSide::North, offset: 2, decor: "arcane_banner".into(), seed: 0 },
        ],
        showcases: vec![
            ShowcaseBlueprint {
                name: "citadel_plaza".into(),
                pose: RoomPoseBlueprint { room: "citadel_concourse".into(), x: 0.9, y: 2.5, yaw_deg: 0.0 },
            },
            ShowcaseBlueprint {
                name: "cyber_bazaar_view".into(),
                pose: RoomPoseBlueprint { room: "cyber_bazaar".into(), x: 0.8, y: 2.5, yaw_deg: 0.0 },
            },
        ],
        actors: vec![
            BlueprintActorDef {
                id: "plaza_gazebo".into(),
                archetype: "static_prop".into(),
                room: "citadel_concourse".into(),
                x: 3.1,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("fountain_basin".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "plaza_oak".into(),
                archetype: "static_prop".into(),
                room: "citadel_concourse".into(),
                x: 1.0,
                y: 4.1,
                z_offset: 0.0,
                yaw_deg: 20.0,
                scale: 1.0,
                mesh_asset: Some("oak_tree".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "plaza_bench".into(),
                archetype: "static_prop".into(),
                room: "citadel_concourse".into(),
                x: 2.2,
                y: 3.9,
                z_offset: 0.0,
                yaw_deg: -90.0,
                scale: 1.0,
                mesh_asset: Some("park_bench".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "plaza_hoverbike".into(),
                archetype: "static_prop".into(),
                room: "citadel_concourse".into(),
                x: 4.8,
                y: 4.0,
                z_offset: 0.0,
                yaw_deg: -140.0,
                scale: 1.0,
                mesh_asset: Some("hover_bike".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "bazaar_vending".into(),
                archetype: "static_prop".into(),
                room: "cyber_bazaar".into(),
                x: 0.7,
                y: 0.7,
                z_offset: 0.0,
                yaw_deg: 45.0,
                scale: 1.0,
                mesh_asset: Some("vending_machine".into()),
                audio_asset: None,
                tag: Some("interactable".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "bazaar_arcade".into(),
                archetype: "animated_prop".into(),
                room: "cyber_bazaar".into(),
                x: 4.2,
                y: 0.8,
                z_offset: 0.0,
                yaw_deg: 135.0,
                scale: 1.0,
                mesh_asset: Some("arcade_cabinet".into()),
                audio_asset: None,
                tag: Some("interactable".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "bazaar_billboard".into(),
                archetype: "animated_prop".into(),
                room: "cyber_bazaar".into(),
                x: 4.2,
                y: 4.1,
                z_offset: 0.0,
                yaw_deg: -135.0,
                scale: 1.0,
                mesh_asset: Some("neon_billboard".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "archive_data_core".into(),
                archetype: "animated_prop".into(),
                room: "folded_archive".into(),
                x: 3.6,
                y: 1.5,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("data_core".into()),
                audio_asset: Some("powerup_collect".into()),
                tag: Some("pickup".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_dr_vance".into(),
                name: "Dr. Elena Vance".into(),
                title: "Lead Manifold Physicist".into(),
                faction: "Aether Science".into(),
                role: NpcRole::QuestGiver,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "citadel_concourse".into(),
                x: 2.0,
                y: 2.2,
                yaw_deg: 165.0,
                scale: 1.0,
                mesh_asset: "npc_scientist".into(),
                health: 120.0,
                move_speed: 1.2,
                interact_radius: 2.1,
                sight_range: 6.5,
                waypoints: vec![],
                greeting: "Welcome to Nexus Citadel! Could you retrieve the Quantum Data Core from the Folded Archive?".into(),
                dialogue: vec![
                    DialogueNodeDef {
                        id: "root".into(),
                        text: "Welcome to Nexus Citadel! Our Folded Archive to the north reverses portal chirality, and our Quantum Data Core is stranded inside. Can you retrieve it?".into(),
                        choices: vec![
                            DialogueChoiceDef {
                                label: "Accept Quest: Retrieve the Quantum Data Core".into(),
                                next_node: Some("accepted".into()),
                                require_item: None,
                                actions: vec![
                                    RuleAction::StartQuest {
                                        quest_id: "citadel_data_core".into(),
                                        title: "Recover the Folded Archive Core".into(),
                                        objective: "Enter the North Folded Archive and collect archive_data_core".into(),
                                    },
                                    RuleAction::PlaySfx { slug: "npc_quest_accepted".into() },
                                ],
                            },
                            DialogueChoiceDef {
                                label: "Deliver Quantum Data Core (Complete Quest)".into(),
                                next_node: Some("completed".into()),
                                require_item: Some("archive_data_core".into()),
                                actions: vec![
                                    RuleAction::CompleteQuest {
                                        quest_id: "citadel_data_core".into(),
                                        reward_item: Some("citadel_passkey".into()),
                                    },
                                    RuleAction::UnlockDoor { door_id: "bazaar_gate".into() },
                                    RuleAction::OpenDoor { door_id: "bazaar_gate".into() },
                                    RuleAction::PlaySfx { slug: "npc_quest_complete".into() },
                                ],
                            },
                            DialogueChoiceDef {
                                label: "Tell me about the Cyber Bazaar.".into(),
                                next_node: Some("bazaar_info".into()),
                                require_item: None,
                                actions: vec![],
                            },
                            DialogueChoiceDef {
                                label: "Goodbye for now.".into(),
                                next_node: None,
                                require_item: None,
                                actions: vec![],
                            },
                        ],
                    },
                    DialogueNodeDef {
                        id: "accepted".into(),
                        text: "Excellent! Step through the north archway—ECHO-9 can escort you if you ask it to follow.".into(),
                        choices: vec![],
                    },
                    DialogueNodeDef {
                        id: "completed".into(),
                        text: "Outstanding work! I've issued your Citadel Passkey and opened the East Cyber Bazaar gate.".into(),
                        choices: vec![],
                    },
                    DialogueNodeDef {
                        id: "bazaar_info".into(),
                        text: "Vex Solari trades trauma kits and energy cells there, and Zero-Bit monitors the station's holographic grid.".into(),
                        choices: vec![DialogueChoiceDef {
                            label: "Back to main topics".into(),
                            next_node: Some("root".into()),
                            require_item: None,
                            actions: vec![],
                        }],
                    },
                ],
                quest_id: Some("citadel_data_core".into()),
                quest_title: Some("Recover the Folded Archive Core".into()),
                quest_objective: Some("Enter the North Folded Archive and collect archive_data_core".into()),
                voice_sfx: Some("npc_voice_synth_friendly".into()),
                portrait_color: [56, 204, 248],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_echo_companion".into(),
                name: "ECHO-9".into(),
                title: "Portal Companion Drone".into(),
                faction: "Player Ally".into(),
                role: NpcRole::Companion,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::FollowPlayer,
                room: "citadel_concourse".into(),
                x: 2.4,
                y: 3.5,
                yaw_deg: -65.0,
                scale: 1.0,
                mesh_asset: "npc_companion_drone".into(),
                health: 150.0,
                move_speed: 2.0,
                interact_radius: 2.0,
                sight_range: 8.0,
                waypoints: vec![],
                greeting: "ECHO-9 synced! Ready to follow you across any portal seam.".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Navigation arrays online! Would you like me to follow closely or hold position here in the Concourse?".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Follow me through the Citadel".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::SetNpcBehavior {
                                    npc_id: "npc_echo_companion".into(),
                                    behavior: NpcBehavior::FollowPlayer,
                                },
                                RuleAction::ShowMessage { text: "ECHO-9 IS NOW FOLLOWING YOU".into(), duration: 2.5 },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Hold position here".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::SetNpcBehavior {
                                    npc_id: "npc_echo_companion".into(),
                                    behavior: NpcBehavior::Idle,
                                },
                                RuleAction::ShowMessage { text: "ECHO-9 HOLDING POSITION".into(), duration: 2.5 },
                            ],
                        },
                    ],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_greet_chime".into()),
                portrait_color: [56, 245, 192],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_merchant_vex".into(),
                name: "Vex Solari".into(),
                title: "Quartermaster & Supplies".into(),
                faction: "Free Traders".into(),
                role: NpcRole::Merchant,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "citadel_concourse".into(),
                x: 4.4,
                y: 1.2,
                yaw_deg: 135.0,
                scale: 1.0,
                mesh_asset: "npc_merchant".into(),
                health: 120.0,
                move_speed: 1.1,
                interact_radius: 2.1,
                sight_range: 6.0,
                waypoints: vec![],
                greeting: "Stocking up before the Bazaar? Best med-gel in the sector!".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Welcome traveler! I carry restorative field stimulants and calibrated portal beacons.".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Apply Field Med-Gel (+50 HP)".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::HealPlayer { amount: 50.0 },
                                RuleAction::PlaySfx { slug: "heal_chime".into() },
                                RuleAction::ShowMessage { text: "VEX APPLIED MED-GEL (+50 HP)".into(), duration: 2.4 },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Take Complimentary Survey Beacon".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::GiveItem { item: "survey_beacon".into() },
                                RuleAction::PlaySfx { slug: "powerup_collect".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Thanks, I'm all set.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_merchant".into()),
                portrait_color: [248, 198, 66],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_guard_dax".into(),
                name: "Officer Dax Sterling".into(),
                title: "Citadel Patrol".into(),
                faction: "Citadel Guard".into(),
                role: NpcRole::Guard,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Patrol,
                room: "citadel_concourse".into(),
                x: 5.0,
                y: 2.8,
                yaw_deg: 180.0,
                scale: 1.0,
                mesh_asset: "npc_guard".into(),
                health: 160.0,
                move_speed: 1.3,
                interact_radius: 2.0,
                sight_range: 7.0,
                waypoints: vec![
                    RoomPoseBlueprint { room: "citadel_concourse".into(), x: 5.0, y: 1.5, yaw_deg: 90.0 },
                    RoomPoseBlueprint { room: "citadel_concourse".into(), x: 5.0, y: 3.6, yaw_deg: -90.0 },
                ],
                greeting: "Citadel Concourse secure. Stay sharp near the Folded Archive.".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Patrol loop active. If any rogue constructs breach from the Bazaar, I'll intercept them.".into(),
                    choices: vec![],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_friendly".into()),
                portrait_color: [86, 168, 250],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_hacker_zero".into(),
                name: "Zero-Bit".into(),
                title: "Cyber-Grid Netrunner".into(),
                faction: "Neon Syndicate".into(),
                role: NpcRole::Scholar,
                disposition: NpcDisposition::Neutral,
                behavior: NpcBehavior::Idle,
                room: "cyber_bazaar".into(),
                x: 2.4,
                y: 3.4,
                yaw_deg: -90.0,
                scale: 1.0,
                mesh_asset: "npc_cyber_hacker".into(),
                health: 100.0,
                move_speed: 1.25,
                interact_radius: 2.1,
                sight_range: 6.0,
                waypoints: vec![],
                greeting: "Careful—this bazaar runs pure ray-traced neon reflections.".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Every hex tile overhead is live WGSL emissive geometry. Need me to ping the east exit?".into(),
                    choices: vec![DialogueChoiceDef {
                        label: "Highlight the East Exit".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![
                            RuleAction::SetObjective { text: "EXIT VIA EAST CYBER BAZAAR PORTAL".into() },
                            RuleAction::PlaySfx { slug: "terminal_chime".into() },
                        ],
                    }],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_merchant".into()),
                portrait_color: [248, 74, 192],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_archive_orin".into(),
                name: "Archivist Orin".into(),
                title: "Folded Vault Keeper".into(),
                faction: "Arcane Order".into(),
                role: NpcRole::Scholar,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "folded_archive".into(),
                x: 1.3,
                y: 1.5,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: "npc_archivist".into(),
                health: 110.0,
                move_speed: 1.0,
                interact_radius: 2.1,
                sight_range: 6.0,
                waypoints: vec![],
                greeting: "Notice how your left and right flipped upon entering this vault?".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "The Quantum Data Core floats just east of here. Return it to Dr. Vance to unlock the Cyber Bazaar.".into(),
                    choices: vec![],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_scholar".into()),
                portrait_color: [184, 118, 255],
                tuning: Default::default(),
            },
        ],
        lights: vec![
            BlueprintLightDef {
                id: "bazaar_magenta_neon".into(),
                room: "cyber_bazaar".into(),
                x: 4.0,
                y: 4.0,
                z: 1.10,
                color: [1.0, 0.24, 0.74],
                intensity: 3.4,
                radius: 5.5,
                flicker: 0.06,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "bazaar_cyan_neon".into(),
                room: "cyber_bazaar".into(),
                x: 1.2,
                y: 1.2,
                z: 1.05,
                color: [0.16, 0.90, 1.0],
                intensity: 3.2,
                radius: 5.2,
                flicker: 0.03,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "archive_gold_glow".into(),
                room: "folded_archive".into(),
                x: 3.5,
                y: 1.5,
                z: 0.85,
                color: [1.0, 0.80, 0.30],
                intensity: 3.0,
                radius: 4.8,
                flicker: 0.05,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
        ],
        triggers: vec![BlueprintTriggerDef {
            id: "citadel_welcome_trigger".into(),
            room: "citadel_concourse".into(),
            x: 1.5,
            y: 2.5,
            radius: 1.1,
            once: true,
            event_tag: "citadel_welcome".into(),
        }],
        doors: vec![BlueprintDoorDef {
            id: "bazaar_gate".into(),
            room: "citadel_concourse".into(),
            side: CardinalSide::East,
            offset: 2,
            locked: true,
            open: false,
            required_item: Some("citadel_passkey".into()),
            open_kind: EdgeKind::Wide,
            closed_kind: EdgeKind::Wall,
        }],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![
            EventRuleDef {
                id: "citadel_intro_rule".into(),
                once: true,
                when: RuleCondition::OnTriggerEntered {
                    trigger_id: "citadel_welcome_trigger".into(),
                },
                require_item: None,
                actions: vec![
                    RuleAction::ShowMessage {
                        text: "NEXUS CITADEL — PRESS [E] NEAR NPCS TO TALK · [TAB] OPEN CODEX".into(),
                        duration: 4.0,
                    },
                    RuleAction::SetObjective {
                        text: "SPEAK WITH DR. ELENA VANCE [E] IN CITADEL CONCOURSE".into(),
                    },
                ],
            },
            EventRuleDef {
                id: "pickup_archive_data_core".into(),
                once: true,
                when: RuleCondition::OnActorInteracted {
                    actor_id: "archive_data_core".into(),
                },
                require_item: None,
                actions: vec![
                    RuleAction::GiveItem {
                        item: "archive_data_core".into(),
                    },
                    RuleAction::PlaySfx {
                        slug: "powerup_collect".into(),
                    },
                    RuleAction::ShowMessage {
                        text: "QUANTUM DATA CORE RECOVERED — RETURN TO DR. ELENA VANCE".into(),
                        duration: 4.0,
                    },
                    RuleAction::SetObjective {
                        text: "RETURN QUANTUM DATA CORE TO DR. ELENA VANCE IN CONCOURSE".into(),
                    },
                ],
            },
        ],
    }
}

/// 8. Borealis Arctic Anomaly Observatory (`GeometryMode::Hybrid`).
pub fn starter_arctic_observatory_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Borealis Arctic Anomaly Observatory".into(),
        geometry_mode: GeometryMode::Hybrid,
        seed: 4096,
        unit_meters: 2.0,
        post_profile: PostProfile::CinematicFilmic,
        sky: SkySettings {
            enabled: true,
            zenith_color: [0.02, 0.08, 0.18],
            horizon_color: [0.12, 0.42, 0.50],
            sun_dir: [-0.42, 0.56, 0.7138627],
            sun_color: [0.68, 0.90, 1.0],
            sun_intensity: 1.15,
            ..SkySettings::default()
        },
        fog_color: [0.05, 0.10, 0.14],
        fog_density: 0.024,
        light_color: [0.88, 0.97, 1.0],
        spawn: RoomPoseBlueprint {
            room: "glacier_landing".into(),
            x: 0.8,
            y: 2.5,
            yaw_deg: 0.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "glacier_landing".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 2.20,
                floor_mat: "snow_pack".into(),
                wall_mat: "glacier_ice".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 0,
                zone: 0,
                pillars: vec![[1, 1], [4, 4]],
                props: vec![],
                decals: vec![
                    RoomDecalDef { x: 2, y: 2, kind: "footprints".into(), seed: 0 },
                    RoomDecalDef { x: 3, y: 2, kind: "footprints".into(), seed: 1 },
                ],
            },
            RoomBlueprint {
                id: "borealis_dome".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 1.85,
                floor_mat: "anodized_titanium".into(),
                wall_mat: "rune_stone".into(),
                ceil_mat: "holo_glass".into(),
                open_sky: false,
                light_every: 2,
                zone: 1,
                pillars: vec![[2, 1], [3, 4]],
                props: vec![RoomPropDef { x: 1, y: 0, kind: "server_rack".into(), rotation_quarter_turns: 0 }],
                decals: vec![RoomDecalDef { x: 2, y: 2, kind: "rune_circle".into(), seed: 2 }],
            },
        ],
        connections: vec![ConnectionBlueprint {
            from_room: "glacier_landing".into(),
            from_side: CardinalSide::East,
            from_offset: 2,
            to_room: "borealis_dome".into(),
            to_side: CardinalSide::West,
            to_offset: 2,
            length: 1,
            kind: EdgeKind::Arch,
            flip: false,
            dz: 0.0,
            one_way: false,
            visuals: None,
        }],
        exits: vec![ExitBlueprint {
            room: "borealis_dome".into(),
            side: CardinalSide::East,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![
            WallSignBlueprint { room: "borealis_dome".into(), side: CardinalSide::North, offset: 2, decor: "sector_map".into(), seed: 0 },
            WallSignBlueprint { room: "borealis_dome".into(), side: CardinalSide::South, offset: 2, decor: "medbay_cross".into(), seed: 1 },
        ],
        showcases: vec![ShowcaseBlueprint {
            name: "arctic_camp".into(),
            pose: RoomPoseBlueprint { room: "glacier_landing".into(), x: 0.8, y: 2.5, yaw_deg: 0.0 },
        }],
        actors: vec![
            BlueprintActorDef {
                id: "camp_fire".into(),
                archetype: "animated_prop".into(),
                room: "glacier_landing".into(),
                x: 2.5,
                y: 2.1,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("campfire_pit".into()),
                audio_asset: Some("ambient_tavern_hearth".into()),
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "glacier_radar".into(),
                archetype: "animated_prop".into(),
                room: "glacier_landing".into(),
                x: 3.9,
                y: 3.9,
                z_offset: 0.0,
                yaw_deg: -120.0,
                scale: 1.0,
                mesh_asset: Some("radar_dish".into()),
                audio_asset: None,
                tag: Some("interactable".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "arctic_pine".into(),
                archetype: "static_prop".into(),
                room: "glacier_landing".into(),
                x: 1.0,
                y: 4.0,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("pine_tree".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "dome_crystal_tree".into(),
                archetype: "animated_prop".into(),
                room: "borealis_dome".into(),
                x: 2.5,
                y: 2.5,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("crystal_tree".into()),
                audio_asset: None,
                tag: Some("objective_beacon".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "dome_teleporter".into(),
                archetype: "animated_prop".into(),
                room: "borealis_dome".into(),
                x: 3.9,
                y: 1.2,
                z_offset: 0.0,
                yaw_deg: 0.0,
                scale: 1.0,
                mesh_asset: Some("teleporter_pad".into()),
                audio_asset: Some("portal_transition".into()),
                tag: Some("interactable".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_polar_scout".into(),
                name: "Scout T. Mercer".into(),
                title: "Polar Anomaly Recon".into(),
                faction: "Threshold Survey".into(),
                role: NpcRole::QuestGiver,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "glacier_landing".into(),
                x: 2.2,
                y: 3.0,
                yaw_deg: -135.0,
                scale: 1.0,
                mesh_asset: "npc_hazmat_scout".into(),
                health: 120.0,
                move_speed: 1.25,
                interact_radius: 2.1,
                sight_range: 7.0,
                waypoints: vec![],
                greeting: "Warm up by the campfire—the aurora interference inside the Borealis Dome is off the charts!".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "The crystalline tree inside the Borealis Dome is resonating with polar magnetic lines. Can you scan it and check Dr. Lin's telemetry?".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "I'll inspect the Borealis Dome.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::StartQuest {
                                    quest_id: "borealis_scan".into(),
                                    title: "Scan the Borealis Crystal Anomaly".into(),
                                    objective: "Speak with Dr. Maya Lin inside the Borealis Dome".into(),
                                },
                                RuleAction::PlaySfx { slug: "npc_quest_accepted".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Stay warm out here.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: Some("borealis_scan".into()),
                quest_title: Some("Scan the Borealis Crystal Anomaly".into()),
                quest_objective: Some("Speak with Dr. Maya Lin inside the Borealis Dome".into()),
                voice_sfx: Some("npc_voice_synth_friendly".into()),
                portrait_color: [248, 212, 54],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_dr_maya".into(),
                name: "Dr. Maya Lin".into(),
                title: "Cryo-Biomedical Specialist".into(),
                faction: "Medical Division".into(),
                role: NpcRole::Merchant,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "borealis_dome".into(),
                x: 1.4,
                y: 3.4,
                yaw_deg: -45.0,
                scale: 1.0,
                mesh_asset: "npc_medic".into(),
                health: 100.0,
                move_speed: 1.15,
                interact_radius: 2.1,
                sight_range: 6.0,
                waypoints: vec![],
                greeting: "Step out of the arctic chill—let me check your vitals.".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "The crystal tree's harmonics actually stabilize thermal drop. Need a bio-stim before you head east?".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Restore Health & Complete Borealis Scan".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::HealPlayer { amount: 100.0 },
                                RuleAction::CompleteQuest {
                                    quest_id: "borealis_scan".into(),
                                    reward_item: Some("aurora_prism".into()),
                                },
                                RuleAction::PlaySfx { slug: "npc_quest_complete".into() },
                            ],
                        },
                    ],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_friendly".into()),
                portrait_color: [62, 224, 152],
                tuning: Default::default(),
            },
        ],
        lights: vec![
            BlueprintLightDef {
                id: "campfire_warm_glow".into(),
                room: "glacier_landing".into(),
                x: 2.5,
                y: 2.1,
                z: 0.45,
                color: [1.0, 0.56, 0.16],
                intensity: 3.8,
                radius: 5.0,
                flicker: 0.28,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
            BlueprintLightDef {
                id: "borealis_crystal_cyan".into(),
                room: "borealis_dome".into(),
                x: 2.5,
                y: 2.5,
                z: 1.10,
                color: [0.24, 0.90, 1.0],
                intensity: 3.6,
                radius: 5.5,
                flicker: 0.05,
                spot_dir: [0.0; 3],
                spot_cos: 0.0,
                ..BlueprintLightDef::default()
            },
        ],
        triggers: vec![],
        doors: vec![],
        force_fields: vec![],
        constraints: vec![],
        void: Default::default(),
        rules: vec![],
    }
}

// ============================================================================
// 16 EXTENDED SPATIAL SFX & AMBIENCE DSP SYNTHESIZERS (total 36 SFX/ambience)
// ============================================================================

pub struct ExtendedAudioSpec {
    pub slug: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub duration_secs: f32,
    pub sample_fn: fn(f32) -> f32,
}

pub fn extended_audio_specs() -> [ExtendedAudioSpec; 16] {
    [
        ExtendedAudioSpec {
            slug: "npc_greet_chime",
            category: "npc",
            description: "Warm friendly two-note NPC conversation greeting chime",
            duration_secs: 0.42,
            sample_fn: synth_npc_greet,
        },
        ExtendedAudioSpec {
            slug: "npc_voice_synth_friendly",
            category: "npc",
            description: "Melodic synthesized speech cadence for friendly NPCs",
            duration_secs: 0.35,
            sample_fn: synth_npc_friendly,
        },
        ExtendedAudioSpec {
            slug: "npc_voice_synth_merchant",
            category: "npc",
            description: "Upbeat trade-booth merchant vocal synth greeting",
            duration_secs: 0.40,
            sample_fn: synth_npc_merchant,
        },
        ExtendedAudioSpec {
            slug: "npc_voice_synth_scholar",
            category: "npc",
            description: "Resonant crystalline archivist vocal tone",
            duration_secs: 0.46,
            sample_fn: synth_npc_scholar,
        },
        ExtendedAudioSpec {
            slug: "npc_quest_accepted",
            category: "quest",
            description: "Heroic rising fifth quest-accepted journal fanfare",
            duration_secs: 0.78,
            sample_fn: synth_quest_accept,
        },
        ExtendedAudioSpec {
            slug: "npc_quest_complete",
            category: "quest",
            description: "Triumphant four-note harmonic quest completion chord",
            duration_secs: 1.05,
            sample_fn: synth_quest_complete,
        },
        ExtendedAudioSpec {
            slug: "ui_hover_tick",
            category: "ui",
            description: "Crisp glassmorphic UI menu hover micro-tick",
            duration_secs: 0.09,
            sample_fn: synth_ui_hover,
        },
        ExtendedAudioSpec {
            slug: "ui_click_confirm",
            category: "ui",
            description: "Tactile UI button confirm glass click",
            duration_secs: 0.16,
            sample_fn: synth_ui_click,
        },
        ExtendedAudioSpec {
            slug: "ui_back_whoosh",
            category: "ui",
            description: "Soft downward menu dismiss sweep",
            duration_secs: 0.22,
            sample_fn: synth_ui_back,
        },
        ExtendedAudioSpec {
            slug: "hitmarker_ping",
            category: "combat",
            description: "Clean high-precision projectile hitmarker confirmation tick",
            duration_secs: 0.14,
            sample_fn: synth_hitmarker,
        },
        ExtendedAudioSpec {
            slug: "ambient_cyber_city_rain",
            category: "ambience",
            description: "Atmospheric cyber-plaza rainfall and distant neon city hum",
            duration_secs: 2.00,
            sample_fn: synth_cyber_rain,
        },
        ExtendedAudioSpec {
            slug: "ambient_tavern_hearth",
            category: "ambience",
            description: "Warm crackling stone hearth embers and quiet hall resonance",
            duration_secs: 1.80,
            sample_fn: synth_hearth,
        },
        ExtendedAudioSpec {
            slug: "ambient_arctic_wind",
            category: "ambience",
            description: "High-altitude polar howling gale across frozen glacial ridges",
            duration_secs: 2.00,
            sample_fn: synth_arctic_wind,
        },
        ExtendedAudioSpec {
            slug: "ambient_spaceship_bridge",
            category: "ambience",
            description: "Subtle starship command bridge ventilation & telemetry hum",
            duration_secs: 1.80,
            sample_fn: synth_bridge_hum,
        },
        ExtendedAudioSpec {
            slug: "heal_chime",
            category: "interaction",
            description: "Restorative harmonic medical regeneration shimmer",
            duration_secs: 0.62,
            sample_fn: synth_heal_chime,
        },
        ExtendedAudioSpec {
            slug: "shield_recharge",
            category: "combat",
            description: "Rising electromagnetic plasma capacitor recharge whine",
            duration_secs: 0.75,
            sample_fn: synth_shield_recharge,
        },
    ]
}

fn ext_noise(t: f32, seed: u32) -> f32 {
    let idx = (t * 22_050.0) as u32;
    let mut x = idx.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    ((x & 0xFFFF) as f32 / 32767.5) - 1.0
}

fn synth_npc_greet(t: f32) -> f32 {
    let f = if t < 0.16 { 587.33 } else { 880.0 };
    let env = (t / 0.015).min(1.0) * (-t * 6.0).exp();
    ((t * f * TAU).sin() * 0.7 + (t * f * 2.0 * TAU).sin() * 0.25) * env * 0.48
}
fn synth_npc_friendly(t: f32) -> f32 {
    let syll = ((t * 11.0).sin() * 0.5 + 0.5).powf(0.6);
    let f = 260.0 + 75.0 * (t * 9.0).sin();
    ((t * f * TAU).sin() * 0.6 + (t * f * 2.0 * TAU).sin() * 0.3) * syll * (-t * 4.5).exp() * 0.45
}
fn synth_npc_merchant(t: f32) -> f32 {
    let f = if t < 0.14 {
        330.0
    } else if t < 0.26 {
        392.0
    } else {
        493.88
    };
    let env = (t / 0.01).min(1.0) * (-t * 5.0).exp();
    ((t * f * TAU).sin() * 0.65 + (t * f * 1.5 * TAU).sin() * 0.35) * env * 0.48
}
fn synth_npc_scholar(t: f32) -> f32 {
    let env = (t / 0.03).min(1.0) * (-t * 3.8).exp();
    let a = (t * 440.0 * TAU).sin();
    let b = (t * 659.25 * TAU).sin();
    let c = (t * 987.77 * TAU).sin() * 0.4;
    (a * 0.45 + b * 0.35 + c * 0.20) * env * 0.46
}
fn synth_quest_accept(t: f32) -> f32 {
    let f = if t < 0.20 {
        392.0
    } else if t < 0.42 {
        587.33
    } else {
        783.99
    };
    let env = (t / 0.02).min(1.0) * (-t * 2.8).exp();
    ((t * f * TAU).sin() * 0.65 + (t * f * 2.0 * TAU).sin() * 0.35) * env * 0.52
}
fn synth_quest_complete(t: f32) -> f32 {
    let f = if t < 0.18 {
        523.25
    } else if t < 0.36 {
        659.25
    } else if t < 0.54 {
        783.99
    } else {
        1046.50
    };
    let env = (t / 0.015).min(1.0) * (-t * 2.2).exp();
    let chord = (t * 523.25 * TAU).sin() * 0.25 + (t * 783.99 * TAU).sin() * 0.20;
    ((t * f * TAU).sin() * 0.55 + chord) * env * 0.54
}
fn synth_ui_hover(t: f32) -> f32 {
    (t * 1480.0 * TAU).sin() * (-t * 42.0).exp() * 0.36
}
fn synth_ui_click(t: f32) -> f32 {
    let f = if t < 0.04 { 920.0 } else { 1320.0 };
    (t * f * TAU).sin() * (-t * 26.0).exp() * 0.48
}
fn synth_ui_back(t: f32) -> f32 {
    let f = (720.0 - t * 1800.0).max(220.0);
    (t * f * TAU).sin() * (-t * 16.0).exp() * 0.42
}
fn synth_hitmarker(t: f32) -> f32 {
    let click = (t * 2200.0 * TAU).sin() * (-t * 48.0).exp();
    let body = (t * 980.0 * TAU).sin() * (-t * 32.0).exp();
    (click * 0.6 + body * 0.4) * 0.56
}
fn synth_cyber_rain(t: f32) -> f32 {
    let rain = ext_noise(t * 0.85, 401) * 0.32 + ext_noise(t * 0.35, 409) * 0.18;
    let hum = (t * 82.0 * TAU).sin() * 0.14 + (t * 164.0 * TAU).sin() * 0.08;
    (rain + hum) * 0.55
}
fn synth_hearth(t: f32) -> f32 {
    let crack = if ext_noise(t * 0.04, 419).abs() > 0.88 { ext_noise(t, 421) * 0.55 } else { 0.0 };
    let warm = (t * 58.0 * TAU).sin() * 0.22 + ext_noise(t * 0.12, 431) * 0.16;
    (warm + crack) * 0.55
}
fn synth_arctic_wind(t: f32) -> f32 {
    let gust = 0.55 + 0.45 * (t * 0.7 * TAU).sin();
    let howl = (t * (420.0 + 90.0 * (t * 1.3).sin()) * TAU).sin() * 0.16;
    (ext_noise(t * 0.22, 439) * 0.34 + howl) * gust * 0.60
}
fn synth_bridge_hum(t: f32) -> f32 {
    let sub = (t * 54.0 * TAU).sin() * 0.36 + (t * 108.0 * TAU).sin() * 0.20;
    let air = ext_noise(t * 0.10, 443) * 0.12;
    (sub + air) * 0.46
}
fn synth_heal_chime(t: f32) -> f32 {
    let env = (t / 0.04).min(1.0) * (-t * 3.8).exp();
    let f = 523.25 + 260.0 * (t / 0.62).min(1.0);
    ((t * f * TAU).sin() * 0.6 + (t * f * 1.5 * TAU).sin() * 0.4) * env * 0.50
}
fn synth_shield_recharge(t: f32) -> f32 {
    let env = (t / 0.08).min(1.0) * (1.0 - (t / 0.78).min(1.0) * 0.75);
    let f = 180.0 + 780.0 * (t / 0.75).min(1.0);
    ((t * f * TAU).sin() * 0.7 + (t * f * 2.0 * TAU).sin() * 0.3) * env * 0.48
}
