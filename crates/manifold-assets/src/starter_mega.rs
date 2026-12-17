//! Mega-Pack Starter Content Generators:
//! - 12 New Physics Foley & Biome `.wav` Synthesizers (total 49 SFX/ambience + 16 music = 65 audio files!)
//! - 6 New Sky & Atmosphere `.toml` Environment Presets (total 20 presets!)
//! - 8 New Reusable Declarative NPC Blueprint Templates (total 20 NPC templates!)
//! - 2 Brand-New Flagship Playable Level Blueprints (`physics_proving_grounds`, `zen_garden_sanctuary`, total 10 worlds!)

use crate::starter::EnvironmentPreset;
use crate::starter_ext::{ExtendedAudioSpec, NpcTemplateAsset};
use manifold_core::blueprint::{
    BlueprintActorDef, BlueprintConstraintDef, BlueprintForceFieldDef, BlueprintLightDef, BlueprintNpcDef,
    BlueprintTriggerDef, CardinalSide, ConnectionBlueprint, ExitBlueprint, LevelBlueprint, RoomBlueprint, RoomDecalDef,
    RoomPoseBlueprint, RoomPropDef, ShowcaseBlueprint, WallSignBlueprint,
};
use manifold_core::view::PostProfile;
use manifold_core::world::{
    ActorPhysicsDef, ConstraintKind, DialogueChoiceDef, DialogueNodeDef, EdgeKind, EventRuleDef, ForceFieldKind,
    GeometryMode, NpcBehavior, NpcDisposition, NpcRole, RuleAction, RuleCondition, SkySettings,
};
use std::f32::consts::TAU;

// ============================================================================
// 1. 6 NEW SKY & ATMOSPHERE ENVIRONMENT PRESETS (total 20)
// ============================================================================

pub fn mega_environment_presets() -> Vec<EnvironmentPreset> {
    vec![
        EnvironmentPreset {
            id: "zen_sakura_mist".into(),
            display_name: "Zen Sakura Morning Mist".into(),
            description: "Soft pastel cherry-blossom spring dawn sky with golden-pink horizon light".into(),
            post_profile: PostProfile::CleanModern,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.22, 0.36, 0.64],
                horizon_color: [0.96, 0.78, 0.80],
                sun_dir: [0.62, 0.44, 0.6495],
                sun_color: [1.0, 0.92, 0.86],
                sun_intensity: 2.65,
                ..SkySettings::default()
            },
            fog_color: [0.12, 0.09, 0.10],
            fog_density: 0.022,
            light_color: [1.0, 0.95, 0.92],
        },
        EnvironmentPreset {
            id: "zero_g_nebula".into(),
            display_name: "Zero-G Deep Nebula".into(),
            description: "High-altitude orbital laboratory starfield with violet-cyan nebular twilight".into(),
            post_profile: PostProfile::HighContrastSciFi,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.02, 0.02, 0.09],
                horizon_color: [0.16, 0.12, 0.38],
                sun_dir: [0.35, 0.45, 0.8216],
                sun_color: [0.76, 0.90, 1.0],
                sun_intensity: 2.25,
                ..SkySettings::default()
            },
            fog_color: [0.03, 0.04, 0.09],
            fog_density: 0.024,
            light_color: [0.88, 0.96, 1.0],
        },
        EnvironmentPreset {
            id: "tropical_lagoon".into(),
            display_name: "Tropical Azure Lagoon".into(),
            description: "Radiant turquoise coastal sky and high-noon tropical sunlight".into(),
            post_profile: PostProfile::CleanModern,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.06, 0.36, 0.72],
                horizon_color: [0.54, 0.88, 0.94],
                sun_dir: [0.30, 0.25, 0.9206],
                sun_color: [1.0, 0.98, 0.90],
                sun_intensity: 2.95,
                ..SkySettings::default()
            },
            fog_color: [0.06, 0.11, 0.13],
            fog_density: 0.014,
            light_color: [1.0, 0.99, 0.94],
        },
        EnvironmentPreset {
            id: "volcanic_caldera".into(),
            display_name: "Volcanic Caldera Ash".into(),
            description: "Smoldering charcoal ash twilight lit by fiery subterranean magma glare".into(),
            post_profile: PostProfile::CinematicFilmic,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.12, 0.08, 0.08],
                horizon_color: [0.74, 0.26, 0.10],
                sun_dir: [0.68, -0.32, 0.6597],
                sun_color: [1.0, 0.62, 0.32],
                sun_intensity: 2.40,
                ..SkySettings::default()
            },
            fog_color: [0.14, 0.06, 0.04],
            fog_density: 0.048,
            light_color: [1.0, 0.82, 0.64],
        },
        EnvironmentPreset {
            id: "neon_tokyo_midnight".into(),
            display_name: "Neon Metropolis Midnight".into(),
            description: "Rain-soaked cybernetic midnight sky glowing with emerald and magenta light pollution".into(),
            post_profile: PostProfile::HighContrastSciFi,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.02, 0.04, 0.10],
                horizon_color: [0.10, 0.24, 0.32],
                sun_dir: [-0.35, 0.55, 0.7583],
                sun_color: [0.50, 0.92, 1.0],
                sun_intensity: 1.25,
                ..SkySettings::default()
            },
            fog_color: [0.02, 0.05, 0.09],
            fog_density: 0.044,
            light_color: [0.80, 0.96, 1.0],
        },
        EnvironmentPreset {
            id: "emerald_rainforest".into(),
            display_name: "Emerald Canopy Rainforest".into(),
            description: "Humid dappled golden-green forest light filtering through towering woodland mist".into(),
            post_profile: PostProfile::CinematicFilmic,
            sky: SkySettings {
                enabled: true,
                zenith_color: [0.12, 0.32, 0.26],
                horizon_color: [0.52, 0.74, 0.58],
                sun_dir: [0.45, 0.45, 0.7714],
                sun_color: [0.98, 0.96, 0.82],
                sun_intensity: 2.35,
                ..SkySettings::default()
            },
            fog_color: [0.05, 0.10, 0.07],
            fog_density: 0.036,
            light_color: [0.94, 1.0, 0.88],
        },
    ]
}

// ============================================================================
// 2. 8 NEW REUSABLE NPC BLUEPRINT TEMPLATES (total 20)
// ============================================================================

pub fn mega_npc_templates() -> Vec<NpcTemplateAsset> {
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
            "eva_commander",
            "Commander Kenji Sato",
            "Kinetic Physics Chief",
            "Kinetic Division",
            NpcRole::QuestGiver,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_astronaut",
            140.0,
            1.20,
            "npc_voice_synth_friendly",
            [248, 194, 52],
            "Welcome to the Proving Grounds! Test the jump pad, low-G dome, and buoyancy pool.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Every room here tests a live physics subsystem: kinetic trampolines, 0.25G gravity zones, Archimedes buoyancy, ice friction, and portal-aware ropes.".into(),
                choices: vec![
                    DialogueChoiceDef {
                        label: "Begin the Kinetic Proving Trial.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![RuleAction::StartQuest {
                            quest_id: "kinetic_proving_trial".into(),
                            title: "Kinetic Physics Proving Trial".into(),
                            objective: "Test the Jump Pad, Low-G Dome, and recover the Grapple Hook".into(),
                        }],
                    },
                    DialogueChoiceDef {
                        label: "Just exploring the lab.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![],
                    },
                ],
            }],
        ),
        mk(
            "sanctuary_monk",
            "Master Kenji Takahashi",
            "Keeper of the Jade Lotus",
            "Jade Lotus Order",
            NpcRole::QuestGiver,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_monk",
            120.0,
            1.05,
            "npc_voice_synth_scholar",
            [242, 168, 62],
            "Still water reflects the sky without distortion. Welcome to the sanctuary.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Walk the bamboo paths, cross our folded garden arch, and seek the Golden Chalice in the Tea Pavilion.".into(),
                choices: vec![
                    DialogueChoiceDef {
                        label: "I will meditate at the Koi Cloister.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![RuleAction::StartQuest {
                            quest_id: "lotus_harmony".into(),
                            title: "Harmony of the Folded Garden".into(),
                            objective: "Visit the Jade Tea Pavilion and Koi Cloister".into(),
                        }],
                    },
                    DialogueChoiceDef {
                        label: "Peace be with you.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![],
                    },
                ],
            }],
        ),
        mk(
            "starfighter_pilot",
            "Captain Aria Voss",
            "Orbital Shuttle Pilot",
            "Aether Flight Corps",
            NpcRole::Companion,
            NpcDisposition::Friendly,
            NpcBehavior::FollowPlayer,
            "npc_pilot",
            125.0,
            1.50,
            "npc_voice_synth_friendly",
            [245, 118, 42],
            "Thrusters hot and vectors clear! Lead the way.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "My orbital shuttle is prepped for low-G flight trials. Want me on your wing?".into(),
                choices: vec![
                    DialogueChoiceDef {
                        label: "Form up on me.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![RuleAction::SetNpcBehavior {
                            npc_id: "starfighter_pilot".into(),
                            behavior: NpcBehavior::FollowPlayer,
                        }],
                    },
                    DialogueChoiceDef {
                        label: "Hold position here.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![RuleAction::SetNpcBehavior {
                            npc_id: "starfighter_pilot".into(),
                            behavior: NpcBehavior::Idle,
                        }],
                    },
                ],
            }],
        ),
        mk(
            "forge_blacksmith",
            "Master Torin Ironhand",
            "Runic Armorer & Forgemaster",
            "Hearthforge Guild",
            NpcRole::Merchant,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_blacksmith",
            160.0,
            1.00,
            "npc_voice_synth_merchant",
            [232, 112, 46],
            "Steel remembers the hammer. Need armor or a forged blade?",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "I temper shields, battle axes, and kinetic grapples right on that anvil.".into(),
                choices: vec![
                    DialogueChoiceDef {
                        label: "Reinforce my gear (+25 Health).".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![
                            RuleAction::HealPlayer { amount: 25.0 },
                            RuleAction::PlaySfx { slug: "heal_chime".into() },
                        ],
                    },
                    DialogueChoiceDef {
                        label: "Thank you, Master Torin.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![],
                    },
                ],
            }],
        ),
        mk(
            "emerald_alchemist",
            "Lyra Mire",
            "Botanical Alchemist",
            "Emerald Apothecary",
            NpcRole::Merchant,
            NpcDisposition::Friendly,
            NpcBehavior::Wander,
            "npc_alchemist",
            100.0,
            1.15,
            "npc_voice_synth_scholar",
            [52, 224, 148],
            "Lotus dew, crushed malachite, and spring water — step carefully!",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Care for a restorative botanical elixir distilled from the sanctuary blooms?".into(),
                choices: vec![
                    DialogueChoiceDef {
                        label: "Drink the emerald elixir (+30 Health).".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![
                            RuleAction::HealPlayer { amount: 30.0 },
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
            "fleet_officer",
            "Captain Evelyn Blake",
            "Sector Command Officer",
            "Nexus Fleet Command",
            NpcRole::Guard,
            NpcDisposition::Friendly,
            NpcBehavior::Patrol,
            "npc_officer",
            150.0,
            1.30,
            "npc_voice_synth_friendly",
            [68, 134, 242],
            "All bulkheads green. Report any spatial anomalies immediately.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Our fleet sensors monitor every Euclidean and Möbius transit corridor in the sector.".into(),
                choices: vec![DialogueChoiceDef {
                    label: "Copy that, Captain.".into(),
                    next_node: None,
                    require_item: None,
                    actions: vec![],
                }],
            }],
        ),
        mk(
            "tavern_barkeep",
            "Silas Thorne",
            "Copper Lantern Innkeeper",
            "Free Traders",
            NpcRole::Merchant,
            NpcDisposition::Friendly,
            NpcBehavior::Idle,
            "npc_bartender",
            110.0,
            1.00,
            "npc_voice_synth_merchant",
            [212, 82, 88],
            "Pull up a stool! Travelers from every manifold pass through my hearth.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "Heard rumors of a Möbius mirror loop in the proving grounds that flips your left and right!".into(),
                choices: vec![DialogueChoiceDef {
                    label: "Thanks for the tip, Silas.".into(),
                    next_node: None,
                    require_item: None,
                    actions: vec![],
                }],
            }],
        ),
        mk(
            "runic_golem",
            "Aegis Runic Sentinel",
            "Ancient Stone Automaton",
            "Sanctum Wardens",
            NpcRole::Guard,
            NpcDisposition::Neutral,
            NpcBehavior::GuardPost,
            "creature_golem",
            320.0,
            0.85,
            "npc_voice_synth_scholar",
            [72, 224, 252],
            "THE BOUNDARY HOLDS. PASS IN PEACE, TRAVELER.",
            vec![DialogueNodeDef {
                id: "root".into(),
                text: "RUNIC GEOMETRY STABLE. MANIFOLD CURVATURE WITHIN TOLERANCE.".into(),
                choices: vec![DialogueChoiceDef {
                    label: "Stand down, sentinel.".into(),
                    next_node: None,
                    require_item: None,
                    actions: vec![],
                }],
            }],
        ),
    ]
}

// ============================================================================
// 3. 12 NEW PHYSICS FOLEY & BIOME .WAV SYNTHESIZERS (total 49 SFX + 16 music = 65)
// ============================================================================

pub fn mega_audio_specs() -> [ExtendedAudioSpec; 12] {
    [
        ExtendedAudioSpec {
            slug: "jump_pad_boing",
            category: "physics",
            description: "Elastic pneumatic jump-pad & trampoline kinetic launch boost",
            duration_secs: 0.45,
            sample_fn: synth_jump_pad,
        },
        ExtendedAudioSpec {
            slug: "water_splash_big",
            category: "physics",
            description: "Full-body buoyant water plunge & hydrodynamic bubble cascade",
            duration_secs: 0.62,
            sample_fn: synth_water_splash_big,
        },
        ExtendedAudioSpec {
            slug: "water_swim_stroke",
            category: "physics",
            description: "Submerged swimming stroke & water displacement swish",
            duration_secs: 0.36,
            sample_fn: synth_swim_stroke,
        },
        ExtendedAudioSpec {
            slug: "ice_slide_scrape",
            category: "physics",
            description: "Crystalline skate-glide friction scrape across frozen glacier ice",
            duration_secs: 0.42,
            sample_fn: synth_ice_scrape,
        },
        ExtendedAudioSpec {
            slug: "rope_snap_twang",
            category: "physics",
            description: "High-tension tether rope or spring constraint snap twang",
            duration_secs: 0.38,
            sample_fn: synth_rope_snap,
        },
        ExtendedAudioSpec {
            slug: "crate_wood_smash",
            category: "physics",
            description: "Splintering wooden cargo crate fracture & tumbling debris burst",
            duration_secs: 0.52,
            sample_fn: synth_wood_smash,
        },
        ExtendedAudioSpec {
            slug: "glass_shatter_burst",
            category: "physics",
            description: "High-frequency crystalline glass pane & vial shatter cascade",
            duration_secs: 0.55,
            sample_fn: synth_glass_shatter,
        },
        ExtendedAudioSpec {
            slug: "gravity_field_hum",
            category: "physics",
            description: "Harmonic low-G & zero-G quantum gravity chamber resonance loop",
            duration_secs: 1.80,
            sample_fn: synth_gravity_hum,
        },
        ExtendedAudioSpec {
            slug: "wall_jump_kick",
            category: "physics",
            description: "Crisp parkour boot kick-off wall-jump & air-boost burst",
            duration_secs: 0.24,
            sample_fn: synth_wall_kick,
        },
        ExtendedAudioSpec {
            slug: "grapple_fire_zip",
            category: "physics",
            description: "Magnetic gravity-grabber tether lock-on & pneumatic reel zip",
            duration_secs: 0.34,
            sample_fn: synth_grapple_zip,
        },
        ExtendedAudioSpec {
            slug: "wind_tunnel_rush",
            category: "physics",
            description: "Pressurized aerodynamic wind tunnel & vertical updraft airflow loop",
            duration_secs: 1.80,
            sample_fn: synth_wind_tunnel,
        },
        ExtendedAudioSpec {
            slug: "ambient_zen_waterfall",
            category: "ambience",
            description: "Tranquil sanctuary koi waterfall cascade & distant bamboo wind chime",
            duration_secs: 2.00,
            sample_fn: synth_zen_waterfall,
        },
    ]
}

fn mega_noise(t: f32, seed: u32) -> f32 {
    let idx = (t * 22_050.0) as u32;
    let mut x = idx.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    ((x & 0xFFFF) as f32 / 32767.5) - 1.0
}

fn synth_jump_pad(t: f32) -> f32 {
    let f = 140.0 + 620.0 * (1.0 - (-t * 11.0).exp());
    let wobble = 1.0 + 0.08 * (t * 36.0 * TAU).sin();
    let env = (t / 0.01).min(1.0) * (-t * 5.2).exp();
    ((t * f * wobble * TAU).sin() * 0.7 + (t * f * 1.5 * TAU).sin() * 0.3) * env * 0.65
}
fn synth_water_splash_big(t: f32) -> f32 {
    let env = (t / 0.025).min(1.0) * (-t * 4.5).exp();
    let plunge = (t * (110.0 + 90.0 * (-t * 9.0).exp()) * TAU).sin() * 0.35;
    let bubbles = (t * (480.0 + 280.0 * (t * 22.0).sin()) * TAU).sin() * 0.25;
    let spray = mega_noise(t * 0.72, 503) * 0.55;
    (plunge + bubbles + spray) * env * 0.68
}
fn synth_swim_stroke(t: f32) -> f32 {
    let env = (t / 0.06).min(1.0) * (-t * 7.5).exp();
    let swish = mega_noise(t * 0.45, 509) * 0.65;
    let low = (t * 165.0 * TAU).sin() * 0.35;
    (swish + low) * env * 0.54
}
fn synth_ice_scrape(t: f32) -> f32 {
    let env = (t / 0.03).min(1.0) * (-t * 5.8).exp();
    let ring = (t * 1680.0 * TAU).sin() * 0.28 + (t * 2420.0 * TAU).sin() * 0.22;
    let grit = mega_noise(t * 0.92, 521) * 0.50;
    (ring + grit) * env * 0.52
}
fn synth_rope_snap(t: f32) -> f32 {
    let env = (-t * 8.5).exp();
    let f = 220.0 + 380.0 * (-t * 18.0).exp();
    let twang = (t * f * TAU).sin() * 0.6 + (t * f * 2.02 * TAU).sin() * 0.3;
    let snap = mega_noise(t, 541) * (-t * 45.0).exp() * 0.5;
    (twang + snap) * env * 0.72
}
fn synth_wood_smash(t: f32) -> f32 {
    let env = (-t * 6.2).exp();
    let thud = (t * 118.0 * TAU).sin() * (-t * 14.0).exp() * 0.55;
    let crack = mega_noise(t * 0.85, 547) * ((t * 42.0).sin().abs()) * 0.65;
    (thud + crack) * env * 0.76
}
fn synth_glass_shatter(t: f32) -> f32 {
    let env = (-t * 5.8).exp();
    let s1 = (t * 2640.0 * TAU).sin() * 0.30;
    let s2 = (t * 3890.0 * TAU).sin() * 0.25;
    let s3 = (t * 5120.0 * TAU).sin() * 0.20;
    let tinkle = mega_noise(t, 557) * ((t * 65.0).cos().abs()) * 0.45;
    (s1 + s2 + s3 + tinkle) * env * 0.62
}
fn synth_gravity_hum(t: f32) -> f32 {
    let lfo = 0.72 + 0.28 * (t * 1.5 * TAU).sin();
    let a = (t * 96.0 * TAU).sin() * 0.45;
    let b = (t * 144.0 * TAU).sin() * 0.30;
    let c = (t * 288.0 * TAU + (t * 3.0).sin()).sin() * 0.18;
    (a + b + c) * lfo * 0.48
}
fn synth_wall_kick(t: f32) -> f32 {
    let env = (-t * 18.0).exp();
    let kick = (t * (190.0 - 120.0 * t) * TAU).sin() * 0.7;
    let air = mega_noise(t * 0.7, 563) * (-t * 26.0).exp() * 0.35;
    (kick + air) * env * 0.65
}
fn synth_grapple_zip(t: f32) -> f32 {
    let env = (t / 0.015).min(1.0) * (-t * 7.5).exp();
    let f = 420.0 + 1150.0 * t;
    let reel = (t * f * TAU).sin() * 0.65 + (t * f * 1.5 * TAU).sin() * 0.25;
    (reel + mega_noise(t * 0.6, 571) * 0.2) * env * 0.56
}
fn synth_wind_tunnel(t: f32) -> f32 {
    let gust = 0.68 + 0.32 * (t * 1.2 * TAU).sin();
    let rush = mega_noise(t * 0.55, 577) * 0.48 + mega_noise(t * 0.25, 587) * 0.30;
    let tone = (t * (260.0 + 40.0 * (t * 1.8).sin()) * TAU).sin() * 0.14;
    (rush + tone) * gust * 0.58
}
fn synth_zen_waterfall(t: f32) -> f32 {
    let water = mega_noise(t * 0.42, 593) * 0.36 + mega_noise(t * 0.18, 599) * 0.22;
    let chime_t = t % 1.0;
    let chime = (t * 1174.66 * TAU).sin() * (-chime_t * 4.5).exp() * 0.14;
    (water + chime) * 0.54
}

// ============================================================================
// 4. LEVEL 9: KINETIC PHYSICS PROVING GROUNDS (`physics_proving_grounds`)
// ============================================================================

pub fn starter_physics_proving_grounds_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Kinetic Physics Proving Grounds".into(),
        geometry_mode: GeometryMode::Hybrid,
        seed: 901,
        unit_meters: 2.0,
        post_profile: PostProfile::HighContrastSciFi,
        sky: SkySettings {
            enabled: true,
            zenith_color: [0.05, 0.12, 0.34],
            horizon_color: [0.36, 0.62, 0.86],
            sun_dir: [0.46, 0.38, 0.8025],
            sun_color: [1.0, 0.97, 0.90],
            sun_intensity: 1.95,
            ..SkySettings::default()
        },
        fog_color: [0.04, 0.06, 0.10],
        fog_density: 0.018,
        light_color: [0.92, 0.97, 1.0],
        spawn: RoomPoseBlueprint {
            room: "kinetic_atrium".into(),
            x: 1.5,
            y: 1.5,
            yaw_deg: 42.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "kinetic_atrium".into(),
                width: 6,
                depth: 6,
                floor_z: 0.0,
                ceil_z: 2.8,
                floor_mat: "titanium_hex".into(),
                wall_mat: "scifi_hull".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 2,
                zone: 0,
                pillars: vec![[1, 1], [4, 1], [1, 4], [4, 4]],
                props: vec![
                    RoomPropDef { x: 0, y: 5, kind: "control_desk".into(), rotation_quarter_turns: 0 },
                    RoomPropDef { x: 5, y: 0, kind: "teleport_dais".into(), rotation_quarter_turns: 0 },
                ],
                decals: vec![
                    RoomDecalDef { x: 4, y: 4, kind: "jump_chevron".into(), seed: 0 },
                    RoomDecalDef { x: 2, y: 2, kind: "helipad_h".into(), seed: 0 },
                    RoomDecalDef { x: 3, y: 4, kind: "hazard_box".into(), seed: 0 },
                ],
            },
            RoomBlueprint {
                id: "low_g_dome".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 3.0,
                floor_mat: "quantum_lattice".into(),
                wall_mat: "neon_violet".into(),
                ceil_mat: "void_starfield".into(),
                open_sky: false,
                light_every: 2,
                zone: 1,
                pillars: vec![[1, 1], [3, 3]],
                props: vec![RoomPropDef { x: 4, y: 4, kind: "server_rack".into(), rotation_quarter_turns: 1 }],
                decals: vec![
                    RoomDecalDef { x: 2, y: 2, kind: "magic_array".into(), seed: 0 },
                    RoomDecalDef { x: 3, y: 2, kind: "energy_scorch".into(), seed: 0 },
                ],
            },
            RoomBlueprint {
                id: "buoyancy_pool".into(),
                width: 5,
                depth: 4,
                floor_z: 0.0,
                ceil_z: 2.6,
                floor_mat: "deep_water".into(),
                wall_mat: "ceramic_cobalt".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 0,
                zone: 2,
                pillars: vec![],
                props: vec![],
                decals: vec![
                    RoomDecalDef { x: 2, y: 2, kind: "water_drain".into(), seed: 0 },
                    RoomDecalDef { x: 3, y: 1, kind: "puddle".into(), seed: 0 },
                ],
            },
            RoomBlueprint {
                id: "ice_glide_lane".into(),
                width: 4,
                depth: 4,
                floor_z: 0.0,
                ceil_z: 2.2,
                floor_mat: "frozen_pond".into(),
                wall_mat: "chrome_mirror_hex".into(),
                ceil_mat: "neon_trim".into(),
                open_sky: false,
                light_every: 2,
                zone: 3,
                pillars: vec![],
                props: vec![],
                decals: vec![
                    RoomDecalDef { x: 1, y: 2, kind: "ice_patch".into(), seed: 0 },
                    RoomDecalDef { x: 2, y: 2, kind: "floor_arrow".into(), seed: 0 },
                ],
            },
        ],
        connections: vec![
            ConnectionBlueprint {
                from_room: "kinetic_atrium".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "low_g_dome".into(),
                to_side: CardinalSide::West,
                to_offset: 2,
                length: 2,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            ConnectionBlueprint {
                from_room: "kinetic_atrium".into(),
                from_side: CardinalSide::North,
                from_offset: 2,
                to_room: "buoyancy_pool".into(),
                to_side: CardinalSide::South,
                to_offset: 2,
                length: 2,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            ConnectionBlueprint {
                from_room: "kinetic_atrium".into(),
                from_side: CardinalSide::West,
                from_offset: 2,
                to_room: "ice_glide_lane".into(),
                to_side: CardinalSide::East,
                to_offset: 1,
                length: 2,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            // Non-Euclidean Möbius mirror portal linking the Ice Lane directly into the Low-G Dome!
            ConnectionBlueprint {
                from_room: "ice_glide_lane".into(),
                from_side: CardinalSide::West,
                from_offset: 1,
                to_room: "low_g_dome".into(),
                to_side: CardinalSide::East,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Open,
                flip: true,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
        ],
        exits: vec![ExitBlueprint {
            room: "low_g_dome".into(),
            side: CardinalSide::North,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![
            WallSignBlueprint { room: "kinetic_atrium".into(), side: CardinalSide::North, offset: 0, decor: "lab_chart".into(), seed: 0 },
            WallSignBlueprint { room: "kinetic_atrium".into(), side: CardinalSide::South, offset: 3, decor: "airlock_status".into(), seed: 0 },
            WallSignBlueprint { room: "low_g_dome".into(), side: CardinalSide::South, offset: 2, decor: "graffiti_tag".into(), seed: 0 },
            WallSignBlueprint { room: "ice_glide_lane".into(), side: CardinalSide::North, offset: 1, decor: "radiation_sign".into(), seed: 0 },
        ],
        showcases: vec![
            ShowcaseBlueprint {
                name: "hero_kinetic_atrium".into(),
                pose: RoomPoseBlueprint {
                    room: "kinetic_atrium".into(),
                    x: 1.2,
                    y: 1.2,
                    yaw_deg: 42.0,
                },
            },
            ShowcaseBlueprint {
                name: "low_g_dome_view".into(),
                pose: RoomPoseBlueprint {
                    room: "low_g_dome".into(),
                    x: 1.0,
                    y: 2.5,
                    yaw_deg: 0.0,
                },
            },
            ShowcaseBlueprint {
                name: "buoyancy_pool_view".into(),
                pose: RoomPoseBlueprint {
                    room: "buoyancy_pool".into(),
                    x: 2.5,
                    y: 0.8,
                    yaw_deg: 90.0,
                },
            },
        ],
        actors: vec![
            // Stackable 3D Rigid Body Crates!
            BlueprintActorDef {
                id: "stack_crate_1".into(),
                archetype: "prop".into(),
                room: "kinetic_atrium".into(),
                x: 2.5,
                y: 4.5,
                yaw_deg: 12.0,
                z_offset: 0.0,
                scale: 0.95,
                mesh_asset: Some("cargo_crate".into()),
                audio_asset: None,
                tag: Some("stackable".into()),
                physics: ActorPhysicsDef {
                    mass: 10.0,
                    restitution: 0.12,
                    health: 60.0,
                    destructible: true,
                    explosive_radius: 0.0,
                    explosive_force: 0.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "stack_crate_2".into(),
                archetype: "prop".into(),
                room: "kinetic_atrium".into(),
                x: 2.5,
                y: 4.5,
                yaw_deg: 18.0,
                z_offset: 0.46,
                scale: 0.85,
                mesh_asset: Some("cargo_crate".into()),
                audio_asset: None,
                tag: Some("stackable".into()),
                physics: ActorPhysicsDef {
                    mass: 8.0,
                    restitution: 0.15,
                    health: 50.0,
                    destructible: true,
                    explosive_radius: 0.0,
                    explosive_force: 0.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            // Tethered Pendulum Physics Orb (`DistanceRope` constraint!)
            BlueprintActorDef {
                id: "tethered_orb".into(),
                archetype: "prop".into(),
                room: "kinetic_atrium".into(),
                x: 3.5,
                y: 2.5,
                yaw_deg: 0.0,
                z_offset: 1.10,
                scale: 1.0,
                mesh_asset: Some("emp_grenade".into()),
                audio_asset: None,
                tag: Some("pendulum".into()),
                physics: ActorPhysicsDef {
                    mass: 3.5,
                    restitution: 0.65,
                    health: 0.0,
                    destructible: false,
                    explosive_radius: 0.0,
                    explosive_force: 0.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            // Explosive Test Barrel
            BlueprintActorDef {
                id: "test_barrel".into(),
                archetype: "prop".into(),
                room: "kinetic_atrium".into(),
                x: 4.5,
                y: 2.5,
                yaw_deg: 0.0,
                z_offset: 0.0,
                scale: 1.0,
                mesh_asset: Some("explosive_barrel".into()),
                audio_asset: None,
                tag: Some("explosive".into()),
                physics: ActorPhysicsDef {
                    mass: 12.0,
                    restitution: 0.25,
                    health: 40.0,
                    destructible: true,
                    explosive_radius: 3.2,
                    explosive_force: 22.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            // Showcase Mega-Pack Vehicles & Gear
            BlueprintActorDef {
                id: "mech_showcase".into(),
                archetype: "prop".into(),
                room: "kinetic_atrium".into(),
                x: 5.0,
                y: 5.0,
                yaw_deg: 225.0,
                z_offset: 0.0,
                scale: 1.05,
                mesh_asset: Some("mech_walker".into()),
                audio_asset: None,
                tag: Some("mech".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "shuttle_dock".into(),
                archetype: "prop".into(),
                room: "kinetic_atrium".into(),
                x: 4.8,
                y: 1.4,
                yaw_deg: 150.0,
                z_offset: 0.0,
                scale: 0.85,
                mesh_asset: Some("shuttle_craft".into()),
                audio_asset: None,
                tag: Some("vehicle".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "grapple_pickup".into(),
                archetype: "pickup".into(),
                room: "kinetic_atrium".into(),
                x: 3.5,
                y: 4.5,
                yaw_deg: 0.0,
                z_offset: 0.0,
                scale: 1.0,
                mesh_asset: Some("grapple_hook".into()),
                audio_asset: Some("grapple_fire_zip".into()),
                tag: Some("pickup".into()),
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            // Low-G Dome Props (Spring-mounted crate, Rover, Tesla Transformer)
            BlueprintActorDef {
                id: "spring_crate".into(),
                archetype: "prop".into(),
                room: "low_g_dome".into(),
                x: 2.5,
                y: 2.5,
                yaw_deg: 0.0,
                z_offset: 0.85,
                scale: 0.90,
                mesh_asset: Some("ammo_crate".into()),
                audio_asset: None,
                tag: Some("spring_target".into()),
                physics: ActorPhysicsDef {
                    mass: 4.0,
                    restitution: 0.55,
                    health: 0.0,
                    destructible: false,
                    explosive_radius: 0.0,
                    explosive_force: 0.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "dome_rover".into(),
                archetype: "prop".into(),
                room: "low_g_dome".into(),
                x: 3.5,
                y: 1.5,
                yaw_deg: 150.0,
                z_offset: 0.0,
                scale: 1.0,
                mesh_asset: Some("rover_buggy".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "dome_tesla".into(),
                archetype: "prop".into(),
                room: "low_g_dome".into(),
                x: 1.5,
                y: 3.8,
                yaw_deg: 0.0,
                z_offset: 0.0,
                scale: 1.0,
                mesh_asset: Some("transformer_coil".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            // Buoyancy Pool Floating Barrels & Submersible!
            BlueprintActorDef {
                id: "buoyant_barrel_1".into(),
                archetype: "prop".into(),
                room: "buoyancy_pool".into(),
                x: 2.0,
                y: 2.2,
                yaw_deg: 0.0,
                z_offset: 0.25,
                scale: 0.95,
                mesh_asset: Some("oil_drum".into()),
                audio_asset: None,
                tag: Some("buoyant".into()),
                physics: ActorPhysicsDef {
                    mass: 6.0,
                    restitution: 0.25,
                    health: 0.0,
                    destructible: false,
                    explosive_radius: 0.0,
                    explosive_force: 0.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "pool_sub".into(),
                archetype: "prop".into(),
                room: "buoyancy_pool".into(),
                x: 3.6,
                y: 2.6,
                yaw_deg: 210.0,
                z_offset: 0.15,
                scale: 1.1,
                mesh_asset: Some("submersible".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            // Ice Slide Lane Props
            BlueprintActorDef {
                id: "ice_crate".into(),
                archetype: "prop".into(),
                room: "ice_glide_lane".into(),
                x: 2.5,
                y: 2.0,
                yaw_deg: 0.0,
                z_offset: 0.0,
                scale: 0.9,
                mesh_asset: Some("cargo_crate".into()),
                audio_asset: None,
                tag: Some("ice_slider".into()),
                physics: ActorPhysicsDef {
                    mass: 5.0,
                    restitution: 0.25,
                    health: 0.0,
                    destructible: false,
                    explosive_radius: 0.0,
                    explosive_force: 0.0,
                    ..ActorPhysicsDef::default()
                },
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
            BlueprintActorDef {
                id: "ice_spire_prop".into(),
                archetype: "prop".into(),
                room: "ice_glide_lane".into(),
                x: 1.2,
                y: 3.2,
                yaw_deg: 25.0,
                z_offset: 0.0,
                scale: 1.0,
                mesh_asset: Some("ice_spire".into()),
                audio_asset: None,
                tag: None,
                physics: ActorPhysicsDef::default(),
                pitch_deg: 0.0,
                roll_deg: 0.0,
                ..BlueprintActorDef::default()
            },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_cmdr_sato".into(),
                name: "Commander Kenji Sato".into(),
                title: "Kinetic Physics Lead".into(),
                faction: "Kinetic Division".into(),
                role: NpcRole::QuestGiver,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "kinetic_atrium".into(),
                x: 1.6,
                y: 3.6,
                yaw_deg: -45.0,
                scale: 1.0,
                mesh_asset: "npc_astronaut".into(),
                health: 140.0,
                move_speed: 1.2,
                interact_radius: 2.0,
                sight_range: 7.0,
                waypoints: vec![],
                greeting: "Welcome to the Proving Grounds! Step on the Jump Pad or test the Low-G Dome east.".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Try every live physics zone: Jump Pad at (4.5, 4.5), 0.25G Dome to the East, Buoyancy Pool to the North, and the Ice Möbius Lane to the West!".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Start the Kinetic Proving Trial!".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::StartQuest {
                                    quest_id: "kinetic_proving_trial".into(),
                                    title: "Kinetic Physics Proving Trial".into(),
                                    objective: "Test the Jump Pad, Buoyancy Pool & recover the Grapple Hook".into(),
                                },
                                RuleAction::PlaySfx { slug: "npc_quest_accepted".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Thanks, Commander.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: Some("kinetic_proving_trial".into()),
                quest_title: Some("Kinetic Physics Proving Trial".into()),
                quest_objective: Some("Test the Jump Pad, Buoyancy Pool & recover the Grapple Hook".into()),
                voice_sfx: Some("npc_voice_synth_friendly".into()),
                portrait_color: [248, 194, 52],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_cyber_hound".into(),
                name: "K-9 Vector".into(),
                title: "Autonomous Physics Telemetry Hound".into(),
                faction: "Kinetic Division".into(),
                role: NpcRole::Companion,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::FollowPlayer,
                room: "kinetic_atrium".into(),
                x: 2.7,
                y: 2.4,
                yaw_deg: 220.0,
                scale: 1.0,
                mesh_asset: "creature_hound".into(),
                health: 120.0,
                move_speed: 1.55,
                interact_radius: 1.8,
                sight_range: 8.0,
                waypoints: vec![],
                greeting: "*Happy electronic bark! Ready to follow across portals.*".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "K-9 Vector wags its glowing amber tail and locks onto your portal trail.".into(),
                    choices: vec![DialogueChoiceDef {
                        label: "Good bot! Follow me.".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![RuleAction::PlaySfx { slug: "npc_greet_chime".into() }],
                    }],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_greet_chime".into()),
                portrait_color: [54, 232, 255],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_diver_maris".into(),
                name: "Dr. Elena Maris".into(),
                title: "Hydrodynamics Specialist".into(),
                faction: "Kinetic Division".into(),
                role: NpcRole::Scholar,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Wander,
                room: "buoyancy_pool".into(),
                x: 1.3,
                y: 2.8,
                yaw_deg: -30.0,
                scale: 1.0,
                mesh_asset: "npc_diver".into(),
                health: 130.0,
                move_speed: 1.1,
                interact_radius: 2.0,
                sight_range: 6.0,
                waypoints: vec![],
                greeting: "Jump right into the basin — Archimedes buoyancy keeps barrels afloat and lets you swim!".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Press Space while submerged to swim upward. Watch how dynamic barrels bob across the water surface!".into(),
                    choices: vec![DialogueChoiceDef {
                        label: "Impressive hydrodynamics!".into(),
                        next_node: None,
                        require_item: None,
                        actions: vec![],
                    }],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_scholar".into()),
                portrait_color: [44, 198, 242],
                tuning: Default::default(),
            },
        ],
        lights: vec![
            BlueprintLightDef { id: "launchpad_glow".into(), room: "kinetic_atrium".into(), x: 4.5, y: 4.5, z: 0.45, color: [0.18, 0.98, 0.72], intensity: 3.4, radius: 4.0, flicker: 0.0, spot_dir: [0.0; 3], spot_cos: 0.0, ..BlueprintLightDef::default() },
            BlueprintLightDef { id: "low_g_core".into(), room: "low_g_dome".into(), x: 2.5, y: 2.5, z: 1.65, color: [0.68, 0.34, 1.0], intensity: 3.8, radius: 5.5, flicker: 0.0, spot_dir: [0.0; 3], spot_cos: 0.0, ..BlueprintLightDef::default() },
            BlueprintLightDef { id: "pool_caustic".into(), room: "buoyancy_pool".into(), x: 2.5, y: 2.0, z: 0.9, color: [0.22, 0.84, 1.0], intensity: 2.8, radius: 5.0, flicker: 0.0, spot_dir: [0.0; 3], spot_cos: 0.0, ..BlueprintLightDef::default() },
            BlueprintLightDef { id: "ice_portal_glow".into(), room: "ice_glide_lane".into(), x: 0.6, y: 1.5, z: 1.1, color: [0.42, 0.92, 1.0], intensity: 3.0, radius: 4.0, flicker: 0.0, spot_dir: [0.0; 3], spot_cos: 0.0, ..BlueprintLightDef::default() },
        ],
        triggers: vec![BlueprintTriggerDef {
            id: "enter_low_g_trigger".into(),
            room: "low_g_dome".into(),
            x: 2.5,
            y: 2.5,
            radius: 1.6,
            once: true,
            event_tag: "low_g_entered".into(),
        }],
        doors: vec![],
        force_fields: vec![
            BlueprintForceFieldDef {
                id: "kinetic_jump_pad".into(),
                kind: ForceFieldKind::JumpPad,
                room: "kinetic_atrium".into(),
                x: 4.5,
                y: 4.5,
                z: 0.0,
                radius: 0.65,
                height: 0.40,
                strength: 5.4,
                direction: [0.0, 0.0, 1.0],
            },
            BlueprintForceFieldDef {
                id: "lunar_gravity_zone".into(),
                kind: ForceFieldKind::GravityZone,
                room: "low_g_dome".into(),
                x: 2.5,
                y: 2.5,
                z: 0.0,
                radius: 2.6,
                height: 2.8,
                strength: 0.25,
                direction: [0.0, 0.0, -1.0],
            },
            BlueprintForceFieldDef {
                id: "updraft_vent".into(),
                kind: ForceFieldKind::WindTunnel,
                room: "low_g_dome".into(),
                x: 3.5,
                y: 3.5,
                z: 0.0,
                radius: 0.9,
                height: 2.6,
                strength: 4.2,
                direction: [0.0, 0.0, 1.0],
            },
            BlueprintForceFieldDef {
                id: "hydro_buoyancy_pool".into(),
                kind: ForceFieldKind::WaterBuoyancy,
                room: "buoyancy_pool".into(),
                x: 2.5,
                y: 2.0,
                z: 0.0,
                radius: 2.5,
                height: 0.95,
                strength: 1.0,
                direction: [0.15, 0.0, 0.0],
            },
        ],
        constraints: vec![
            BlueprintConstraintDef {
                id: "pendulum_tether".into(),
                kind: ConstraintKind::DistanceRope,
                actor_a: "tethered_orb".into(),
                actor_b: None,
                anchor_room: "kinetic_atrium".into(),
                anchor_x: 3.5,
                anchor_y: 2.5,
                anchor_z: 2.2,
                rest_length: 0.95,
                stiffness: 0.94,
                damping: 0.25,
                break_force: 45.0,
                axis: [0.0, 0.0, 1.0],
            },
            BlueprintConstraintDef {
                id: "low_g_spring_suspend".into(),
                kind: ConstraintKind::SpringDamper,
                actor_a: "spring_crate".into(),
                actor_b: None,
                anchor_room: "low_g_dome".into(),
                anchor_x: 2.5,
                anchor_y: 2.5,
                anchor_z: 2.4,
                rest_length: 1.2,
                stiffness: 18.0,
                damping: 2.5,
                break_force: 0.0,
                axis: [0.0, 0.0, 1.0],
            },
            BlueprintConstraintDef {
                id: "mech_turntable_motor".into(),
                kind: ConstraintKind::MotorSpinner,
                actor_a: "ice_crate".into(),
                actor_b: None,
                anchor_room: "ice_glide_lane".into(),
                anchor_x: 2.5,
                anchor_y: 2.0,
                anchor_z: 0.2,
                rest_length: 0.0,
                stiffness: 1.4,
                damping: 4.0,
                break_force: 0.0,
                axis: [0.0, 0.0, 1.0],
            },
        ],
        void: Default::default(),
        rules: vec![
            EventRuleDef {
                id: "proving_welcome".into(),
                once: true,
                when: RuleCondition::OnLevelStart,
                require_item: None,
                actions: vec![
                    RuleAction::SetObjective { text: "Explore Jump Pad, Low-G Dome, Buoyancy Pool & Ice Möbius Loop".into() },
                    RuleAction::ShowMessage { text: "Kinetic Physics Proving Grounds — Live Force Fields, Constraints & 3D Stacking".into(), duration: 4.5 },
                ],
            },
            EventRuleDef {
                id: "low_g_alert".into(),
                once: true,
                when: RuleCondition::OnTriggerEntered { trigger_id: "enter_low_g_trigger".into() },
                require_item: None,
                actions: vec![
                    RuleAction::ShowMessage { text: "Entering 0.25G Lunar Gravity Dome — Try Jumping & Wall-Jumping!".into(), duration: 3.5 },
                    RuleAction::PlaySfx { slug: "gravity_field_hum".into() },
                ],
            },
        ],
    }
}

// ============================================================================
// 5. LEVEL 10: ZEN GARDEN SANCTUARY (`zen_garden_sanctuary`)
// ============================================================================

pub fn starter_zen_garden_blueprint() -> LevelBlueprint {
    LevelBlueprint {
        name: "Sakura Zen Garden Sanctuary".into(),
        geometry_mode: GeometryMode::Hybrid,
        seed: 1001,
        unit_meters: 2.0,
        post_profile: PostProfile::CleanModern,
        sky: SkySettings {
            enabled: true,
            zenith_color: [0.22, 0.36, 0.64],
            horizon_color: [0.96, 0.78, 0.80],
            sun_dir: [0.62, 0.44, 0.6495],
            sun_color: [1.0, 0.92, 0.86],
            sun_intensity: 1.80,
            ..SkySettings::default()
        },
        fog_color: [0.11, 0.08, 0.09],
        fog_density: 0.020,
        light_color: [1.0, 0.94, 0.88],
        spawn: RoomPoseBlueprint {
            room: "lotus_courtyard".into(),
            x: 1.5,
            y: 1.5,
            yaw_deg: 38.0,
        },
        rooms: vec![
            RoomBlueprint {
                id: "lotus_courtyard".into(),
                width: 7,
                depth: 6,
                floor_z: 0.0,
                ceil_z: 2.8,
                floor_mat: "moss_velvet".into(),
                wall_mat: "limestone_ashlar".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 0,
                zone: 0,
                pillars: vec![[1, 1], [5, 1], [1, 4], [5, 4]],
                props: vec![
                    RoomPropDef { x: 3, y: 5, kind: "fountain_block".into(), rotation_quarter_turns: 0 },
                ],
                decals: vec![
                    RoomDecalDef { x: 2, y: 2, kind: "petal_scatter".into(), seed: 0 },
                    RoomDecalDef { x: 4, y: 3, kind: "petal_scatter".into(), seed: 1 },
                    RoomDecalDef { x: 3, y: 2, kind: "moss_patch".into(), seed: 0 },
                ],
            },
            RoomBlueprint {
                id: "jade_tea_pavilion".into(),
                width: 5,
                depth: 4,
                floor_z: 0.0,
                ceil_z: 2.1,
                floor_mat: "tatami_mat".into(),
                wall_mat: "cherry_wood".into(),
                ceil_mat: "bamboo_slats".into(),
                open_sky: false,
                light_every: 2,
                zone: 1,
                pillars: vec![[1, 1], [3, 2]],
                props: vec![],
                decals: vec![
                    RoomDecalDef { x: 2, y: 2, kind: "petal_scatter".into(), seed: 0 },
                ],
            },
            RoomBlueprint {
                id: "koi_pond_cloister".into(),
                width: 5,
                depth: 5,
                floor_z: 0.0,
                ceil_z: 2.8,
                floor_mat: "water_ripple".into(),
                wall_mat: "jade_polished".into(),
                ceil_mat: "sky".into(),
                open_sky: true,
                light_every: 0,
                zone: 2,
                pillars: vec![[2, 2]],
                props: vec![],
                decals: vec![
                    RoomDecalDef { x: 1, y: 2, kind: "puddle".into(), seed: 0 },
                    RoomDecalDef { x: 3, y: 3, kind: "petal_scatter".into(), seed: 2 },
                ],
            },
        ],
        connections: vec![
            ConnectionBlueprint {
                from_room: "lotus_courtyard".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "jade_tea_pavilion".into(),
                to_side: CardinalSide::West,
                to_offset: 1,
                length: 2,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            ConnectionBlueprint {
                from_room: "lotus_courtyard".into(),
                from_side: CardinalSide::North,
                from_offset: 2,
                to_room: "koi_pond_cloister".into(),
                to_side: CardinalSide::South,
                to_offset: 2,
                length: 2,
                kind: EdgeKind::Wide,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
            // Folded Non-Euclidean sanctuary arch linking Koi Cloister directly into Tea Pavilion!
            ConnectionBlueprint {
                from_room: "koi_pond_cloister".into(),
                from_side: CardinalSide::East,
                from_offset: 2,
                to_room: "jade_tea_pavilion".into(),
                to_side: CardinalSide::North,
                to_offset: 2,
                length: 1,
                kind: EdgeKind::Open,
                flip: false,
                dz: 0.0,
                one_way: false,
                visuals: None,
            },
        ],
        exits: vec![ExitBlueprint {
            room: "jade_tea_pavilion".into(),
            side: CardinalSide::East,
            offset: 2,
            exit_sign: true,
            visuals: None,
        }],
        signs: vec![
            WallSignBlueprint { room: "jade_tea_pavilion".into(), side: CardinalSide::South, offset: 2, decor: "tapestry_red".into(), seed: 0 },
            WallSignBlueprint { room: "lotus_courtyard".into(), side: CardinalSide::South, offset: 3, decor: "stained_rose".into(), seed: 0 },
        ],
        showcases: vec![
            ShowcaseBlueprint {
                name: "hero_zen_courtyard".into(),
                pose: RoomPoseBlueprint {
                    room: "lotus_courtyard".into(),
                    x: 1.2,
                    y: 1.2,
                    yaw_deg: 38.0,
                },
            },
            ShowcaseBlueprint {
                name: "jade_pavilion_view".into(),
                pose: RoomPoseBlueprint {
                    room: "jade_tea_pavilion".into(),
                    x: 1.0,
                    y: 2.0,
                    yaw_deg: 10.0,
                },
            },
        ],
        actors: vec![
            BlueprintActorDef { id: "zen_fountain".into(), archetype: "prop".into(), room: "lotus_courtyard".into(), x: 3.5, y: 3.0, yaw_deg: 0.0, z_offset: 0.0, scale: 1.15, mesh_asset: Some("marble_fountain_grand".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "lantern_sw".into(), archetype: "prop".into(), room: "lotus_courtyard".into(), x: 1.8, y: 3.4, yaw_deg: 0.0, z_offset: 0.0, scale: 1.0, mesh_asset: Some("pagoda_lantern".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "lantern_ne".into(), archetype: "prop".into(), room: "lotus_courtyard".into(), x: 4.8, y: 4.2, yaw_deg: 45.0, z_offset: 0.0, scale: 1.0, mesh_asset: Some("pagoda_lantern".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "bamboo_nw".into(), archetype: "prop".into(), room: "lotus_courtyard".into(), x: 1.2, y: 4.8, yaw_deg: 15.0, z_offset: 0.0, scale: 1.15, mesh_asset: Some("bamboo_grove".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "willow_se".into(), archetype: "prop".into(), room: "lotus_courtyard".into(), x: 5.8, y: 1.3, yaw_deg: 0.0, z_offset: 0.0, scale: 1.15, mesh_asset: Some("willow_tree".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "sanctuary_bell".into(), archetype: "prop".into(), room: "lotus_courtyard".into(), x: 5.5, y: 4.8, yaw_deg: 215.0, z_offset: 0.0, scale: 1.1, mesh_asset: Some("bell_tower".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "flower_plot".into(), archetype: "prop".into(), room: "lotus_courtyard".into(), x: 2.8, y: 1.2, yaw_deg: 0.0, z_offset: 0.0, scale: 1.0, mesh_asset: Some("flower_bed".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            // Jade Tea Pavilion Interiors
            BlueprintActorDef { id: "tea_table".into(), archetype: "prop".into(), room: "jade_tea_pavilion".into(), x: 2.5, y: 2.0, yaw_deg: 0.0, z_offset: 0.0, scale: 1.0, mesh_asset: Some("dining_table".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "sakura_bonsai".into(), archetype: "prop".into(), room: "jade_tea_pavilion".into(), x: 3.8, y: 1.2, yaw_deg: 0.0, z_offset: 0.0, scale: 1.0, mesh_asset: Some("bonsai_tree".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "pavilion_hearth".into(), archetype: "prop".into(), room: "jade_tea_pavilion".into(), x: 2.5, y: 0.6, yaw_deg: 90.0, z_offset: 0.0, scale: 1.0, mesh_asset: Some("fireplace_hearth".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "golden_chalice".into(), archetype: "pickup".into(), room: "jade_tea_pavilion".into(), x: 3.5, y: 2.8, yaw_deg: 0.0, z_offset: 0.0, scale: 1.0, mesh_asset: Some("relic_chalice".into()), audio_asset: Some("powerup_collect".into()), tag: Some("pickup".into()), physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            // Koi Pond Cloister
            BlueprintActorDef { id: "koi_lotus_1".into(), archetype: "prop".into(), room: "koi_pond_cloister".into(), x: 1.5, y: 3.2, yaw_deg: 0.0, z_offset: 0.0, scale: 1.1, mesh_asset: Some("lily_pad_rock".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "koi_bamboo".into(), archetype: "prop".into(), room: "koi_pond_cloister".into(), x: 3.8, y: 3.8, yaw_deg: 30.0, z_offset: 0.0, scale: 1.15, mesh_asset: Some("bamboo_grove".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef::default(), pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
            BlueprintActorDef { id: "koi_boat".into(), archetype: "prop".into(), room: "koi_pond_cloister".into(), x: 3.4, y: 1.8, yaw_deg: 140.0, z_offset: 0.15, scale: 0.85, mesh_asset: Some("sail_boat".into()), audio_asset: None, tag: None, physics: ActorPhysicsDef { mass: 8.0, restitution: 0.2, health: 0.0, destructible: false, explosive_radius: 0.0, explosive_force: 0.0, ..ActorPhysicsDef::default() }, pitch_deg: 0.0, roll_deg: 0.0, ..BlueprintActorDef::default() },
        ],
        npcs: vec![
            BlueprintNpcDef {
                id: "npc_master_kenji".into(),
                name: "Master Kenji Takahashi".into(),
                title: "Keeper of the Jade Lotus".into(),
                faction: "Jade Lotus Order".into(),
                role: NpcRole::QuestGiver,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Idle,
                room: "lotus_courtyard".into(),
                x: 2.4,
                y: 3.8,
                yaw_deg: -55.0,
                scale: 1.0,
                mesh_asset: "npc_monk".into(),
                health: 120.0,
                move_speed: 1.05,
                interact_radius: 2.0,
                sight_range: 6.0,
                waypoints: vec![],
                greeting: "Welcome to the Sakura Zen Sanctuary. Let the water and petals quiet your thoughts.".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Beyond the eastern arch lies our Jade Tea Pavilion, and northward flows the buoyant Koi Cloister.".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "I seek the Golden Lotus Chalice.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![RuleAction::StartQuest {
                                quest_id: "lotus_harmony".into(),
                                title: "Harmony of the Folded Garden".into(),
                                objective: "Retrieve the Golden Lotus Chalice in the Jade Tea Pavilion".into(),
                            }],
                        },
                        DialogueChoiceDef {
                            label: "Thank you, Master Kenji.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: Some("lotus_harmony".into()),
                quest_title: Some("Harmony of the Folded Garden".into()),
                quest_objective: Some("Retrieve the Golden Lotus Chalice in the Jade Tea Pavilion".into()),
                voice_sfx: Some("npc_voice_synth_scholar".into()),
                portrait_color: [242, 168, 62],
                tuning: Default::default(),
            },
            BlueprintNpcDef {
                id: "npc_lyra_apothecary".into(),
                name: "Lyra Mire".into(),
                title: "Botanical Alchemist".into(),
                faction: "Emerald Apothecary".into(),
                role: NpcRole::Merchant,
                disposition: NpcDisposition::Friendly,
                behavior: NpcBehavior::Wander,
                room: "jade_tea_pavilion".into(),
                x: 1.6,
                y: 2.8,
                yaw_deg: -35.0,
                scale: 1.0,
                mesh_asset: "npc_alchemist".into(),
                health: 100.0,
                move_speed: 1.15,
                interact_radius: 2.0,
                sight_range: 6.0,
                waypoints: vec![],
                greeting: "Freshly brewed lotus tea and emerald elixirs, right by the hearth!".into(),
                dialogue: vec![DialogueNodeDef {
                    id: "root".into(),
                    text: "Would you like a soothing restorative elixir before exploring the Koi Cloister?".into(),
                    choices: vec![
                        DialogueChoiceDef {
                            label: "Yes please (+30 Health).".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![
                                RuleAction::HealPlayer { amount: 30.0 },
                                RuleAction::PlaySfx { slug: "heal_chime".into() },
                            ],
                        },
                        DialogueChoiceDef {
                            label: "Just admiring the bonsai.".into(),
                            next_node: None,
                            require_item: None,
                            actions: vec![],
                        },
                    ],
                }],
                quest_id: None,
                quest_title: None,
                quest_objective: None,
                voice_sfx: Some("npc_voice_synth_scholar".into()),
                portrait_color: [52, 224, 148],
                tuning: Default::default(),
            },
        ],
        lights: vec![
            BlueprintLightDef { id: "lantern_light_1".into(), room: "lotus_courtyard".into(), x: 1.8, y: 3.4, z: 0.9, color: [1.0, 0.78, 0.42], intensity: 2.8, radius: 4.5, flicker: 0.0, spot_dir: [0.0; 3], spot_cos: 0.0, ..BlueprintLightDef::default() },
            BlueprintLightDef { id: "lantern_light_2".into(), room: "lotus_courtyard".into(), x: 4.8, y: 4.2, z: 0.9, color: [1.0, 0.78, 0.42], intensity: 2.8, radius: 4.5, flicker: 0.0, spot_dir: [0.0; 3], spot_cos: 0.0, ..BlueprintLightDef::default() },
            BlueprintLightDef { id: "tea_hearth_glow".into(), room: "jade_tea_pavilion".into(), x: 2.5, y: 1.0, z: 0.65, color: [1.0, 0.56, 0.24], intensity: 3.2, radius: 4.8, flicker: 0.15, spot_dir: [0.0; 3], spot_cos: 0.0, ..BlueprintLightDef::default() },
        ],
        triggers: vec![],
        doors: vec![],
        force_fields: vec![BlueprintForceFieldDef {
            id: "koi_pond_buoyancy".into(),
            kind: ForceFieldKind::WaterBuoyancy,
            room: "koi_pond_cloister".into(),
            x: 2.5,
            y: 2.5,
            z: 0.0,
            radius: 2.4,
            height: 0.75,
            strength: 1.0,
            direction: [0.0, 0.0, 0.0],
        }],
        constraints: vec![],
        void: Default::default(),
        rules: vec![EventRuleDef {
            id: "zen_intro".into(),
            once: true,
            when: RuleCondition::OnLevelStart,
            require_item: None,
            actions: vec![
                RuleAction::SetObjective { text: "Explore Sakura Courtyard, Jade Tea Pavilion & Koi Pond Cloister".into() },
                RuleAction::ShowMessage { text: "Sakura Zen Garden Sanctuary — Speak with Master Kenji".into(), duration: 4.0 },
            ],
        }],
    }
}

/// Automated playtest validating advanced physics: Jump Pad launch, Low-G dome, Buoyancy Pool, Constraints, and NPC interaction!
pub fn default_physics_proving_playtest_toml() -> &'static str {
    r#"name = "Kinetic Physics Proving Grounds — Force Fields, Buoyancy, Constraints & Stacking Playtest"
blueprint = "assets/levels/physics_proving_grounds.toml"
dt = 0.01666667

[[steps]]
label = "talk_to_commander_sato"
frames = 2
teleport_to_npc = "npc_cmdr_sato"
interact = true

[[steps]]
label = "accept_physics_trial"
frames = 2
select_dialogue_choice = 0

[[steps]]
label = "collect_grapple_hook"
frames = 2
teleport_to_actor = "grapple_pickup"
interact = true

[[steps]]
label = "launch_off_kinetic_jump_pad"
frames = 18
teleport_to_field = "kinetic_jump_pad"

[[steps]]
label = "plunge_into_buoyancy_pool"
frames = 18
teleport_to_field = "hydro_buoyancy_pool"

[[steps]]
label = "simulate_low_g_and_constraints"
frames = 15
teleport_to_field = "lunar_gravity_zone"
jump = true

[expect]
min_peak_jump_z = 0.75
min_npcs = 3
talked_npcs = ["npc_cmdr_sato"]
items = ["grapple_pickup"]
jump_pad_triggered = true
water_entered = true
min_constraints = 3
player_alive = true
"#
}
