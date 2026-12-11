//! Data-driven player weapons: [`WeaponDef`] (what a weapon is, loadable from TOML),
//! [`CarriedWeapon`] (one weapon a player carries, with its magazine, reserve and timers) and the
//! loadout on [`CharacterController`] (`weapons`, `equipped`).
//!
//! [`GameSession::step`] ticks every carried weapon, reloads on [`PlayerInput::reload`] and fires
//! the equipped one: on the press edge [`PlayerInput::fire`] for [`FireMode::SemiAuto`] and
//! [`FireMode::Burst`], while [`PlayerInput::fire_held`] for [`FireMode::FullAuto`]. Every shot
//! spawns `pellets` portal-crossing projectiles and reports [`GameEvent::PlayerFired`] and
//! [`GameEvent::WeaponFired`].
//!
//! The default loadout is [`WeaponDef::plasma_bolt`], the engine's original weapon: 24 rounds that
//! regenerate one per 1.15 s, no reserve, no reloads, one bolt every 0.24 s.
//!
//! A weapon file (`assets/weapons/<id>.toml` by convention) lists only the keys it changes;
//! every other key keeps the plasma bolt's value, and an unknown key is an error:
//!
//! ```toml
//! id = "smg"
//! name = "SMG"                 # HUD label
//! fire_mode = "full_auto"      # semi_auto | full_auto | burst
//! fire_interval = 0.085        # seconds between shots (1 / rounds per second)
//! magazine = 30
//! reserve = 120                # rounds carried besides the magazine
//! reload_secs = 1.6
//! pellets = 1
//! spread_deg = 2.0             # half-angle of the spread cone
//!
//! [recoil]
//! pitch_kick_deg = 0.5
//! recovery_deg_per_sec = 10.0
//!
//! [projectile]
//! speed = 20.0
//! damage = 11.0
//! tag = "smg_round"
//! ```

use crate::{CharacterController, GameEvent, GameSession, PlayerInput, TransientLight};
use manifold_core::world::Pose;
use manifold_physics::{DEFAULT_EXPLOSION_DAMAGE, DEFAULT_SPLASH_DAMAGE, Projectile};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// How the trigger fires a [`WeaponDef`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FireMode {
    /// One shot per press of fire ([`PlayerInput::fire`]).
    #[default]
    SemiAuto,
    /// Shots every `fire_interval` while fire is held ([`PlayerInput::fire_held`] or `fire`).
    FullAuto,
    /// `burst_count` shots, `fire_interval` apart, per press of fire.
    Burst,
}

/// The projectile each pellet of a [`WeaponDef`] spawns (see [`Projectile`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WeaponProjectile {
    /// Cells per second.
    pub speed: f32,
    /// Damage on a direct hit.
    pub damage: f32,
    /// Collision radius in cells.
    pub radius: f32,
    /// Fraction of gravity the projectile feels.
    pub gravity_scale: f32,
    /// Bounces off walls before it stops at the next one.
    pub bounces: u8,
    /// Speed kept on a bounce.
    pub restitution: f32,
    /// Seconds before it disappears.
    pub lifetime: f32,
    /// Linear RGB colour of the projectile sprite.
    pub color: [f32; 3],
    /// Tag written into [`Projectile::tag`].
    pub tag: String,
}

impl Default for WeaponProjectile {
    fn default() -> Self {
        Self {
            speed: 12.5,
            damage: 32.0,
            radius: 0.06,
            gravity_scale: 0.02,
            bounces: 1,
            restitution: 0.85,
            lifetime: 3.0,
            color: [0.18, 0.90, 1.0],
            tag: "plasma_bolt".into(),
        }
    }
}

/// The explosion where a projectile of a [`WeaponDef`] lands (`radius = 0` for none).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WeaponBlast {
    /// Blast radius in cells (`0` = the projectile does not explode).
    pub radius: f32,
    /// Radial impulse at the centre.
    pub force: f32,
    /// Damage to the player at the centre, scaled by distance falloff.
    pub player_damage: f32,
    /// Damage to hostile NPCs and destructible actors at the centre, scaled by distance falloff.
    pub splash_damage: f32,
}

impl Default for WeaponBlast {
    fn default() -> Self {
        Self {
            radius: 0.0,
            force: 0.0,
            player_damage: DEFAULT_EXPLOSION_DAMAGE,
            splash_damage: DEFAULT_SPLASH_DAMAGE,
        }
    }
}

/// How a shot moves the view. Angles are in degrees.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WeaponRecoil {
    /// Upward pitch kick per shot.
    pub pitch_kick_deg: f32,
    /// Random sideways kick per shot, up to this much either way (drawn from the session RNG).
    pub yaw_jitter_deg: f32,
    /// How fast the pitch kick returns, in degrees per second (`0` = it stays).
    pub recovery_deg_per_sec: f32,
}

/// The light flash at the muzzle on every shot (`intensity = 0` or `lifetime = 0` for none).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MuzzleFlash {
    /// Linear RGB.
    pub color: [f32; 3],
    pub intensity: f32,
    /// Reach in cells.
    pub radius: f32,
    /// Seconds.
    pub lifetime: f32,
}

impl Default for MuzzleFlash {
    fn default() -> Self {
        Self {
            color: [0.22, 0.90, 1.0],
            intensity: 3.4,
            radius: 3.0,
            lifetime: 0.10,
        }
    }
}

/// Sound slugs a weapon plays through [`GameSession::queued_sfx`] (empty = silent).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WeaponSounds {
    pub fire: String,
    /// Fire pressed with an empty magazine.
    pub dry_fire: String,
    pub reload_start: String,
    pub reload_end: String,
}

impl Default for WeaponSounds {
    fn default() -> Self {
        Self {
            fire: "laser_turret_pulse".into(),
            dry_fire: String::new(),
            reload_start: String::new(),
            reload_end: String::new(),
        }
    }
}

/// A weapon: how it fires, what it fires, how it is fed. `WeaponDef::default()` is
/// [`WeaponDef::plasma_bolt`], and a TOML file may leave out any key to keep the plasma bolt's
/// value (see the [module documentation](self)).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WeaponDef {
    /// Unique id, reported in weapon events.
    pub id: String,
    /// HUD label.
    pub name: String,
    pub fire_mode: FireMode,
    /// Shots per press in [`FireMode::Burst`].
    pub burst_count: u32,
    /// Seconds between shots (`1 / rounds per second`). At most one shot per frame.
    pub fire_interval: f32,
    /// Magazine size (at least 1).
    pub magazine: u32,
    /// Rounds carried besides the magazine when the weapon is given or refilled.
    pub reserve: u32,
    /// The reserve never runs out (`reserve` is then ignored).
    pub infinite_reserve: bool,
    /// Seconds a reload takes.
    pub reload_secs: f32,
    /// One round appears in the magazine every `regen_secs` while it is not full, from nowhere
    /// (`0` = no regeneration). The plasma bolt's recharge.
    pub regen_secs: f32,
    /// Reload by itself after the last round is fired or the trigger is pulled on empty.
    pub auto_reload: bool,
    /// Projectiles per shot. A shot uses one round whatever the pellet count.
    pub pellets: u32,
    /// Half-angle in degrees of the cone the pellets scatter in (drawn from the session RNG;
    /// `0` = every pellet flies straight and no random number is drawn).
    pub spread_deg: f32,
    pub recoil: WeaponRecoil,
    pub projectile: WeaponProjectile,
    pub blast: WeaponBlast,
    pub muzzle_flash: MuzzleFlash,
    pub sounds: WeaponSounds,
}

impl Default for WeaponDef {
    fn default() -> Self {
        Self {
            id: "plasma".into(),
            name: "PLASMA".into(),
            fire_mode: FireMode::SemiAuto,
            burst_count: 3,
            fire_interval: 0.24,
            magazine: 24,
            reserve: 0,
            infinite_reserve: false,
            reload_secs: 1.5,
            regen_secs: 1.15,
            auto_reload: true,
            pellets: 1,
            spread_deg: 0.0,
            recoil: WeaponRecoil::default(),
            projectile: WeaponProjectile::default(),
            blast: WeaponBlast::default(),
            muzzle_flash: MuzzleFlash::default(),
            sounds: WeaponSounds::default(),
        }
    }
}

impl WeaponDef {
    /// The engine's original weapon and the default loadout: a cyan plasma bolt every 0.24 s,
    /// 24 rounds regenerating one per 1.15 s, no reserve and so no reloads.
    pub fn plasma_bolt() -> Self {
        Self::default()
    }

    /// Full-automatic: 30-round magazine, 120 in reserve, light recoil and a little spread.
    pub fn smg() -> Self {
        Self {
            id: "smg".into(),
            name: "SMG".into(),
            fire_mode: FireMode::FullAuto,
            fire_interval: 0.085,
            magazine: 30,
            reserve: 120,
            reload_secs: 1.6,
            regen_secs: 0.0,
            spread_deg: 2.0,
            recoil: WeaponRecoil {
                pitch_kick_deg: 0.5,
                yaw_jitter_deg: 0.3,
                recovery_deg_per_sec: 10.0,
            },
            projectile: WeaponProjectile {
                speed: 20.0,
                damage: 11.0,
                radius: 0.04,
                gravity_scale: 0.0,
                bounces: 0,
                restitution: 0.2,
                lifetime: 1.5,
                color: [1.0, 0.85, 0.35],
                tag: "smg_round".into(),
            },
            muzzle_flash: MuzzleFlash {
                color: [1.0, 0.8, 0.4],
                intensity: 2.4,
                radius: 2.2,
                lifetime: 0.05,
            },
            sounds: Self::magazine_sounds("laser_turret_pulse"),
            ..Self::default()
        }
    }

    /// Three-round burst per press: 24-round magazine, 96 in reserve.
    pub fn burst_rifle() -> Self {
        Self {
            id: "burst_rifle".into(),
            name: "BURST".into(),
            fire_mode: FireMode::Burst,
            burst_count: 3,
            fire_interval: 0.07,
            magazine: 24,
            reserve: 96,
            reload_secs: 1.8,
            regen_secs: 0.0,
            spread_deg: 0.8,
            recoil: WeaponRecoil {
                pitch_kick_deg: 0.7,
                yaw_jitter_deg: 0.2,
                recovery_deg_per_sec: 9.0,
            },
            projectile: WeaponProjectile {
                speed: 24.0,
                damage: 16.0,
                radius: 0.04,
                gravity_scale: 0.0,
                bounces: 0,
                restitution: 0.2,
                lifetime: 1.5,
                color: [0.55, 1.0, 0.45],
                tag: "rifle_round".into(),
            },
            muzzle_flash: MuzzleFlash {
                color: [0.7, 1.0, 0.5],
                intensity: 2.6,
                radius: 2.4,
                lifetime: 0.05,
            },
            sounds: Self::magazine_sounds("laser_turret_pulse"),
            ..Self::default()
        }
    }

    /// Eight pellets in a 6 degree cone per shot, six shells, a strong kick.
    pub fn shotgun() -> Self {
        Self {
            id: "shotgun".into(),
            name: "SHOTGUN".into(),
            fire_mode: FireMode::SemiAuto,
            fire_interval: 0.8,
            magazine: 6,
            reserve: 30,
            reload_secs: 2.2,
            regen_secs: 0.0,
            pellets: 8,
            spread_deg: 6.0,
            recoil: WeaponRecoil {
                pitch_kick_deg: 4.0,
                yaw_jitter_deg: 0.8,
                recovery_deg_per_sec: 14.0,
            },
            projectile: WeaponProjectile {
                speed: 16.0,
                damage: 9.0,
                radius: 0.035,
                gravity_scale: 0.05,
                bounces: 0,
                restitution: 0.2,
                lifetime: 0.9,
                color: [1.0, 0.6, 0.25],
                tag: "buckshot".into(),
            },
            muzzle_flash: MuzzleFlash {
                color: [1.0, 0.65, 0.3],
                intensity: 4.5,
                radius: 3.2,
                lifetime: 0.08,
            },
            sounds: Self::magazine_sounds("wall_jump_kick"),
            ..Self::default()
        }
    }

    /// One slow rocket per load that explodes where it lands (radius 2.2 cells).
    pub fn rocket_launcher() -> Self {
        Self {
            id: "rocket_launcher".into(),
            name: "ROCKET".into(),
            fire_mode: FireMode::SemiAuto,
            fire_interval: 1.0,
            magazine: 1,
            reserve: 8,
            reload_secs: 1.8,
            regen_secs: 0.0,
            recoil: WeaponRecoil {
                pitch_kick_deg: 3.0,
                yaw_jitter_deg: 0.0,
                recovery_deg_per_sec: 6.0,
            },
            projectile: WeaponProjectile {
                speed: 7.5,
                damage: 40.0,
                radius: 0.08,
                gravity_scale: 0.0,
                bounces: 0,
                restitution: 0.2,
                lifetime: 4.0,
                color: [1.0, 0.45, 0.15],
                tag: "rocket".into(),
            },
            blast: WeaponBlast {
                radius: 2.2,
                force: 16.0,
                player_damage: DEFAULT_EXPLOSION_DAMAGE,
                splash_damage: 110.0,
            },
            muzzle_flash: MuzzleFlash {
                color: [1.0, 0.55, 0.2],
                intensity: 5.0,
                radius: 3.5,
                lifetime: 0.12,
            },
            sounds: Self::magazine_sounds("grapple_fire_zip"),
            ..Self::default()
        }
    }

    fn magazine_sounds(fire: &str) -> WeaponSounds {
        WeaponSounds {
            fire: fire.into(),
            dry_fire: "ui_hover_tick".into(),
            reload_start: "ui_back_whoosh".into(),
            reload_end: "ui_click_confirm".into(),
        }
    }

    /// Every built-in preset: plasma bolt, SMG, burst rifle, shotgun, rocket launcher.
    pub fn presets() -> Vec<WeaponDef> {
        vec![
            Self::plasma_bolt(),
            Self::smg(),
            Self::burst_rifle(),
            Self::shotgun(),
            Self::rocket_launcher(),
        ]
    }

    /// The built-in preset with this id (`plasma`, `smg`, `burst_rifle`, `shotgun`,
    /// `rocket_launcher`).
    pub fn preset(id: &str) -> Option<WeaponDef> {
        Self::presets().into_iter().find(|w| w.id == id)
    }

    /// Rounds per second (`1 / fire_interval`).
    pub fn rounds_per_second(&self) -> f32 {
        1.0 / self.fire_interval.max(1e-6)
    }

    /// Check every value: a non-empty id, `magazine` and `pellets` at least 1, every number
    /// finite, every number but `projectile.gravity_scale` at least 0, `spread_deg` and
    /// `recoil.pitch_kick_deg` at most 90, `recoil.yaw_jitter_deg` at most 180,
    /// `projectile.restitution` in `0..=1` and colour channels in `0..=1`. The error names the
    /// field. [`WeaponDef::from_toml_str`] calls it; a weapon built in code is not checked unless
    /// the game calls it.
    pub fn validate(&self) -> Result<(), String> {
        let id = &self.id;
        if id.trim().is_empty() {
            return Err("weapon id must not be empty".into());
        }
        if self.magazine == 0 {
            return Err(format!("weapon '{id}': magazine must be at least 1"));
        }
        if self.pellets == 0 {
            return Err(format!("weapon '{id}': pellets must be at least 1"));
        }
        let (p, b, r, f) = (
            &self.projectile,
            &self.blast,
            &self.recoil,
            &self.muzzle_flash,
        );
        let non_negative = [
            ("fire_interval", self.fire_interval),
            ("reload_secs", self.reload_secs),
            ("regen_secs", self.regen_secs),
            ("spread_deg", self.spread_deg),
            ("recoil.pitch_kick_deg", r.pitch_kick_deg),
            ("recoil.yaw_jitter_deg", r.yaw_jitter_deg),
            ("recoil.recovery_deg_per_sec", r.recovery_deg_per_sec),
            ("projectile.speed", p.speed),
            ("projectile.damage", p.damage),
            ("projectile.lifetime", p.lifetime),
            ("projectile.radius", p.radius),
            ("blast.radius", b.radius),
            ("blast.force", b.force),
            ("blast.player_damage", b.player_damage),
            ("blast.splash_damage", b.splash_damage),
            ("muzzle_flash.intensity", f.intensity),
            ("muzzle_flash.radius", f.radius),
            ("muzzle_flash.lifetime", f.lifetime),
        ];
        for (key, v) in non_negative {
            if !v.is_finite() || v < 0.0 {
                return Err(format!("weapon '{id}': {key} must be a number >= 0, got {v}"));
            }
        }
        // Negative gravity is allowed: a projectile that rises.
        if !p.gravity_scale.is_finite() {
            return Err(format!(
                "weapon '{id}': projectile.gravity_scale must be a finite number, got {}",
                p.gravity_scale
            ));
        }
        let at_most = [
            ("spread_deg", self.spread_deg, 90.0),
            ("recoil.pitch_kick_deg", r.pitch_kick_deg, 90.0),
            ("recoil.yaw_jitter_deg", r.yaw_jitter_deg, 180.0),
            ("projectile.restitution", p.restitution, 1.0),
        ];
        for (key, v, max) in at_most {
            if v > max {
                return Err(format!("weapon '{id}': {key} must be at most {max}, got {v}"));
            }
        }
        if !p.restitution.is_finite() || p.restitution < 0.0 {
            return Err(format!(
                "weapon '{id}': projectile.restitution must be in 0..=1, got {}",
                p.restitution
            ));
        }
        for (key, rgb) in [("projectile.color", p.color), ("muzzle_flash.color", f.color)] {
            if rgb.iter().any(|c| !c.is_finite() || !(0.0..=1.0).contains(c)) {
                return Err(format!(
                    "weapon '{id}': {key} must be linear RGB with each channel in 0..=1, got {rgb:?}"
                ));
            }
        }
        Ok(())
    }

    /// Parse and [validate](WeaponDef::validate) a weapon file. Unknown keys are errors.
    pub fn from_toml_str(text: &str) -> Result<WeaponDef, String> {
        let def: WeaponDef = toml::from_str(text).map_err(|e| e.to_string())?;
        def.validate()?;
        Ok(def)
    }

    /// The weapon as a complete TOML file (every key written).
    pub fn to_toml_string(&self) -> String {
        toml::to_string(self).unwrap_or_default()
    }

    /// Load every `*.toml` file in `dir`, in file-name order. The first file that does not
    /// parse or validate is an error naming it.
    pub fn load_dir(dir: &Path) -> Result<Vec<WeaponDef>, String> {
        let rd = std::fs::read_dir(dir)
            .map_err(|e| format!("cannot read weapon folder '{}': {e}", dir.display()))?;
        let mut paths: Vec<_> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
            .collect();
        paths.sort();
        paths
            .iter()
            .map(|p| {
                let text = std::fs::read_to_string(p)
                    .map_err(|e| format!("cannot read '{}': {e}", p.display()))?;
                WeaponDef::from_toml_str(&text).map_err(|e| format!("'{}': {e}", p.display()))
            })
            .collect()
    }
}

/// One weapon a player carries: its definition (a copy the game may change, for upgrades) and
/// its live state.
#[derive(Clone, Debug, PartialEq)]
pub struct CarriedWeapon {
    pub def: WeaponDef,
    /// Rounds in the magazine.
    pub rounds: u32,
    /// Rounds in reserve (unused when `def.infinite_reserve`).
    pub reserve: u32,
    /// Seconds until the next shot may fire.
    pub cooldown: f32,
    /// A reload is in progress.
    pub reloading: bool,
    /// Seconds left of the reload in progress.
    pub reload_timer: f32,
    /// Seconds accumulated towards the next regenerated round.
    pub regen_accum: f32,
    /// Shots left in the current burst.
    pub burst_left: u32,
}

impl CarriedWeapon {
    /// A weapon with a full magazine and its starting reserve.
    pub fn new(def: WeaponDef) -> Self {
        Self {
            rounds: def.magazine,
            reserve: def.reserve,
            def,
            cooldown: 0.0,
            reloading: false,
            reload_timer: 0.0,
            regen_accum: 0.0,
            burst_left: 0,
        }
    }

    /// Whether a reload would put anything in: the magazine is not full and there is reserve.
    pub fn can_reload(&self) -> bool {
        !self.reloading
            && self.rounds < self.def.magazine
            && (self.def.infinite_reserve || self.reserve > 0)
    }

    fn cancel_reload(&mut self) {
        self.reloading = false;
        self.reload_timer = 0.0;
        self.burst_left = 0;
    }
}

/// The values last written to the legacy ammo fields of [`CharacterController`], to tell which
/// of them a game has changed since.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct AmmoMirror {
    ammo: u32,
    max_ammo: u32,
    fire_cooldown: f32,
    regen_accum: f32,
}

impl CharacterController {
    /// The equipped weapon, if the player carries any.
    pub fn equipped_weapon(&self) -> Option<&CarriedWeapon> {
        self.weapons.get(self.equipped)
    }

    /// The equipped weapon, for changing its state or definition.
    pub fn equipped_weapon_mut(&mut self) -> Option<&mut CarriedWeapon> {
        self.sync_ammo_in();
        self.weapons.get_mut(self.equipped)
    }

    /// Index in `weapons` of the weapon with this id.
    pub fn weapon_index(&self, id: &str) -> Option<usize> {
        self.weapons.iter().position(|w| w.def.id == id)
    }

    /// Add a weapon to the loadout with a full magazine and its starting reserve, and return its
    /// index. A weapon with the same id already carried is refilled instead. It is equipped only
    /// when the player had no weapon equipped.
    pub fn give_weapon(&mut self, def: WeaponDef) -> usize {
        self.sync_ammo_in();
        let unarmed = self.equipped >= self.weapons.len();
        let idx = match self.weapon_index(&def.id) {
            Some(i) => {
                let w = &mut self.weapons[i];
                w.cancel_reload();
                w.rounds = w.def.magazine;
                w.reserve = w.def.reserve;
                i
            }
            None => {
                self.weapons.push(CarriedWeapon::new(def));
                self.weapons.len() - 1
            }
        };
        if unarmed {
            self.equipped = idx;
            let id = self.weapons[idx].def.id.clone();
            self.weapon_events
                .push(GameEvent::WeaponEquipped { weapon_id: id });
        }
        self.sync_ammo_out();
        idx
    }

    /// Rounds in the magazine and magazine size of the equipped weapon, as the HUD shows them:
    /// a value a game wrote to `ammo` / `max_ammo` since the last refresh wins.
    pub(crate) fn hud_ammo(&self) -> (u32, u32) {
        let m = self.ammo_mirror;
        let (rounds, magazine) = self
            .equipped_weapon()
            .map_or((0, 0), |w| (w.rounds, w.def.magazine));
        (
            if self.ammo != m.ammo { self.ammo } else { rounds },
            if self.max_ammo != m.max_ammo {
                self.max_ammo
            } else {
                magazine
            },
        )
    }

    /// Remove the weapon at `index` from the loadout. The equipped weapon stays equipped if it is
    /// another one; if it was this one, the first weapon left is equipped.
    pub fn remove_weapon(&mut self, index: usize) -> Option<CarriedWeapon> {
        if index >= self.weapons.len() {
            return None;
        }
        self.sync_ammo_in();
        let was_equipped = index == self.equipped;
        let w = self.weapons.remove(index);
        if was_equipped {
            self.equipped = 0;
            if let Some(id) = self.weapons.first().map(|w| w.def.id.clone()) {
                self.weapon_events
                    .push(GameEvent::WeaponEquipped { weapon_id: id });
            }
        } else if index < self.equipped {
            self.equipped -= 1;
        }
        self.sync_ammo_out();
        Some(w)
    }

    /// Equip the weapon at `index`. Cancels a reload of the weapon put away and reports
    /// [`GameEvent::WeaponEquipped`] in the next step. `false` if there is no such weapon.
    pub fn equip_weapon(&mut self, index: usize) -> bool {
        if index >= self.weapons.len() {
            return false;
        }
        if index == self.equipped {
            return true;
        }
        self.sync_ammo_in();
        if let Some(old) = self.weapons.get_mut(self.equipped) {
            old.cancel_reload();
        }
        self.equipped = index;
        let id = self.weapons[index].def.id.clone();
        self.weapon_events
            .push(GameEvent::WeaponEquipped { weapon_id: id });
        self.sync_ammo_out();
        true
    }

    /// Equip the weapon with this id. `false` if it is not carried.
    pub fn equip_weapon_by_id(&mut self, id: &str) -> bool {
        self.weapon_index(id).is_some_and(|i| self.equip_weapon(i))
    }

    /// Start reloading the equipped weapon. `false` if it is already reloading, full, or has no
    /// reserve. [`GameEvent::WeaponReloadStarted`] is reported in the next step.
    pub fn reload_weapon(&mut self) -> bool {
        self.sync_ammo_in();
        let started = self.start_reload();
        self.sync_ammo_out();
        started
    }

    /// Fill every carried weapon's magazine and reset its reserve to the starting amount.
    pub fn refill_weapons(&mut self) {
        self.sync_ammo_in();
        for w in &mut self.weapons {
            w.cancel_reload();
            w.rounds = w.def.magazine;
            w.reserve = w.def.reserve;
        }
        self.sync_ammo_out();
    }

    fn start_reload(&mut self) -> bool {
        let Some(w) = self.weapons.get_mut(self.equipped) else {
            return false;
        };
        if !w.can_reload() {
            return false;
        }
        w.reloading = true;
        w.reload_timer = w.def.reload_secs.max(0.0);
        w.burst_left = 0;
        let (id, sfx) = (w.def.id.clone(), w.def.sounds.reload_start.clone());
        self.weapon_events
            .push(GameEvent::WeaponReloadStarted { weapon_id: id });
        if !sfx.is_empty() {
            self.weapon_sfx.push(sfx);
        }
        if self.weapons[self.equipped].reload_timer <= 0.0 {
            self.finish_reload();
        }
        true
    }

    fn finish_reload(&mut self) {
        let Some(w) = self.weapons.get_mut(self.equipped) else {
            return;
        };
        let missing = w.def.magazine.saturating_sub(w.rounds);
        let taken = if w.def.infinite_reserve {
            missing
        } else {
            missing.min(w.reserve)
        };
        if !w.def.infinite_reserve {
            w.reserve -= taken;
        }
        w.rounds += taken;
        w.reloading = false;
        w.reload_timer = 0.0;
        let (id, sfx) = (w.def.id.clone(), w.def.sounds.reload_end.clone());
        self.weapon_events
            .push(GameEvent::WeaponReloadFinished { weapon_id: id });
        if !sfx.is_empty() {
            self.weapon_sfx.push(sfx);
        }
    }

    /// Apply writes a game made to `ammo`, `max_ammo`, `fire_cooldown` or `ammo_regen_accum`
    /// since they were last refreshed to the equipped weapon.
    pub(crate) fn sync_ammo_in(&mut self) {
        let m = self.ammo_mirror;
        let (ammo, max_ammo, cd, regen) = (
            self.ammo,
            self.max_ammo,
            self.fire_cooldown,
            self.ammo_regen_accum,
        );
        let Some(w) = self.weapons.get_mut(self.equipped) else {
            return;
        };
        if ammo != m.ammo {
            w.rounds = ammo;
        }
        if max_ammo != m.max_ammo {
            w.def.magazine = max_ammo;
        }
        if cd.to_bits() != m.fire_cooldown.to_bits() {
            w.cooldown = cd;
        }
        if regen.to_bits() != m.regen_accum.to_bits() {
            w.regen_accum = regen;
        }
    }

    /// Refresh the legacy ammo fields from the equipped weapon (all zero without one).
    pub(crate) fn sync_ammo_out(&mut self) {
        let (ammo, max_ammo, cd, regen) = match self.weapons.get(self.equipped) {
            Some(w) => (w.rounds, w.def.magazine, w.cooldown, w.regen_accum),
            None => (0, 0, 0.0, 0.0),
        };
        self.ammo = ammo;
        self.max_ammo = max_ammo;
        self.fire_cooldown = cd;
        self.ammo_regen_accum = regen;
        self.ammo_mirror = AmmoMirror {
            ammo,
            max_ammo,
            fire_cooldown: cd,
            regen_accum: regen,
        };
    }

    /// Advance every carried weapon's timers by `dt`: cooldowns, regeneration, the equipped
    /// weapon's reload, and recoil recovery. Called at the start of [`GameSession::step`].
    pub fn tick_weapons(&mut self, dt: f32) {
        self.sync_ammo_in();
        for w in &mut self.weapons {
            w.cooldown = (w.cooldown - dt).max(0.0);
            if w.def.regen_secs > 0.0 && w.rounds < w.def.magazine {
                w.regen_accum += dt;
                if w.regen_accum >= w.def.regen_secs {
                    w.regen_accum = 0.0;
                    w.rounds += 1;
                }
            }
        }
        if let Some(w) = self.weapons.get_mut(self.equipped)
            && w.reloading
        {
            w.reload_timer -= dt;
            if w.reload_timer <= 0.0 {
                self.finish_reload();
            }
        }
        if self.recoil_pitch > 0.0 {
            let back = (self.recoil_recovery * dt).min(self.recoil_pitch);
            if back > 0.0 {
                let (lo, hi) = self.pitch_limits();
                self.pitch = (self.pitch - back).clamp(lo, hi);
                self.recoil_pitch -= back;
            }
        }
        self.sync_ammo_out();
    }
}

impl GameSession {
    /// Give the player a weapon (see [`CharacterController::give_weapon`]); returns its index.
    pub fn give_weapon(&mut self, def: WeaponDef) -> usize {
        self.player.give_weapon(def)
    }

    /// Equip the player's weapon at `index` (see [`CharacterController::equip_weapon`]).
    pub fn equip_weapon(&mut self, index: usize) -> bool {
        self.player.equip_weapon(index)
    }

    /// Equip the player's weapon with this id.
    pub fn equip_weapon_by_id(&mut self, id: &str) -> bool {
        self.player.equip_weapon_by_id(id)
    }

    /// Start reloading the player's equipped weapon.
    pub fn reload_weapon(&mut self) -> bool {
        self.player.reload_weapon()
    }

    /// Fill all the player's magazines and reserves.
    pub fn refill_weapons(&mut self) {
        self.player.refill_weapons()
    }

    /// The firing part of [`GameSession::step`]: reload on `input.reload`, pull the equipped
    /// weapon's trigger, spawn the shot, and report everything the player's weapons did since
    /// the last step.
    pub(crate) fn step_player_weapon(&mut self, input: &PlayerInput, events: &mut Vec<GameEvent>) {
        self.player.sync_ammo_in();
        if input.reload {
            self.player.start_reload();
        }
        if let Some(w) = self.player.weapons.get_mut(self.player.equipped) {
            let press = input.fire;
            let wants = match w.def.fire_mode {
                FireMode::SemiAuto => press,
                FireMode::FullAuto => press || input.fire_held,
                FireMode::Burst => {
                    if press && w.burst_left == 0 && w.cooldown <= 0.0 && !w.reloading {
                        w.burst_left = w.def.burst_count.max(1);
                    }
                    w.burst_left > 0
                }
            };
            if wants && w.cooldown <= 0.0 && w.rounds > 0 && !w.reloading {
                w.cooldown = w.def.fire_interval;
                w.rounds -= 1;
                w.burst_left = if w.rounds == 0 {
                    0
                } else {
                    w.burst_left.saturating_sub(1)
                };
                let def = w.def.clone();
                let empty = w.rounds == 0;
                self.fire_weapon_shot(&def);
                if empty && def.auto_reload {
                    self.player.start_reload();
                }
            } else if press && w.rounds == 0 && w.cooldown <= 0.0 && !w.reloading {
                w.burst_left = 0;
                let (id, sfx) = (w.def.id.clone(), w.def.sounds.dry_fire.clone());
                let auto_reload = w.def.auto_reload;
                self.player
                    .weapon_events
                    .push(GameEvent::WeaponDryFired { weapon_id: id });
                if !sfx.is_empty() {
                    self.player.weapon_sfx.push(sfx);
                }
                if auto_reload {
                    self.player.start_reload();
                }
            }
        }
        events.append(&mut self.player.weapon_events);
        self.queued_sfx.append(&mut self.player.weapon_sfx);
        self.player.sync_ammo_out();
    }

    /// Spawn one shot of `def` from the muzzle by the player's eye toward the aim
    /// ([`GameSession::aim_camera`]: the crosshair's target in third person; the bolt flies 0.06
    /// below the eye-to-target line, as in first person): projectiles, muzzle flash, recoil, and
    /// the shot events and sound (queued on the player).
    fn fire_weapon_shot(&mut self, def: &WeaponDef) {
        let cam = self.acting_aim_camera();
        let (fwd3, right, up) = cam.basis();
        let spawn_p = [
            (cam.pos[0] + fwd3[0] * 0.18).clamp(0.02, 0.98),
            (cam.pos[1] + fwd3[1] * 0.18).clamp(0.02, 0.98),
            cam.pos[2] - 0.06 + fwd3[2] * 0.18,
        ];
        let pr = &def.projectile;
        let pellets = def.pellets.max(1);
        let spread = def.spread_deg.to_radians();
        for _ in 0..pellets {
            let dir = if spread > 0.0 {
                // Uniform over the cone's cross-section.
                let a = spread * self.rng.f32().sqrt();
                let th = self.rng.range_f32(0.0, std::f32::consts::TAU);
                let (sa, ca) = a.sin_cos();
                let (st, ct) = th.sin_cos();
                [
                    fwd3[0] * ca + (right[0] * ct + up[0] * st) * sa,
                    fwd3[1] * ca + (right[1] * ct + up[1] * st) * sa,
                    fwd3[2] * ca + (right[2] * ct + up[2] * st) * sa,
                ]
            } else {
                fwd3
            };
            self.physics.spawn_projectile(Projectile {
                id: 0,
                owner_id: self.acting_owner_id(),
                pose: Pose::new(cam.cell, spawn_p[0], spawn_p[1], cam.yaw),
                z: spawn_p[2],
                vel: [dir[0] * pr.speed, dir[1] * pr.speed, dir[2] * pr.speed],
                radius: pr.radius,
                gravity_scale: pr.gravity_scale,
                damage: pr.damage,
                bounces_left: pr.bounces,
                restitution: pr.restitution,
                explosion_radius: def.blast.radius,
                explosion_force: def.blast.force,
                explosion_damage: def.blast.player_damage,
                explosion_splash_damage: def.blast.splash_damage,
                lifetime: pr.lifetime,
                color: pr.color,
                tag: pr.tag.clone(),
            });
        }
        let flash = &def.muzzle_flash;
        if flash.intensity > 0.0 && flash.lifetime > 0.0 {
            self.transient_lights.push(TransientLight {
                cell: cam.cell,
                pos: spawn_p,
                color: flash.color,
                intensity: flash.intensity,
                radius: flash.radius,
                age: 0.0,
                lifetime: flash.lifetime,
            });
        }
        let rec = &def.recoil;
        if rec.pitch_kick_deg > 0.0 {
            let before = self.player.pitch;
            let (lo, hi) = self.player.pitch_limits();
            self.player.pitch = (before + rec.pitch_kick_deg.to_radians()).clamp(lo, hi);
            self.player.recoil_pitch += (self.player.pitch - before).max(0.0);
            // All unrecovered kick now returns at this weapon's rate, even after a switch.
            self.player.recoil_recovery = rec.recovery_deg_per_sec.to_radians();
        }
        if rec.yaw_jitter_deg > 0.0 {
            let j = rec.yaw_jitter_deg.to_radians();
            self.player.pose.yaw += self.rng.range_f32(-j, j);
        }
        if !def.sounds.fire.is_empty() {
            self.player.weapon_sfx.push(def.sounds.fire.clone());
        }
        self.player.weapon_events.push(GameEvent::PlayerFired);
        self.player.weapon_events.push(GameEvent::WeaponFired {
            weapon_id: def.id.clone(),
            pellets,
            cell: cam.cell,
            pos: spawn_p,
            dir: fwd3,
        });
    }
}
