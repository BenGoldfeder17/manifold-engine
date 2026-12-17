//! Camera optics, billboard sprites, spatialized portal audio cues, HUD state, and post-processing profiles.

use crate::topo::{pass_sight, unfold_all};
use crate::world::{CellId, Pose, World};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Camera state inside a specific manifold cell chart.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub cell: CellId,
    pub pos: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub mirror: bool,
    pub fov_y: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            cell: 0,
            pos: [0.5, 0.5, crate::consts::EYE],
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            mirror: false,
            fov_y: 62.0_f32.to_radians(),
        }
    }
}

impl Camera {
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let fwd = [cy * cp, sy * cp, sp];
        let r0 = [sy, -cy, 0.0];
        let u0 = cross(r0, fwd);
        let side = if self.mirror { -1.0 } else { 1.0 };
        let r0 = [r0[0] * side, r0[1] * side, 0.0];
        let (sr, cr) = self.roll.sin_cos();
        let right = [r0[0] * cr + u0[0] * sr, r0[1] * cr + u0[1] * sr, r0[2] * cr + u0[2] * sr];
        let up = [u0[0] * cr - r0[0] * sr, u0[1] * cr - r0[1] * sr, u0[2] * cr - r0[2] * sr];
        (fwd, right, up)
    }

    pub fn ray(&self, x: f32, y: f32, aspect: f32) -> [f32; 3] {
        let (f, r, u) = self.basis();
        let t = (self.fov_y * 0.5).tan();
        let d = [
            f[0] + (r[0] * x * aspect + u[0] * y) * t,
            f[1] + (r[1] * x * aspect + u[1] * y) * t,
            f[2] + (r[2] * x * aspect + u[2] * y) * t,
        ];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        [d[0] / l, d[1] / l, d[2] / l]
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub mod sprite_kind {
    pub const PLAYER_BODY: u8 = 0;
    pub const STALKER_ENTITY: u8 = 1;
    pub const HOLOGRAM_BEACON: u8 = 2;
    pub const SECURITY_GUARD: u8 = 3;
    pub const FLOATING_WISP: u8 = 4;
    pub const TORCH_FLAME: u8 = 5;
    pub const VFX_SPARK: u8 = 6;
    pub const VFX_FIREBALL: u8 = 7;
    pub const VFX_SMOKE: u8 = 8;
    pub const VFX_PORTAL_RING: u8 = 9;
    pub const NPC_FRIENDLY_BADGE: u8 = 10;
    pub const NPC_QUEST_STAR: u8 = 11;
    pub const VFX_HEAL_RING: u8 = 12;
    pub const VFX_ELECTRIC_ARC: u8 = 13;
    pub const VFX_WATER_SPLASH: u8 = 14;
    pub const VFX_DUST_PUFF: u8 = 15;
    pub const VFX_GRAPPLE_NODE: u8 = 16;
    pub const VFX_FROST_SHARD: u8 = 17;
    /// Built-in kinds; kinds added from data (`assets/sprites/*.png` or
    /// `AssetRegistry::add_sprite_kind`) take the ids from `COUNT` up.
    pub const COUNT: u8 = 18;
    /// Most sprite kinds, built-in and added (ids are `u8`).
    pub const MAX_KINDS: usize = 256;

    pub const ALL_NAMES: [(&str, u8); 18] = [
        ("player_body", PLAYER_BODY),
        ("stalker_entity", STALKER_ENTITY),
        ("hologram_beacon", HOLOGRAM_BEACON),
        ("security_guard", SECURITY_GUARD),
        ("floating_wisp", FLOATING_WISP),
        ("torch_flame", TORCH_FLAME),
        ("vfx_spark", VFX_SPARK),
        ("vfx_fireball", VFX_FIREBALL),
        ("vfx_smoke", VFX_SMOKE),
        ("vfx_portal_ring", VFX_PORTAL_RING),
        ("npc_friendly_badge", NPC_FRIENDLY_BADGE),
        ("npc_quest_star", NPC_QUEST_STAR),
        ("vfx_heal_ring", VFX_HEAL_RING),
        ("vfx_electric_arc", VFX_ELECTRIC_ARC),
        ("vfx_water_splash", VFX_WATER_SPLASH),
        ("vfx_dust_puff", VFX_DUST_PUFF),
        ("vfx_grapple_node", VFX_GRAPPLE_NODE),
        ("vfx_frost_shard", VFX_FROST_SHARD),
    ];

    /// Built-in kind by its snake_case name (`"vfx_spark"`); see `AssetRegistry::sprite_kind_id`
    /// for kinds added from data.
    pub fn from_name(name: &str) -> Option<u8> {
        let lower = name.trim().to_ascii_lowercase();
        ALL_NAMES.iter().find(|(n, _)| *n == lower).map(|&(_, id)| id)
    }
}

/// Size of one frame in the sprite atlas (pixels). Each kind has 4 frames (columns) x 3 facings
/// (rows: front, side, back); see `manifold_assets::sprite_atlas_with` for the layout.
pub const SPRITE_TILE_W: u32 = 64;
pub const SPRITE_TILE_H: u32 = 96;

/// Most billboard sprites drawn in one frame. The renderer keeps the first `MAX_SPRITES` of
/// the frame's list (and reports the rest as dropped), uploads them sorted by cell, and a ray
/// visiting a cell binary-searches that cell's run, so the cost of a cell does not depend on
/// the total. The G-buffer stores 16 bits of sprite index (8 in `index`, 8 in `extra`).
pub const MAX_SPRITES: usize = 1024;
pub const MAX_PLAYERS: usize = 4;
pub const NO_OWNER: u8 = 255;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpriteInst {
    pub cell: CellId,
    pub pos: [f32; 3],
    pub half_width: f32,
    pub height: f32,
    pub kind: u8,
    pub frame: u8,
    pub owner: u8,
    pub yaw: f32,
    pub glow: f32,
    pub alpha: f32,
    pub near_skip: f32,
    /// Colour multiplied into the sprite's atlas texels before shading, so it tints both the
    /// albedo and the glow (`0..1` per channel, sRGB like the atlas; stored as 8 bits per
    /// channel). White (the default) leaves the sprite exactly as drawn in the atlas.
    pub tint: [f32; 3],
}

impl Default for SpriteInst {
    fn default() -> Self {
        Self {
            cell: 0,
            pos: [0.5, 0.5, 0.0],
            half_width: 0.2,
            height: 0.4,
            kind: 0,
            frame: 0,
            owner: NO_OWNER,
            yaw: 0.0,
            glow: 0.0,
            alpha: 1.0,
            near_skip: 0.05,
            tint: [1.0; 3],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSprite {
    pub pos: [f32; 4],
    pub shape: [f32; 4],
    /// `x` = cell, `y` = kind (bits 0..7) | owner (8..15), `z` = frame (0..7) | tint RGB8
    /// (8..31, red lowest), `w` = near-skip distance (`f32` bits).
    pub ids: [u32; 4],
}

/// Pack a `0..1` tint into 24 bits (red in the lowest byte).
fn pack_tint(t: [f32; 3]) -> u32 {
    let q = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u32;
    q(t[0]) | (q(t[1]) << 8) | (q(t[2]) << 16)
}

impl From<&SpriteInst> for GpuSprite {
    fn from(s: &SpriteInst) -> Self {
        Self {
            pos: [s.pos[0], s.pos[1], s.pos[2], s.height],
            shape: [s.half_width, s.yaw, s.glow, s.alpha],
            ids: [
                s.cell,
                (s.kind as u32) | ((s.owner as u32) << 8),
                (s.frame as u32) | (pack_tint(s.tint) << 8),
                s.near_skip.to_bits(),
            ],
        }
    }
}

/// Most placed decals drawn at once ([`PlacedDecal`]); the renderer drops the rest.
pub const MAX_PLACED_DECALS: usize = 4096;
/// Most placed decals drawn in one cell (all its surfaces together); the renderer keeps the first
/// ones in list order and `GameSession::place_decal` removes a full cell's oldest decal.
pub const MAX_DECALS_PER_CELL: usize = 32;

/// The surface of a cell a [`PlacedDecal`] is stamped on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecalSurface {
    Floor,
    Ceiling,
    /// The wall slab on edge `0..4` (East, North, West, South), facing into the cell.
    Wall(u8),
}

impl DecalSurface {
    /// Code the shaders compare with: floor 0, ceiling 1, wall `e` is `2 + e`.
    pub fn code(self) -> u32 {
        match self {
            Self::Floor => 0,
            Self::Ceiling => 1,
            Self::Wall(e) => 2 + (e as u32 & 3),
        }
    }
}

/// A decal placed on a floor, ceiling or wall of a cell, in addition to the cell's own floor
/// decal (`Cell::decal`): bullet holes, blood, scorch marks. Upload a list of them with
/// `Renderer::upload_placed_decals`; `GameSession::place_decal` and `stamp_decal_at_hit` keep one.
///
/// `pos` is the decal's centre in the surface's coordinates, the ones the lighting pass shades
/// with: on the floor and ceiling the cell's `(x, y)`; on wall `e`, `(along, height)` where
/// `along` is `topo::edge_coords(e, p).1` (0..1, counter-clockwise seen from above) and `height`
/// is above the floor at that point. The image is drawn upright (its top toward `+y` on floors
/// and ceilings, up on walls) and unmirrored as seen from inside the cell, turned
/// counter-clockwise (as seen) by `rotation` radians; `size` is its width and height in cells.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedDecal {
    pub cell: CellId,
    pub surface: DecalSurface,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
    /// Decal id: built-in (`consts::decal::*`) or added from data (`AssetRegistry::add_decal`).
    pub decal: u8,
    /// Colour multiplied into the image (`0..1`, sRGB like the atlas) and opacity (`w`).
    pub tint: [f32; 4],
}

impl Default for PlacedDecal {
    fn default() -> Self {
        Self {
            cell: 0,
            surface: DecalSurface::Floor,
            pos: [0.5, 0.5],
            size: [0.25, 0.25],
            rotation: 0.0,
            decal: crate::consts::decal::SCORCH_MARK,
            tint: [1.0; 4],
        }
    }
}

/// The decal surface and surface coordinates (see [`PlacedDecal::pos`]) of a point `pos` with
/// surface normal `normal`, both in `cell`'s chart, such as a ray or projectile hit. `None` when
/// the point is not on the cell's floor, ceiling or one of its wall slabs (a prop, a pillar, a
/// mesh, mid-air, an open edge).
pub fn decal_surface_at(
    world: &World,
    cell: CellId,
    pos: [f32; 3],
    normal: [f32; 3],
) -> Option<(DecalSurface, [f32; 2])> {
    if cell as usize >= world.len() {
        return None;
    }
    let c = world.cell(cell);
    let (x, y) = (pos[0], pos[1]);
    const TOL: f32 = 0.02;
    if normal[2] > 0.5 {
        return ((pos[2] - c.floor.at(x, y)).abs() < TOL).then_some((DecalSurface::Floor, [x, y]));
    }
    if normal[2] < -0.5 {
        return ((pos[2] - c.ceil.at(x, y)).abs() < TOL).then_some((DecalSurface::Ceiling, [x, y]));
    }
    // The wall whose inward normal (`-EDGE_N`) the hit normal follows most.
    let e = (0..4u8).max_by(|&a, &b| {
        let f =
            |e: u8| -(crate::topo::EDGE_N[e as usize][0] * normal[0] + crate::topo::EDGE_N[e as usize][1] * normal[1]);
        f(a).total_cmp(&f(b))
    })?;
    if c.edges[e as usize].kind == crate::world::EdgeKind::Open {
        return None;
    }
    let (depth, along) = crate::topo::edge_coords(e, [x, y]);
    (-TOL..=crate::consts::WALL_T + TOL)
        .contains(&depth)
        .then_some((DecalSurface::Wall(e), [along.clamp(0.0, 1.0), (pos[2] - c.floor.at(x, y)).max(0.0)]))
}

/// Built-in & asset-driven sound cue categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SoundKind {
    Footstep(u8),
    LightClick,
    LightBuzz,
    ImpactKnock,
    AgentStep,
    AgentAlert,
    Breath,
    GlitchPulse,
    StaticBurst,
    MarkerDrop,
    ObjectiveComplete,
    AmbientWhisper,
    SwitchToggle,
    InteractChime,
    AssetClip(u16),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundAt {
    pub kind: SoundKind,
    pub cell: CellId,
    pub pos: [f32; 2],
    pub gain: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundCue {
    pub kind: SoundKind,
    pub pan: f32,
    pub distance: f32,
    pub gain: f32,
}

/// Resolve a world-space sound emission across Euclidean or Non-Euclidean portals into stereo listener space.
pub fn hear(world: &World, listener: &Pose, at: &SoundAt, max_steps: u32) -> Option<SoundCue> {
    if at.cell == listener.cell {
        return Some(cue_from(listener, at.pos, at));
    }
    let mut best: Option<SoundCue> = None;
    let fwd = unfold_all(world, listener.cell, max_steps, 4096, pass_sight);
    for u in fwd.iter().filter(|u| u.cell == at.cell) {
        let cue = cue_from(listener, u.to_root.point(at.pos), at);
        if best.is_none_or(|b| cue.distance < b.distance) {
            best = Some(cue);
        }
    }
    let rev = unfold_all(world, at.cell, max_steps, 4096, pass_sight);
    for u in rev.iter().filter(|u| u.cell == listener.cell) {
        let cue = cue_from(listener, u.to_root.inverse().point(at.pos), at);
        if best.is_none_or(|b| cue.distance < b.distance) {
            best = Some(cue);
        }
    }
    best
}

/// Cells each flood of [`hear_within`] may unfold. A 64-cell range in a fully open world holds
/// about 12,900 cells; beyond the cap the farthest squares are left out.
const HEAR_WITHIN_MAX_CELLS: usize = 16384;

/// `hear` bounded by straight-line distance `max_dist` (cells) instead of portal steps: the
/// nearest image of the sound within `max_dist` of the listener, searched from both ends as
/// `hear` does. `None` beyond `max_dist` or without a sight path.
///
/// Distance is measured in the listener's unfolded chart, so in an open area the range is a
/// circle, not a diamond of cell crossings. A sound in the listener's own cell is measured
/// directly (as in `hear`) and is not heard when farther than `max_dist`. A non-finite or
/// negative `max_dist` hears nothing.
///
/// Each flood expands cells nearest first and stops at the nearest image found, so the cost
/// grows with the sound's distance (about `pi * d^2` cells for a sound `d` cells away in the
/// open), not with `max_dist`; a sound that is not heard costs the whole area within `max_dist`.
/// Where a cell appears more than once (portals, wrap-around), an appearance nearer than the one
/// found is looked for only through squares nearer than the one found, so the appearance used
/// can be farther than the nearest one, which `hear` can pick.
pub fn hear_within(world: &World, listener: &Pose, at: &SoundAt, max_dist: f32) -> Option<SoundCue> {
    hear_within_counted(world, listener, at, max_dist).0
}

/// [`hear_within`] plus the number of cells its floods expanded.
fn hear_within_counted(world: &World, listener: &Pose, at: &SoundAt, max_dist: f32) -> (Option<SoundCue>, usize) {
    if !max_dist.is_finite() || max_dist < 0.0 {
        return (None, 0);
    }
    if at.cell == listener.cell {
        let cue = cue_from(listener, at.pos, at);
        return ((cue.distance <= max_dist).then_some(cue), 0);
    }
    let from = [listener.x, listener.y];
    let (fwd, fwd_expanded) = nearest_image(world, listener.cell, from, at.cell, at.pos, max_dist);
    let mut best = fwd.map(|(_, x)| cue_from(listener, x.point(at.pos), at));
    // The reverse flood only has to beat the image already found.
    let reach = fwd.map_or(max_dist, |(d, _)| d);
    let (rev, rev_expanded) = nearest_image(world, at.cell, at.pos, listener.cell, from, reach);
    if let Some((_, x)) = rev {
        let cue = cue_from(listener, x.inverse().point(at.pos), at);
        if cue.distance <= max_dist && best.is_none_or(|b| cue.distance < b.distance) {
            best = Some(cue);
        }
    }
    (best, fwd_expanded + rev_expanded)
}

/// Best-first flood from `root` through sight-passable edges for the nearest appearance of
/// `target`: the transform placing `target` in `root`'s chart whose image of `target_pos` is
/// nearest `from` and within `max_dist`, with that distance; plus the number of cells expanded.
///
/// Cells are expanded nearest square first (distance from `from` to the cell's square in
/// `root`'s chart), and the search stops once the nearest unexpanded square is no nearer than
/// the best image found, so its cost grows with the distance of the sound, not with `max_dist`.
/// Until an image is found it covers every square within `max_dist` reachable through squares
/// within `max_dist`, as [`crate::topo::unfold_within`] does, so in a world where each cell has
/// one appearance the answer is the same as a full flood. At most [`HEAR_WITHIN_MAX_CELLS`]
/// cells are listed; the farthest squares are the ones left out.
fn nearest_image(
    world: &World,
    root: CellId,
    from: [f32; 2],
    target: CellId,
    target_pos: [f32; 2],
    max_dist: f32,
) -> (Option<(f32, crate::topo::Xf)>, usize) {
    use crate::topo::{Xf, image_key, square_distance, xf_of};
    use std::cmp::Reverse;
    if (root as usize) >= world.len() || !from[0].is_finite() || !from[1].is_finite() || max_dist.is_nan() {
        return (None, 0);
    }
    let image_dist = |x: &Xf| {
        let p = x.point(target_pos);
        ((p[0] - from[0]).powi(2) + (p[1] - from[1]).powi(2)).sqrt()
    };
    let mut best: Option<(f32, Xf)> = None;
    let consider = |best: &mut Option<(f32, Xf)>, cell: CellId, x: &Xf| {
        if cell == target {
            let d = image_dist(x);
            if d <= max_dist && best.is_none_or(|(b, _)| d < b) {
                *best = Some((d, *x));
            }
        }
    };
    let root_dist = square_distance(&Xf::IDENTITY, from);
    if root_dist > max_dist {
        return (None, 0);
    }
    consider(&mut best, root, &Xf::IDENTITY);
    // Square distances are finite and non-negative, so their bit patterns order like the values;
    // the push index breaks ties, so the order is deterministic.
    let mut nodes = vec![(root, Xf::IDENTITY)];
    let mut heap = std::collections::BinaryHeap::new();
    heap.push(Reverse((root_dist.to_bits(), 0u32)));
    let mut seen = std::collections::HashSet::new();
    seen.insert(image_key(root, &Xf::IDENTITY));
    let mut expanded = 0;
    'flood: while let Some(Reverse((dist_bits, i))) = heap.pop() {
        if best.is_some_and(|(b, _)| f32::from_bits(dist_bits) >= b) {
            break;
        }
        expanded += 1;
        let (cell, to_root) = nodes[i as usize];
        for e in 0..4u8 {
            let edge = &world.cell(cell).edges[e as usize];
            if !pass_sight(edge) {
                continue;
            }
            let next = xf_of(e, edge).inverse().then(&to_root);
            let d = square_distance(&next, from);
            if d > max_dist || !seen.insert(image_key(edge.to, &next)) {
                continue;
            }
            consider(&mut best, edge.to, &next);
            if nodes.len() >= HEAR_WITHIN_MAX_CELLS {
                break 'flood;
            }
            heap.push(Reverse((d.to_bits(), nodes.len() as u32)));
            nodes.push((edge.to, next));
        }
    }
    (best, expanded)
}

#[cfg(test)]
mod hear_within_cost {
    use super::*;

    /// The work of `hear_within` grows with how far the sound is, not with `max_dist` (#74).
    #[test]
    fn a_near_sound_expands_only_the_cells_around_it() {
        let mut b = crate::builder::WorldBuilder::new();
        let p = b.grid(80, 80);
        let w = b.finish(crate::world::LevelMeta::default());
        let listener = Pose::new(p.at(40, 40), 0.5, 0.5, 0.0);
        let at = SoundAt { kind: SoundKind::ImpactKnock, cell: p.at(45, 40), pos: [0.5, 0.5], gain: 1.0 };
        let (cue, expanded) = hear_within_counted(&w, &listener, &at, 64.0);
        let cue = cue.expect("a sound 5 cells away is heard");
        assert!((cue.distance - 5.0).abs() < 1.0e-3, "distance {}", cue.distance);
        // Each of the two floods expands the squares nearer than the sound: about pi * 5.7^2.
        let per_flood = (std::f32::consts::PI * 7.0 * 7.0).ceil() as usize + 50;
        assert!(
            expanded <= 2 * per_flood,
            "{expanded} cells expanded for a sound 5 cells away, bound {}",
            2 * per_flood
        );
    }
}

fn cue_from(listener: &Pose, p: [f32; 2], at: &SoundAt) -> SoundCue {
    let v = [p[0] - listener.x, p[1] - listener.y];
    let distance = (v[0] * v[0] + v[1] * v[1]).sqrt();
    let (s, c) = listener.yaw.sin_cos();
    let side = if listener.mirror { -1.0 } else { 1.0 };
    let right = [s * side, -c * side];
    let pan = if distance < 1.0e-4 { 0.0 } else { ((v[0] * right[0] + v[1] * right[1]) / distance).clamp(-1.0, 1.0) };
    SoundCue { kind: at.kind, pan, distance, gain: at.gain }
}

/// Selectable post-processing camera look profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostProfile {
    /// Crisp ACES filmic HDR + subtle bloom (default for modern Euclidean 3D games).
    #[default]
    CleanModern,
    /// Warm cinema grade, soft halation bloom, subtle film grain & vignette.
    CinematicFilmic,
    /// Found-footage VHS camcorder look (chroma bleed, tracking jitter, OSD under tape).
    RetroCamcorder,
    /// Punchy high-contrast sci-fi grade with cool highlights and subtle chromatic fringe.
    HighContrastSciFi,
}

/// Display transform applied after exposure (`PostEffectsState::tone_mapper`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneMapper {
    /// Narkowicz's per-channel ACES fit: the engine's look before tone mappers existed.
    #[default]
    AcesFitted,
    /// AgX (Sobotka), base look: neutral, highlights go to white without hue skew.
    Agx,
    /// AgX with the "punchy" look (power 1.35, saturation 1.4).
    AgxPunchy,
    /// Khronos PBR Neutral: keeps base colours of PBR materials, hue-preserving highlight roll-off.
    KhronosNeutral,
}

impl ToneMapper {
    pub const ALL: [ToneMapper; 4] = [Self::AcesFitted, Self::Agx, Self::AgxPunchy, Self::KhronosNeutral];

    /// Code read by `post.wgsl` (`TONE_ACES` ..): 0, 1, 2, 3 in the order above.
    pub fn as_u32(self) -> u32 {
        match self {
            Self::AcesFitted => 0,
            Self::Agx => 1,
            Self::AgxPunchy => 2,
            Self::KhronosNeutral => 3,
        }
    }
}

/// How bloom is made (`PostEffectsState::bloom_mode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BloomMode {
    /// Quarter-resolution blur of the pixels above a brightness knee, added on top
    /// (`bloom_intensity` = amount). The engine's look before bloom modes existed.
    #[default]
    Legacy,
    /// Physical shading only: every pixel scatters `bloom_intensity` (0..=1; 0.03-0.05 is lens-like)
    /// of its light into a long-tailed blur; total light is conserved. Falls back to `Legacy` in
    /// stylised mode.
    Physical,
}

/// Maximum number of mip levels in the physical bloom chain.
pub const PHYSICAL_BLOOM_LEVELS: u32 = 6;

/// Colour temperature at which white balance is the identity.
pub const WHITE_BALANCE_NEUTRAL_K: f32 = 6500.0;

const WHITE_BALANCE_IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn default_white_balance_k() -> f32 {
    WHITE_BALANCE_NEUTRAL_K
}

fn planckian_uv(t: f64) -> [f64; 2] {
    let t2 = t * t;
    let u = (0.860_117_757 + 1.541_182_54e-4 * t + 1.286_412_12e-7 * t2)
        / (1.0 + 8.424_202_35e-4 * t + 7.081_451_63e-7 * t2);
    let v = (0.317_398_726 + 4.228_062_45e-5 * t + 4.204_816_91e-8 * t2)
        / (1.0 - 2.897_418_16e-5 * t + 1.614_560_53e-7 * t2);
    [u, v]
}

const BRADFORD_CAT: [[f64; 3]; 3] = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];

fn uv_to_xy_f64(uv: [f64; 2]) -> [f64; 2] {
    let denom = 2.0 * uv[0] - 8.0 * uv[1] + 4.0;
    [3.0 * uv[0] / denom, 2.0 * uv[1] / denom]
}

fn source_xy_in_positive_cone_gamut(xy: [f64; 2]) -> bool {
    let [x, y] = xy;
    let z = 1.0 - x - y;
    if y <= 1.0e-6 || z < 0.005 {
        return false;
    }
    let cone = mat3_vec_f64(BRADFORD_CAT, [x / y, 1.0, z / y]);
    cone[0] >= 0.01 && cone[1] >= 0.01 && cone[2] >= 0.01
}

fn white_balance_source_xy_f64(temperature_k: f32, tint: f32) -> [f64; 2] {
    let t = if temperature_k.is_finite() { f64::from(temperature_k).clamp(1500.0, 15000.0) } else { 6500.0 };
    let k = if tint.is_finite() { f64::from(tint).clamp(-1.0, 1.0) } else { 0.0 };
    const UV_D65: [f64; 2] = [0.197_830, 0.312_220];
    let uv_t = planckian_uv(t);
    let uv_6500 = planckian_uv(6500.0);
    let base = [UV_D65[0] + (uv_t[0] - uv_6500[0]), UV_D65[1] + (uv_t[1] - uv_6500[1])];
    let uv_hi = planckian_uv(t + 1.0);
    let uv_lo = planckian_uv(t - 1.0);
    let du = uv_hi[0] - uv_lo[0];
    let dv = uv_hi[1] - uv_lo[1];
    let len = (du * du + dv * dv).sqrt();
    let mut step = [0.0, 0.0];
    if len > 0.0 {
        let mut n = [-dv / len, du / len];
        if n[1] < 0.0 {
            n = [-n[0], -n[1]];
        }
        step = [k * 0.02 * n[0], k * 0.02 * n[1]];
    }
    let full_xy = uv_to_xy_f64([base[0] + step[0], base[1] + step[1]]);
    if source_xy_in_positive_cone_gamut(full_xy) || (step[0] == 0.0 && step[1] == 0.0) {
        return full_xy;
    }
    // Clamp tint excursion smoothly onto the positive-Bradford-cone gamut boundary so
    // `white_balance_source_xy` and `white_balance_matrix` stay exact inverses without poles.
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let xy = uv_to_xy_f64([base[0] + mid * step[0], base[1] + mid * step[1]]);
        if source_xy_in_positive_cone_gamut(xy) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uv_to_xy_f64([base[0] + lo * step[0], base[1] + lo * step[1]])
}

fn mat3_mul_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn mat3_vec_f64(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_inv_f64(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    [
        [c00 / det, c10 / det, c20 / det],
        [c01 / det, c11 / det, c21 / det],
        [c02 / det, c12 / det, c22 / det],
    ]
}

/// Chromaticity (CIE 1931 xy) that [`white_balance_matrix`] maps to D65 white.
pub fn white_balance_source_xy(temperature_k: f32, tint: f32) -> [f32; 2] {
    let [x, y] = white_balance_source_xy_f64(temperature_k, tint);
    [x as f32, y as f32]
}

/// Row-major 3x3 for linear Rec.709 RGB (`rgb' = M * rgb`). Exactly the identity at (6500, 0) and
/// for non-finite input; never NaN.
pub fn white_balance_matrix(temperature_k: f32, tint: f32) -> [[f32; 3]; 3] {
    if !temperature_k.is_finite() || !tint.is_finite() || (temperature_k == WHITE_BALANCE_NEUTRAL_K && tint == 0.0) {
        return WHITE_BALANCE_IDENTITY;
    }
    let [x, y] = white_balance_source_xy_f64(temperature_k, tint);
    let xyz_s = [x / y, 1.0, (1.0 - x - y) / y];
    let xyz_d = [0.950_47, 1.0, 1.088_83];
    let cone_s = mat3_vec_f64(BRADFORD_CAT, xyz_s);
    let cone_d = mat3_vec_f64(BRADFORD_CAT, xyz_d);
    let diag = [
        [cone_d[0] / cone_s[0], 0.0, 0.0],
        [0.0, cone_d[1] / cone_s[1], 0.0],
        [0.0, 0.0, cone_d[2] / cone_s[2]],
    ];
    let cat = mat3_mul_f64(mat3_inv_f64(BRADFORD_CAT), mat3_mul_f64(diag, BRADFORD_CAT));
    const RGB_TO_XYZ: [[f64; 3]; 3] = [
        [0.412_456_4, 0.357_576_1, 0.180_437_5],
        [0.212_672_9, 0.715_152_2, 0.072_175_0],
        [0.019_333_9, 0.119_192_0, 0.950_304_1],
    ];
    let m = mat3_mul_f64(mat3_inv_f64(RGB_TO_XYZ), mat3_mul_f64(cat, RGB_TO_XYZ));
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameStatus {
    Title,
    #[default]
    Playing,
    Paused,
    GameOver,
    Victory,
}

/// How the frame is exposed. Stylised mode ignores the mode (`PostEffectsState::exposure` is a
/// plain multiplier, as before); physical mode exposes in EV100.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExposureMode {
    /// "Not set". Stylised mode needs nothing more. In physical mode the renderer exposes it as
    /// Manual at `manifold_render::DEFAULT_PHYSICAL_EV100` (9.0, a lit interior), which is about
    /// six stops too bright for a sunlit scene (EV100 15) and is warned once; the app replaces it
    /// with automatic exposure before drawing ([`PostEffectsState::for_physical`]).
    #[default]
    Fixed,
    /// Camera exposure value at ISO 100: exposure = 1 / (1.2 * 2^ev100).
    Manual { ev100: f32 },
    /// Automatic exposure metered on the GPU and adapted over time (physical shading only).
    Auto(AutoExposure),
}

/// Automatic exposure (`ExposureMode::Auto`), physical shading only. Every field has a default.
///
/// The meter aims the image at middle grey whatever the light, so the limits decide what stays
/// dark or bright. Rough EV100 of a scene exposed to middle grey: full sun 15, overcast 12,
/// sunset 10, a lit room 5 to 8, street lights 3, full moon -2. With the default limits (-4 to
/// 16) a moonlit night is brightened until it looks like day; raise `min_ev100` to keep night
/// dark ([`AutoExposure::day_night`]), and lower `max_ev100` to let bright scenes glare.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoExposure {
    /// EV added to the result: +1 doubles image brightness. Applied after the clamp. Default 0.
    pub compensation_ev: f32,
    /// Range the metered EV100 is clamped to. Defaults -4 and 16. A scene darker than `min_ev100`
    /// is not brightened further (it renders dark); one brighter than `max_ev100` is not darkened
    /// further (it renders bright).
    pub min_ev100: f32,
    pub max_ev100: f32,
    /// Adaptation rates in 1/s: per frame, `1 - exp(-dt * speed)` of the gap closes. `speed_up` when
    /// the scene got brighter (EV100 rising), `speed_down` when darker. Defaults 3 and 1.
    pub speed_up: f32,
    pub speed_down: f32,
    /// Fractions of the metered weight ignored at the dark and bright ends. Defaults 0.10 and 0.95.
    pub low_cut: f32,
    pub high_cut: f32,
}

impl Default for AutoExposure {
    fn default() -> Self {
        Self {
            compensation_ev: 0.0,
            min_ev100: -4.0,
            max_ev100: 16.0,
            speed_up: 3.0,
            speed_down: 1.0,
            low_cut: 0.10,
            high_cut: 0.95,
        }
    }
}

pub const EXPOSURE_METER_TILES: u32 = 16;
pub const EXPOSURE_METER_SAMPLES: u32 = 8;
pub const EXPOSURE_HISTOGRAM_BINS: u32 = 64;
pub const EXPOSURE_LOG2_MIN: f32 = -16.0;
pub const EXPOSURE_LOG2_MAX: f32 = 24.0;

/// Meter tiles of an image of absolute luminance (cd/m2), row-major `width * height`:
/// `EXPOSURE_METER_TILES^2` entries `[mean log2 L, weight]`, row-major by tile.
pub fn exposure_meter_tiles(luminance: &[f32], width: u32, height: u32) -> Vec<[f32; 2]> {
    let tile_count = (EXPOSURE_METER_TILES * EXPOSURE_METER_TILES) as usize;
    if width == 0 || height == 0 || luminance.len() < (width as usize).saturating_mul(height as usize) {
        return vec![[0.0, 0.0]; tile_count];
    }
    let lo_l = EXPOSURE_LOG2_MIN.exp2();
    let hi_l = EXPOSURE_LOG2_MAX.exp2();
    let mut out = Vec::with_capacity(tile_count);
    for ty in 0..EXPOSURE_METER_TILES {
        for tx in 0..EXPOSURE_METER_TILES {
            let mut sum = 0.0_f32;
            let mut count = 0u32;
            for sy in 0..EXPOSURE_METER_SAMPLES {
                let gy = ty * EXPOSURE_METER_SAMPLES + sy;
                let py = (((2 * gy + 1) * height) / 256).min(height - 1);
                for sx in 0..EXPOSURE_METER_SAMPLES {
                    let gx = tx * EXPOSURE_METER_SAMPLES + sx;
                    let px = (((2 * gx + 1) * width) / 256).min(width - 1);
                    let l = luminance[(py * width + px) as usize];
                    if l.is_nan() {
                        continue;
                    }
                    let m = l.clamp(lo_l, hi_l).log2();
                    sum += m;
                    count += 1;
                }
            }
            if count > 0 {
                let cx = (tx as f32 + 0.5) / EXPOSURE_METER_TILES as f32;
                let cy = (ty as f32 + 0.5) / EXPOSURE_METER_TILES as f32;
                let dx = cx - 0.5;
                let dy = cy - 0.5;
                let r2 = (dx * dx + dy * dy) / 0.5;
                out.push([sum / count as f32, 1.0 - 0.5 * r2]);
            } else {
                out.push([0.0, 0.0]);
            }
        }
    }
    out
}

impl AutoExposure {
    /// These settings with the metered EV100 kept between `min_ev100` and `max_ev100`.
    pub fn with_range(self, min_ev100: f32, max_ev100: f32) -> Self {
        Self { min_ev100, max_ev100, ..self }
    }

    /// Outdoor daytime only (EV100 8 to 16): shade and dusk are brightened, nothing darker is.
    pub fn daylight() -> Self {
        Self::default().with_range(8.0, 16.0)
    }

    /// A world with a day and a night, or lit and unlit places (EV100 2 to 16): anything darker
    /// than a dim street stays dark, so moonlight reads as night instead of a grey day. This is
    /// what [`PostEffectsState::for_physical`] uses.
    pub fn day_night() -> Self {
        Self::default().with_range(2.0, 16.0)
    }

    /// Interiors (EV100 2 to 12): a window or doorway to full sun is left to glare.
    pub fn interior() -> Self {
        Self::default().with_range(2.0, 12.0)
    }

    /// Out-of-range values repaired: non-finite fields take the default; compensation_ev clamped
    /// to -12..=12; min/max clamped to -10..=24 and swapped if reversed; speeds clamped to
    /// 0..=100; cuts clamped to 0..=1 and reset to (0, 1) unless low < high.
    pub fn sanitized(self) -> Self {
        let def = Self::default();
        let compensation_ev = if self.compensation_ev.is_finite() {
            self.compensation_ev.clamp(-12.0, 12.0)
        } else {
            def.compensation_ev
        };
        let mut min_ev100 = if self.min_ev100.is_finite() { self.min_ev100.clamp(-10.0, 24.0) } else { def.min_ev100 };
        let mut max_ev100 = if self.max_ev100.is_finite() { self.max_ev100.clamp(-10.0, 24.0) } else { def.max_ev100 };
        if min_ev100 > max_ev100 {
            std::mem::swap(&mut min_ev100, &mut max_ev100);
        }
        let speed_up = if self.speed_up.is_finite() { self.speed_up.clamp(0.0, 100.0) } else { def.speed_up };
        let speed_down = if self.speed_down.is_finite() { self.speed_down.clamp(0.0, 100.0) } else { def.speed_down };
        let mut low_cut = if self.low_cut.is_finite() { self.low_cut.clamp(0.0, 1.0) } else { def.low_cut };
        let mut high_cut = if self.high_cut.is_finite() { self.high_cut.clamp(0.0, 1.0) } else { def.high_cut };
        if low_cut >= high_cut {
            low_cut = 0.0;
            high_cut = 1.0;
        }
        Self { compensation_ev, min_ev100, max_ev100, speed_up, speed_down, low_cut, high_cut }
    }

    /// The EV100 this frame aims for (clamped, compensation applied); `None` if no tile has weight.
    pub fn target_ev100(&self, tiles: &[[f32; 2]]) -> Option<f32> {
        let s = self.sanitized();
        let bins = EXPOSURE_HISTOGRAM_BINS as usize;
        let mut w_bin = [0.0_f32; EXPOSURE_HISTOGRAM_BINS as usize];
        let mut s_bin = [0.0_f32; EXPOSURE_HISTOGRAM_BINS as usize];
        let mut total_w = 0.0_f32;
        let mut total_s = 0.0_f32;
        let inv_span = 1.0 / (EXPOSURE_LOG2_MAX - EXPOSURE_LOG2_MIN);
        for &[m, w] in tiles {
            if !m.is_finite() || !w.is_finite() || w <= 0.0 {
                continue;
            }
            let b = (((m - EXPOSURE_LOG2_MIN) * inv_span) * EXPOSURE_HISTOGRAM_BINS as f32)
                .floor()
                .clamp(0.0, (EXPOSURE_HISTOGRAM_BINS - 1) as f32) as usize;
            w_bin[b] += w;
            s_bin[b] += w * m;
            total_w += w;
            total_s += w * m;
        }
        if total_w <= 0.0 {
            return None;
        }
        let lo = s.low_cut * total_w;
        let hi = s.high_cut * total_w;
        let mut cum = 0.0_f32;
        let mut sum = 0.0_f32;
        let mut wsum = 0.0_f32;
        for b in 0..bins {
            let wb = w_bin[b];
            if wb <= 0.0 {
                continue;
            }
            let c0 = cum;
            let c1 = cum + wb;
            cum = c1;
            let inc = (c1.min(hi) - c0.max(lo)).max(0.0);
            if inc > 0.0 {
                sum += inc * (s_bin[b] / wb);
                wsum += inc;
            }
        }
        let mean = if wsum > 0.0 { sum / wsum } else { total_s / total_w };
        Some((mean + 3.0).clamp(s.min_ev100, s.max_ev100) - s.compensation_ev)
    }

    /// One adaptation step from `prev` toward `target` over `dt` seconds.
    pub fn adapt(&self, prev_ev100: f32, target_ev100: f32, dt: f32) -> f32 {
        let s = self.sanitized();
        if !prev_ev100.is_finite() {
            return target_ev100;
        }
        if !target_ev100.is_finite() || !dt.is_finite() || dt <= 0.0 {
            return prev_ev100;
        }
        let speed = if target_ev100 > prev_ev100 { s.speed_up } else { s.speed_down };
        prev_ev100 + (target_ev100 - prev_ev100) * (1.0 - (-dt * speed).exp())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PostEffectsState {
    pub profile: PostProfile,
    pub time: f32,
    /// A multiplier applied after exposure in both models (exposure compensation in physical mode).
    pub exposure: f32,
    #[serde(default)]
    pub exposure_mode: ExposureMode,
    pub bloom_intensity: f32,
    #[serde(default)]
    pub bloom_mode: BloomMode,
    pub glitch: f32,
    pub threat: f32,
    pub snow: f32,
    pub vignette: f32,
    /// Tone curve. Default `AcesFitted` (unchanged look).
    #[serde(default)]
    pub tone_mapper: ToneMapper,
    /// Colour temperature, in kelvin, of the light that should look white (a camera's white-balance
    /// setting). 6500 = no change; 3200 renders a tungsten-lit room neutral (the image gets cooler).
    /// Clamped to 1500..=15000 when used.
    #[serde(default = "default_white_balance_k")]
    pub white_balance_k: f32,
    /// Green/magenta correction, -1..=1 (clamped), like a photo editor's tint slider: positive makes the
    /// image more magenta (it treats the light as greener than the locus, so a green cast is removed),
    /// negative more green; 1 = a 0.02 Duv shift of the white that is made neutral. 0 = none.
    #[serde(default)]
    pub white_balance_tint: f32,
}

impl Default for PostEffectsState {
    fn default() -> Self {
        Self {
            profile: PostProfile::CleanModern,
            time: 0.0,
            exposure: 1.0,
            exposure_mode: ExposureMode::Fixed,
            bloom_intensity: 0.18,
            bloom_mode: BloomMode::Legacy,
            glitch: 0.0,
            threat: 0.0,
            snow: 0.0,
            vignette: 0.22,
            tone_mapper: ToneMapper::AcesFitted,
            white_balance_k: WHITE_BALANCE_NEUTRAL_K,
            white_balance_tint: 0.0,
        }
    }
}

impl PostEffectsState {
    /// Preset for physical shading: AgX, auto exposure, physical bloom at 0.04, no vignette,
    /// CleanModern profile; everything else default. Its auto exposure has the full default
    /// range (see [`AutoExposure`]); [`PostEffectsState::for_physical`] is the same look with
    /// [`AutoExposure::day_night`] limits and is what the app applies by itself.
    pub fn photographic() -> Self {
        Self {
            tone_mapper: ToneMapper::Agx,
            exposure_mode: ExposureMode::Auto(AutoExposure::default()),
            bloom_intensity: 0.04,
            bloom_mode: BloomMode::Physical,
            vignette: 0.0,
            ..Self::default()
        }
    }

    /// Whether the fields [`PostEffectsState::photographic`] sets apart from exposure
    /// (`tone_mapper`, `bloom_intensity`, `bloom_mode`, `vignette`) are all still at their
    /// [`PostEffectsState::default`] values, which were chosen for stylised shading.
    pub fn is_default_look(&self) -> bool {
        let def = Self::default();
        self.tone_mapper == def.tone_mapper
            && self.bloom_mode == def.bloom_mode
            && self.bloom_intensity == def.bloom_intensity
            && self.vignette == def.vignette
    }

    /// This state with what was left unset given values that suit physical shading. The app
    /// applies it to the session's post state on every physical frame (unless the game opts
    /// out), so `--shading physical` starts from a usable image:
    ///
    /// - `exposure_mode` [`ExposureMode::Fixed`] ("not set") becomes
    ///   `Auto(AutoExposure::day_night())`. `Manual` and `Auto` are kept as they are.
    /// - If [`PostEffectsState::is_default_look`], the look is [`PostEffectsState::photographic`]'s:
    ///   AgX, physical bloom at 0.04, no vignette. A state with any of those four fields changed
    ///   keeps all four.
    ///
    /// `profile`, `time`, `exposure` (compensation), white balance, `glitch`, `threat` and
    /// `snow` are always kept. Calling it twice changes nothing more.
    pub fn for_physical(self) -> Self {
        let mut out = self;
        if matches!(self.exposure_mode, ExposureMode::Fixed) {
            out.exposure_mode = ExposureMode::Auto(AutoExposure::day_night());
        }
        if self.is_default_look() {
            let look = Self::photographic();
            out.tone_mapper = look.tone_mapper;
            out.bloom_intensity = look.bloom_intensity;
            out.bloom_mode = look.bloom_mode;
            out.vignette = look.vignette;
        }
        out
    }

    /// The white-balance matrix of this state, or `None` when it is the identity
    /// (`white_balance_k == 6500.0 && white_balance_tint == 0.0`, or either value not finite).
    pub fn white_balance(&self) -> Option<[[f32; 3]; 3]> {
        if !self.white_balance_k.is_finite()
            || !self.white_balance_tint.is_finite()
            || (self.white_balance_k == WHITE_BALANCE_NEUTRAL_K && self.white_balance_tint == 0.0)
        {
            None
        } else {
            Some(white_balance_matrix(self.white_balance_k, self.white_balance_tint))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HudState {
    pub title: String,
    pub status: GameStatus,
    pub level: u32,
    pub elapsed_secs: f32,
    pub health: f32,
    pub stamina: f32,
    pub battery: f32,
    pub zoom: f32,
    pub flashlight_on: bool,
    pub crouched: bool,
    pub mirrored: bool,
    pub crosshair: bool,
    /// Which built-in HUD panels are drawn. All on by default. A level load builds a new session,
    /// so a game sets these again in `on_level_loaded`.
    #[serde(default)]
    pub panels: HudPanels,
    /// Title and subtitle of the Game Over panel. `None` (the default) draws the built-in
    /// "SIGNAL LOST" panel, whose subtitle mentions `[F9]` only when the session belongs to a
    /// `LevelManager`. An empty subtitle draws the title alone. Hide the panel with
    /// `panels.status_modal = false`.
    #[serde(default)]
    pub game_over_text: Option<StatusText>,
    /// Title and subtitle of the Victory panel. `None` (the default) draws the built-in
    /// "SECTOR CLEARED" panel, whose subtitle mentions `[F6]` only when the session belongs to a
    /// `LevelManager`. An empty subtitle draws the title alone. Hide the panel with
    /// `panels.status_modal = false`.
    #[serde(default)]
    pub victory_text: Option<StatusText>,
    pub objective_text: String,
    pub status_line: String,
    pub message: Option<String>,
    /// Hide the built-in combat panels: the same as switching off compass, minimap, telemetry,
    /// vitals and weapon dock in `panels` (`HudPanels::MINIMAL`, ANDed with `panels`). The vitals
    /// card also carries stamina, flashlight battery and crouch state, and the weapon dock the
    /// item list and the NPC / quest counter, so those go too. The title / objective card, the
    /// crosshair, toasts, the interaction prompt, dialogue, the Game Over / Victory panel and the
    /// game's own HUD elements stay. For games that are not about fighting. Default `false`.
    #[serde(default)]
    pub minimal: bool,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            title: String::from("MANIFOLD ENGINE"),
            status: GameStatus::Playing,
            level: 1,
            elapsed_secs: 0.0,
            health: 1.0,
            stamina: 1.0,
            battery: 1.0,
            zoom: 1.0,
            flashlight_on: false,
            crouched: false,
            mirrored: false,
            crosshair: true,
            panels: HudPanels::default(),
            game_over_text: None,
            victory_text: None,
            objective_text: String::new(),
            status_line: String::new(),
            message: None,
            minimal: false,
        }
    }
}

/// Which built-in HUD panels are drawn (`HudState::panels`). All on by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct HudPanels {
    /// Top-left title / objective card (or the camcorder REC badge in its place).
    pub title_card: bool,
    /// Top-centre compass strip.
    pub compass: bool,
    /// Top-right radar. Drawn only when the player's Minimap setting is on as well.
    pub minimap: bool,
    /// BGM / FPS pills. Drawn only when the player's Telemetry setting is on as well.
    pub telemetry: bool,
    /// Bottom-left HP / STAMINA / LIGHT / GROUNDED card.
    pub vitals: bool,
    /// Bottom-right weapon, magazine, NPCS / QUESTS and ITEMS dock.
    pub weapon_dock: bool,
    /// Centre-top message toast (`HudState::message`).
    pub messages: bool,
    /// The "E Collect ..." interaction prompt.
    pub interact_prompt: bool,
    /// The Game Over / Victory panel.
    pub status_modal: bool,
}

impl Default for HudPanels {
    fn default() -> Self {
        Self::ALL
    }
}

impl HudPanels {
    /// Every panel on (the default).
    pub const ALL: Self = Self {
        title_card: true,
        compass: true,
        minimap: true,
        telemetry: true,
        vitals: true,
        weapon_dock: true,
        messages: true,
        interact_prompt: true,
        status_modal: true,
    };
    /// Every panel off.
    pub const NONE: Self = Self {
        title_card: false,
        compass: false,
        minimap: false,
        telemetry: false,
        vitals: false,
        weapon_dock: false,
        messages: false,
        interact_prompt: false,
        status_modal: false,
    };
    /// What `HudState::minimal` shows: `ALL` without compass, minimap, telemetry, vitals and
    /// weapon dock (title card, crosshair, toasts, prompt, status panel and `hud_custom` stay).
    pub const MINIMAL: Self = Self {
        title_card: true,
        compass: false,
        minimap: false,
        telemetry: false,
        vitals: false,
        weapon_dock: false,
        messages: true,
        interact_prompt: true,
        status_modal: true,
    };

    /// Each bit of `self` AND the same bit of `other`.
    fn and(self, other: Self) -> Self {
        Self {
            title_card: self.title_card && other.title_card,
            compass: self.compass && other.compass,
            minimap: self.minimap && other.minimap,
            telemetry: self.telemetry && other.telemetry,
            vitals: self.vitals && other.vitals,
            weapon_dock: self.weapon_dock && other.weapon_dock,
            messages: self.messages && other.messages,
            interact_prompt: self.interact_prompt && other.interact_prompt,
            status_modal: self.status_modal && other.status_modal,
        }
    }
}

/// Title and subtitle of the Game Over or Victory panel (`HudState::game_over_text` / `victory_text`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StatusText {
    pub title: String,
    pub subtitle: String,
}

impl HudState {
    /// The panels actually drawn: `panels`, with the `MINIMAL` set switched off when `minimal`
    /// (each bit is `panels.bit && MINIMAL.bit`), else `panels` unchanged.
    pub fn effective_panels(&self) -> HudPanels {
        if self.minimal { self.panels.and(HudPanels::MINIMAL) } else { self.panels }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det3(m: [[f32; 3]; 3]) -> f32 {
        let c0 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
        let c1 = m[1][0] * m[2][2] - m[1][2] * m[2][0];
        let c2 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
        m[0][0] * c0 - m[0][1] * c1 + m[0][2] * c2
    }

    #[test]
    fn white_balance_matrix_stays_finite_and_well_conditioned_at_warm_tint_extremes() {
        assert_eq!(white_balance_matrix(6500.0, 0.0), WHITE_BALANCE_IDENTITY);
        for (temp, tint) in [(1500.0, 0.076_695_32), (1500.0, 1.0), (1500.0, -1.0), (15000.0, 1.0)] {
            let m = white_balance_matrix(temp, tint);
            for row in m {
                for v in row {
                    assert!(v.is_finite(), "non-finite entry for ({temp}, {tint}): {m:?}");
                    assert!(v.abs() < 200.0, "huge entry {v} for ({temp}, {tint}): {m:?}");
                }
            }
            let d = det3(m);
            assert!(d.is_finite() && d > 0.0, "non-positive determinant {d} for ({temp}, {tint}): {m:?}");
            // Verify M maps `white_balance_source_xy` back to D65 neutral RGB.
            let [sx, sy] = white_balance_source_xy(temp, tint);
            let xyz_s = [sx as f64 / sy as f64, 1.0, (1.0 - sx as f64 - sy as f64) / sy as f64];
            const RGB_TO_XYZ: [[f64; 3]; 3] = [
                [0.412_456_4, 0.357_576_1, 0.180_437_5],
                [0.212_672_9, 0.715_152_2, 0.072_175_0],
                [0.019_333_9, 0.119_192_0, 0.950_304_1],
            ];
            let rgb_s = mat3_vec_f64(mat3_inv_f64(RGB_TO_XYZ), xyz_s);
            let m64 = [
                [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
                [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
                [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64],
            ];
            let out = mat3_vec_f64(m64, rgb_s);
            let avg = (out[0] + out[1] + out[2]) / 3.0;
            for ch in out {
                assert!((ch - avg).abs() < 1.0e-3, "source white not mapped to neutral for ({temp}, {tint}): {out:?}");
            }
        }
    }

    #[test]
    fn auto_exposure_sanitized_clamps_compensation_ev() {
        let hi = AutoExposure { compensation_ev: 200.0, ..Default::default() }.sanitized();
        assert_eq!(hi.compensation_ev, 12.0);

        let lo = AutoExposure { compensation_ev: -200.0, ..Default::default() }.sanitized();
        assert_eq!(lo.compensation_ev, -12.0);

        let nan = AutoExposure { compensation_ev: f32::NAN, ..Default::default() }.sanitized();
        assert_eq!(nan.compensation_ev, 0.0);

        let tiles = [[4.0_f32, 1.0]];
        let ev = hi.target_ev100(&tiles).unwrap();
        assert!(ev.is_finite());
        assert!((-ev).exp2().is_finite());
    }
}
