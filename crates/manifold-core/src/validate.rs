//! Topological, geometric, walkability, and Euclidean-embedding validator for LLM-authored worlds.

use crate::consts::{BODY_H, BODY_H_CROUCH, BODY_R, DROP_MAX, STEP_MAX, WALL_T, mat};
use crate::motion::{Body, can_stand};
use crate::solid::prop_blocks;
use crate::topo::{EuclideanEmbedding, distances, edge_point, pass_crawl, pass_link, vertex_ring};
use crate::world::{CellId, EdgeKind, GeometryMode, Plane, Pose, World};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    /// Things the player spawn cannot reach on foot (exits, NPC spawns, interactable or pickup
    /// actors, triggers) and hostile or follower NPCs that cannot path to the player spawn. Void
    /// cells count as unreachable ground. Warnings only: `ok()` ignores them; `--strict` does not.
    #[serde(default)]
    pub reachability_warnings: Vec<String>,
    pub stats: Stats,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Stats {
    pub cells: usize,
    pub links: usize,
    pub one_way: usize,
    pub flips: usize,
    pub lifts: usize,
    pub sky_cells: usize,
    /// Non-Euclidean closed corners `[<=3 cells, 5 cells, >=6 cells]`.
    pub odd_corners: [usize; 3],
    pub is_strictly_euclidean: bool,
    pub reachable: usize,
    pub exit_steps: u32,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }
}

/// True if a player body can traverse from `cell` across edge `e` (standing or crouched).
pub fn can_walk(world: &World, cell: CellId, e: u8) -> bool {
    walk_edge(world, cell, e, true)
}

/// [`can_walk`] without its prop test: a prop in the cell entered does not refuse the edge
/// (`can_walk` refuses it when a body cannot stand just inside the door on its centre line, as
/// with a rack or desk in the middle of the cell, yet a body can still enter beside it). For agents that move with
/// collision (`motion::try_move`), which then decides whether the prop lets them in.
pub fn can_walk_past_props(world: &World, cell: CellId, e: u8) -> bool {
    walk_edge(world, cell, e, false)
}

fn walk_edge(world: &World, cell: CellId, e: u8, props: bool) -> bool {
    let c = world.cell(cell);
    let edge = &c.edges[e as usize];
    if !pass_crawl(edge) || edge.no_return {
        return false;
    }
    let n = world.cell(edge.to);
    let far = &n.edges[edge.to_edge as usize];
    if !far.kind.crawlable() {
        return false;
    }
    // Void cells are not ground: nothing may walk into one.
    if world.is_void_cell(edge.to) {
        return false;
    }
    if props && prop_blocks(n.prop) {
        // A prop only blocks the cell if a body cannot stand just inside the entry edge
        // (low props such as a dais can be stepped onto; a desk in a corridor cannot).
        let body = Body { radius: BODY_R, height: if edge.kind == EdgeKind::Vent { BODY_H_CROUCH } else { BODY_H } };
        let entry = edge_point(edge.to_edge, WALL_T + BODY_R + 0.02, 0.5);
        if !can_stand(world, edge.to, entry, body) {
            return false;
        }
    }
    let a = edge_point(e, 0.0, 0.5);
    let b = edge_point(edge.to_edge, 0.0, 0.5);
    let fa = c.floor.at(a[0], a[1]);
    let fb = n.floor.at(b[0], b[1]) - edge.dz;
    let rise = fb - fa;
    if rise > STEP_MAX || -rise > DROP_MAX {
        return false;
    }
    let body_h = if edge.kind == EdgeKind::Vent { BODY_H_CROUCH } else { BODY_H };
    let top = fa.max(fb) + body_h;
    if (c.ceil_mat != mat::SKY && c.ceil.at(a[0], a[1]) < top)
        || (n.ceil_mat != mat::SKY && n.ceil.at(b[0], b[1]) < top + edge.dz)
    {
        return false;
    }
    if let Some(o) = edge.kind.opening()
        && fa + o.z1 < top
    {
        return false;
    }
    if let Some(o) = far.kind.opening()
        && fb + o.z1 < top
    {
        return false;
    }
    true
}

pub fn walk_distances(world: &World, from: &[CellId]) -> Vec<u32> {
    let mut dist = vec![u32::MAX; world.len()];
    let mut queue = VecDeque::new();
    for &c in from {
        if (c as usize) < world.len() && dist[c as usize] == u32::MAX {
            dist[c as usize] = 0;
            queue.push_back(c);
        }
    }
    while let Some(c) = queue.pop_front() {
        for e in 0..4u8 {
            if can_walk(world, c, e) {
                let to = world.cell(c).edges[e as usize].to;
                if dist[to as usize] == u32::MAX {
                    dist[to as usize] = dist[c as usize] + 1;
                    queue.push_back(to);
                }
            }
        }
    }
    dist
}

pub fn walk_distances_to(world: &World, to: &[CellId]) -> Vec<u32> {
    let mut back: Vec<Vec<CellId>> = vec![Vec::new(); world.len()];
    for c in 0..world.len() as CellId {
        for e in 0..4u8 {
            if can_walk(world, c, e) {
                let dst = world.cell(c).edges[e as usize].to;
                back[dst as usize].push(c);
            }
        }
    }
    let mut dist = vec![u32::MAX; world.len()];
    let mut queue = VecDeque::new();
    for &c in to {
        if (c as usize) < world.len() && dist[c as usize] == u32::MAX {
            dist[c as usize] = 0;
            queue.push_back(c);
        }
    }
    while let Some(c) = queue.pop_front() {
        for &p in &back[c as usize] {
            if dist[p as usize] == u32::MAX {
                dist[p as usize] = dist[c as usize] + 1;
                queue.push_back(p);
            }
        }
    }
    dist
}

/// The most messages [`non_finite_values`] returns (the same cap as [`validate`]'s errors).
const MAX_NON_FINITE_MESSAGES: usize = 200;

fn all_finite(values: impl IntoIterator<Item = f32>) -> bool {
    values.into_iter().all(f32::is_finite)
}

fn plane_is_finite(p: &Plane) -> bool {
    all_finite([p.z, p.gx, p.gy])
}

fn pose_is_finite(p: &Pose) -> bool {
    all_finite([p.x, p.y, p.yaw])
}

fn pose_text(p: &Pose) -> String {
    format!("x={}, y={}, yaw={}", p.x, p.y, p.yaw)
}

fn list_text(values: &[f32]) -> String {
    let parts: Vec<String> = values.iter().map(|v| v.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

/// Every non-finite (NaN or infinite) number in `world` that would corrupt geometry, lighting or
/// placement, one readable message each (at most 200): cell floor/ceiling planes (`z`, `gx`,
/// `gy`), edge lifts `dz` and floor blends (a blend that fails
/// [`FloorBlend::check`](crate::world::FloorBlend::check), which the GPU would draw as no blend:
/// a non-finite `angle`, `offset` or `width`, or a `width` outside `0..=0.5`) and floor splats
/// (a `sharpness` or `noise` that is not finite or outside `0..=1`) and water surfaces (a
/// non-finite plane, a `clarity` outside `0.02..=8`, a `ripple` outside `0..=1`); the spawn pose (`x`, `y`, `yaw`); actor, NPC (and NPC waypoint)
/// poses with `z_offset`, `scale`, `pitch`, `roll`; dynamic light `pos`, `color`, `intensity`,
/// `radius`, `flicker`, `spot_dir`, `spot_cos`; trigger `pos`/`radius`; force field
/// `pos`/`radius`/`height`/`strength`/`direction`; constraint `anchor_pos`; `kill_z`; every
/// [`SkySettings`](crate::world::SkySettings) field (colours, `sun_dir`, `sun_intensity`); fog and
/// light colours/density; showcase poses.
///
/// Each message names the item by cell index or id and lists the values of the group that holds
/// the bad number, e.g. `cell 12: floor plane has a non-finite value (z=NaN, gx=0, gy=0)` or
/// `actor 'lantern': pose has a non-finite value (x=NaN, y=0.5, ...)`. [`validate`] reports every
/// one of them as an error; game code that builds a world in Rust can call this right after
/// [`WorldBuilder::finish`](crate::builder::WorldBuilder::finish). Other range checks (huge but
/// finite values) and mesh or texture data are not part of it.
pub fn non_finite_values(world: &World) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |msg: String| {
        if out.len() < MAX_NON_FINITE_MESSAGES {
            out.push(msg);
        }
    };
    for (ci, c) in world.cells.iter().enumerate() {
        for (what, p) in [("floor", &c.floor), ("ceiling", &c.ceil)] {
            if !plane_is_finite(p) {
                push(format!("cell {ci}: {what} plane has a non-finite value (z={}, gx={}, gy={})", p.z, p.gx, p.gy));
            }
        }
        for (e, edge) in c.edges.iter().enumerate() {
            if !edge.dz.is_finite() {
                push(format!("cell {ci} edge {e}: lift has a non-finite value (dz={})", edge.dz));
            }
        }
        if let Some(blend) = &c.floor_blend
            && let Err(msg) = blend.check()
        {
            push(format!("cell {ci}: {msg}"));
        }
        if let Some(splat) = &c.floor_splat
            && let Err(msg) = splat.check()
        {
            push(format!("cell {ci}: {msg}"));
        }
        if let Some(water) = &c.water
            && let Err(msg) = water.check()
        {
            push(format!("cell {ci}: {msg}"));
        }
    }

    let m = &world.meta;
    if !pose_is_finite(&m.spawn) {
        push(format!("spawn pose has a non-finite value ({})", pose_text(&m.spawn)));
    }
    for (name, p) in &m.showcases {
        if !pose_is_finite(p) {
            push(format!("showcase '{name}': pose has a non-finite value ({})", pose_text(p)));
        }
    }
    for a in &m.actors {
        if !pose_is_finite(&a.pose) || !all_finite([a.z_offset, a.scale, a.pitch, a.roll]) {
            push(format!(
                "actor '{}': pose has a non-finite value ({}, z_offset={}, scale={}, pitch={}, roll={})",
                a.id,
                pose_text(&a.pose),
                a.z_offset,
                a.scale,
                a.pitch,
                a.roll
            ));
        }
    }
    for npc in &m.npcs {
        if !pose_is_finite(&npc.pose) || !npc.scale.is_finite() {
            push(format!(
                "npc '{}': pose has a non-finite value ({}, scale={})",
                npc.id,
                pose_text(&npc.pose),
                npc.scale
            ));
        }
        for (i, wp) in npc.waypoints.iter().enumerate() {
            if !pose_is_finite(wp) {
                push(format!("npc '{}' waypoint {i}: pose has a non-finite value ({})", npc.id, pose_text(wp)));
            }
        }
    }
    for l in &m.lights {
        let scalars = [l.intensity, l.radius, l.flicker, l.spot_cos];
        if !all_finite(l.half_size.into_iter().chain(l.axis_u).chain(l.axis_v)) {
            push(format!(
                "light '{}': its source shape has a non-finite value (half_size={}, axis_u={}, axis_v={})",
                l.id,
                list_text(&l.half_size),
                list_text(&l.axis_u),
                list_text(&l.axis_v)
            ));
        }
        if !all_finite(l.pos.into_iter().chain(l.color).chain(l.spot_dir).chain(scalars)) {
            push(format!(
                "light '{}': a setting has a non-finite value (pos={}, color={}, intensity={}, radius={}, flicker={}, spot_dir={}, spot_cos={})",
                l.id,
                list_text(&l.pos),
                list_text(&l.color),
                l.intensity,
                l.radius,
                l.flicker,
                list_text(&l.spot_dir),
                l.spot_cos
            ));
        }
    }
    for t in &m.triggers {
        if !all_finite(t.pos.into_iter().chain([t.radius])) {
            push(format!(
                "trigger '{}': position or radius has a non-finite value (pos={}, radius={})",
                t.id,
                list_text(&t.pos),
                t.radius
            ));
        }
    }
    for f in &m.force_fields {
        let scalars = [f.radius, f.height, f.strength];
        if !all_finite(f.pos.into_iter().chain(f.direction).chain(scalars)) {
            push(format!(
                "force field '{}': a setting has a non-finite value (pos={}, radius={}, height={}, strength={}, direction={})",
                f.id,
                list_text(&f.pos),
                f.radius,
                f.height,
                f.strength,
                list_text(&f.direction)
            ));
        }
    }
    for c in &m.constraints {
        if !all_finite(c.anchor_pos) {
            push(format!(
                "constraint '{}': anchor has a non-finite value (anchor_pos={})",
                c.id,
                list_text(&c.anchor_pos)
            ));
        }
    }
    if let Some(kz) = m.kill_z
        && !kz.is_finite()
    {
        push(format!("kill plane has a non-finite value (kill_z={kz})"));
    }
    let s = &m.sky;
    let sky = s.zenith_color.into_iter().chain(s.horizon_color).chain(s.sun_dir).chain(s.sun_color).chain([
        s.sun_intensity,
        s.sun_illuminance_lux,
        s.sun_angular_radius,
    ]);
    let night = s.moon.dir.into_iter().chain(s.moon.color).chain([
        s.moon.illuminance_lux,
        s.moon.angular_radius,
        s.night.airglow_lux,
        s.night.stars,
        s.night.star_yaw,
    ]);
    let c = &s.clouds;
    if !all_finite(c.drift.into_iter().chain([c.coverage, c.opacity, c.scale, c.softness])) {
        push(format!(
            "sky: a cloud setting has a non-finite value (clouds.coverage={}, clouds.opacity={}, clouds.scale={}, clouds.softness={}, clouds.drift={})",
            c.coverage,
            c.opacity,
            c.scale,
            c.softness,
            list_text(&c.drift),
        ));
    }
    if !all_finite(night) {
        push(format!(
            "sky: a moon or night setting has a non-finite value (moon.dir={}, moon.color={}, moon.illuminance_lux={}, moon.angular_radius={}, night.airglow_lux={}, night.stars={}, night.star_yaw={})",
            list_text(&s.moon.dir),
            list_text(&s.moon.color),
            s.moon.illuminance_lux,
            s.moon.angular_radius,
            s.night.airglow_lux,
            s.night.stars,
            s.night.star_yaw,
        ));
    }
    if !all_finite(sky) {
        push(format!(
            "sky: a setting has a non-finite value (zenith_color={}, horizon_color={}, sun_dir={}, sun_color={}, sun_intensity={}, sun_illuminance_lux={}, sun_angular_radius={})",
            list_text(&s.zenith_color),
            list_text(&s.horizon_color),
            list_text(&s.sun_dir),
            list_text(&s.sun_color),
            s.sun_intensity,
            s.sun_illuminance_lux,
            s.sun_angular_radius,
        ));
    }
    if let Some(d) = s.height_fog.density.filter(|d| !d.is_finite()) {
        push(format!("sky: height_fog.density has a non-finite value ({d})"));
    }
    if !all_finite(m.fog_color.into_iter().chain(m.light_color).chain([m.fog_density])) {
        push(format!(
            "fog or light colour has a non-finite value (fog_color={}, fog_density={}, light_color={})",
            list_text(&m.fog_color),
            m.fog_density,
            list_text(&m.light_color)
        ));
    }
    out
}

/// Validate all topological, collision, reachability, and mode-specific invariants of `world`.
///
/// Every non-finite number listed by [`non_finite_values`] is an error. Like the per-cell topology
/// errors, these stop the later checks (corners, spawn, exits, reachability), which would
/// otherwise compute with NaN: errors those checks would find stay hidden until the values are
/// fixed.
pub fn validate(world: &World) -> Report {
    let mut r = Report::default();
    let n = world.len();
    r.stats.cells = n;
    let push_err = |r: &mut Report, msg: String| {
        if r.errors.len() < 200 {
            r.errors.push(msg);
        }
    };

    if n == 0 {
        r.errors.push("world contains zero cells".into());
        return r;
    }
    for msg in non_finite_values(world) {
        push_err(&mut r, msg);
    }

    for (ci, c) in world.cells.iter().enumerate() {
        if c.ceil_mat == mat::SKY {
            r.stats.sky_cells += 1;
        }
        for (e, edge) in c.edges.iter().enumerate() {
            if !edge.linked() {
                if !matches!(edge.kind, EdgeKind::Wall | EdgeKind::Exit) {
                    push_err(
                        &mut r,
                        format!("cell {ci} edge {e}: {:?} is unlinked (only Wall or Exit may be unlinked)", edge.kind),
                    );
                }
                continue;
            }
            if edge.to as usize >= n || edge.to_edge > 3 {
                push_err(
                    &mut r,
                    format!("cell {ci} edge {e}: linked to invalid target cell {} edge {}", edge.to, edge.to_edge),
                );
                continue;
            }
            r.stats.links += 1;
            if edge.flip {
                r.stats.flips += 1;
            }
            if edge.dz != 0.0 {
                r.stats.lifts += 1;
            }
            let far = &world.cells[edge.to as usize].edges[edge.to_edge as usize];
            if far.kind.has_slab() != edge.kind.has_slab()
                || far.kind.opening() != edge.kind.opening()
                || (far.kind == EdgeKind::Exit) != (edge.kind == EdgeKind::Exit)
            {
                push_err(
                    &mut r,
                    format!(
                        "cell {ci} edge {e} ({:?}) mismatches target cell {} edge {} ({:?})",
                        edge.kind, edge.to, edge.to_edge, far.kind
                    ),
                );
            }
            let back = far.to as usize == ci && far.to_edge as usize == e && far.flip == edge.flip;
            if !back || edge.no_return {
                r.stats.one_way += 1;
            } else if edge.dz.is_finite() && far.dz.is_finite() && (far.dz + edge.dz).abs() > 1.0e-4 {
                push_err(
                    &mut r,
                    format!("cell {ci} edge {e}: asymmetric lift dz={} forward vs dz={} backward", edge.dz, far.dz),
                );
            }
        }
        if c.ceil_mat != mat::SKY && plane_is_finite(&c.floor) && plane_is_finite(&c.ceil) {
            for (x, y) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)] {
                if c.ceil.at(x, y) - c.floor.at(x, y) < 0.3 {
                    push_err(&mut r, format!("cell {ci}: ceiling clearance below 0.3 cell units"));
                    break;
                }
            }
        }
    }

    if !r.errors.is_empty() {
        return r;
    }

    let both = world.cells.iter().filter(|c| c.floor_splat.is_some() && c.floor_blend.is_some()).count();
    if both > 0 {
        r.warnings.push(format!(
            "{both} cell(s) have both a floor splat and a floor blend: the splat is drawn and the blend is ignored"
        ));
    }

    let mut bare = 0usize;
    for ci in 0..n as CellId {
        for corner in 0..4u8 {
            let (ring, closed) = vertex_ring(world, ci, corner);
            if ring.iter().min() != Some(&(ci, corner)) {
                continue;
            }
            let pillars = ring.iter().filter(|(c, k)| world.cell(*c).pillars & (1 << k) != 0).count();
            if pillars != 0 && pillars != ring.len() {
                r.warnings.push(format!(
                    "corner {corner} of cell {ci}: partial pillar ({pillars}/{} cells in ring)",
                    ring.len()
                ));
            }
            if closed && ring.len() != 4 {
                let k = ring.len();
                r.stats.odd_corners[if k < 4 {
                    0
                } else if k == 5 {
                    1
                } else {
                    2
                }] += 1;
                let walled = ring.iter().any(|(c, k)| {
                    let cell = world.cell(*c);
                    cell.edges[*k as usize].kind.has_slab() || cell.edges[((*k + 3) % 4) as usize].kind.has_slab()
                });
                if pillars == 0 && !walled {
                    bare += 1;
                }
            }
        }
    }
    if bare > 0 {
        r.warnings.push(format!("{bare} non-Euclidean corner(s) lack a pillar or wall end (will expose an open seam)"));
    }

    // Stalker tuning: a negative or non-finite value is a mistake (speeds, the catch margin and
    // `lose_sight_secs` then act as 0; a NaN `hearing_noise` never hears, a negative one hears a still player).
    for a in &world.meta.actors {
        let t = &a.stalker;
        for (key, v) in [
            ("chase_speed", t.chase_speed),
            ("investigate_speed", t.investigate_speed),
            ("patrol_speed", t.patrol_speed),
            ("hearing_noise", t.hearing_noise),
            ("catch_margin", t.catch_margin),
            ("lose_sight_secs", t.lose_sight_secs),
        ] {
            if !v.is_finite() || v < 0.0 {
                r.warnings.push(format!("actor '{}': stalker {key} = {v} must be a finite number >= 0", a.id));
            }
        }
        // A bad interaction reach falls back to the default (1.65).
        if let Some(v) = a.interact_radius
            && (!v.is_finite() || v <= 0.0)
        {
            r.warnings
                .push(format!("actor '{}': interact_radius = {v} must be a finite number > 0 (using 1.65)", a.id));
        }
    }

    let s = world.meta.spawn;
    if s.cell as usize >= n {
        r.errors.push(format!("spawn cell {} is out of bounds (cells={n})", s.cell));
        return r;
    }

    let emb = EuclideanEmbedding::from_world(world, s.cell);
    r.stats.is_strictly_euclidean =
        emb.is_strictly_euclidean && r.stats.one_way == 0 && r.stats.flips == 0 && r.stats.odd_corners == [0, 0, 0];

    if world.meta.geometry_mode == GeometryMode::Euclidean && !r.stats.is_strictly_euclidean {
        r.errors.push(
            "world declares GeometryMode::Euclidean, but contains non-Euclidean portals, mirror flips, or overlapping charts"
                .into(),
        );
    }

    let body = Body { radius: BODY_R, height: BODY_H };
    if !can_stand(world, s.cell, [s.x, s.y], body) {
        r.errors.push(format!("spawn ({:.2}, {:.2}) in cell {} intersects solid geometry", s.x, s.y, s.cell));
    }

    let unlocked_world: Option<World> = if world.meta.doors.is_empty() {
        None
    } else {
        // Treat unlockable progression doors as openable when verifying topological exit reachability.
        let mut unlocked = world.clone();
        for d in &world.meta.doors {
            if (d.cell as usize) < unlocked.len() && d.edge < 4 {
                let edge = unlocked.cell(d.cell).edges[d.edge as usize];
                if edge.linked() && d.open_kind.crawlable() {
                    unlocked.cell_mut(d.cell).edges[d.edge as usize].kind = d.open_kind;
                    let to = edge.to;
                    let te = edge.to_edge;
                    if (to as usize) < unlocked.len() && te < 4 {
                        unlocked.cell_mut(to).edges[te as usize].kind = d.open_kind;
                    }
                }
            }
        }
        Some(unlocked)
    };
    let open_world = unlocked_world.as_ref().unwrap_or(world);
    let dist = walk_distances(open_world, &[s.cell]);
    r.stats.reachable = dist.iter().filter(|&&d| d != u32::MAX).count();
    r.stats.exit_steps = u32::MAX;
    for &(c, e) in &world.meta.exits {
        if c as usize >= n || e > 3 || world.cell(c).edges[e as usize].kind != EdgeKind::Exit {
            r.errors.push(format!("listed exit (cell {c}, edge {e}) does not have EdgeKind::Exit"));
            continue;
        }
        r.stats.exit_steps = r.stats.exit_steps.min(dist[c as usize]);
    }
    if !world.meta.exits.is_empty() && r.stats.exit_steps == u32::MAX {
        r.errors.push("no exit is reachable on foot from spawn".into());
    }

    if world.is_void_cell(s.cell) {
        r.errors.push(format!("spawn cell {} is a void cell", s.cell));
    }
    r.reachability_warnings = reachability_warnings(open_world, &dist);

    let linked = distances(world, s.cell, pass_link);
    let disconnected = linked.iter().filter(|&&d| d == u32::MAX).count();
    if disconnected > 0 {
        r.warnings.push(format!("{disconnected} cell(s) are topologically disconnected from spawn"));
    }
    r
}

/// Warnings for things the player spawn cannot reach on foot, and for hostile or follower NPCs that
/// cannot walk to the player spawn. `from_spawn` is [`walk_distances`] from the spawn cell on the
/// same world (doors treated as openable). Void cells are unreachable ground.
pub fn reachability_warnings(world: &World, from_spawn: &[u32]) -> Vec<String> {
    use crate::world::{NpcBehavior, NpcDisposition, RuleCondition};
    let n = world.len();
    let unreachable = |c: CellId| (c as usize) < n && from_spawn.get(c as usize) == Some(&u32::MAX);
    let mut w = Vec::new();
    for &(c, e) in &world.meta.exits {
        if unreachable(c) {
            w.push(format!("exit (cell {c}, edge {e}) cannot be reached on foot from the player spawn"));
        }
    }
    for npc in &world.meta.npcs {
        if unreachable(npc.pose.cell) {
            w.push(format!(
                "npc '{}' spawns in cell {}, which the player spawn cannot reach on foot",
                npc.id, npc.pose.cell
            ));
        }
    }
    for a in &world.meta.actors {
        let interactable = matches!(
            a.tag.as_deref(),
            Some("pickup" | "interactable" | "relic" | "loot" | "objective_beacon" | "keycard")
        ) || world
            .meta
            .rules
            .iter()
            .any(|r| matches!(&r.when, RuleCondition::OnActorInteracted { actor_id } if *actor_id == a.id));
        if interactable && unreachable(a.pose.cell) {
            w.push(format!(
                "actor '{}' (interactable or pickup) sits in cell {}, which the player spawn cannot reach on foot",
                a.id, a.pose.cell
            ));
        }
    }
    for (name, pose) in &world.meta.showcases {
        if unreachable(pose.cell) {
            w.push(format!("showcase '{name}' is in cell {}, which the player spawn cannot reach on foot", pose.cell));
        }
    }
    for t in &world.meta.triggers {
        if unreachable(t.cell) {
            w.push(format!("trigger '{}' is in cell {}, which the player spawn cannot reach on foot", t.id, t.cell));
        }
    }
    // Hostile and follower NPCs must be able to walk to the player's spawn cell.
    let s = world.meta.spawn.cell;
    if (s as usize) < n {
        let to_spawn = walk_distances_to(world, &[s]);
        for npc in &world.meta.npcs {
            let hunts = npc.disposition == NpcDisposition::Hostile
                && matches!(npc.behavior, NpcBehavior::ChaseHostile | NpcBehavior::Ranged);
            let follows = npc.behavior == NpcBehavior::FollowPlayer;
            if (hunts || follows) && (npc.pose.cell as usize) < n && to_spawn[npc.pose.cell as usize] == u32::MAX {
                w.push(format!(
                    "npc '{}' ({}) in cell {} cannot walk to the player spawn",
                    npc.id,
                    if hunts { "hostile" } else { "follower" },
                    npc.pose.cell
                ));
            }
        }
    }
    w
}
