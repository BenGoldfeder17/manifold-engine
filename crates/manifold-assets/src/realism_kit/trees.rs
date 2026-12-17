//! Procedural card-tree generator (recursive branches, bark maps, binary alpha-cut leaf atlas with
//! bled colour, and opaque crown shadow proxies).

use super::geom::{MeshBuilder, bounds};
use super::gltf_writer::{KitAlpha, KitImage, KitMaterial, KitMesh, KitNode, KitPrimitive, KitScene, write_glb};
use super::manifest::{KitImportHints, KitMeshEntry, round_1e6};
use super::maps::height_to_normal_map;
use super::noise::{fbm2_periodic, tangent_basis, value_noise2_periodic_xy};
use super::{KitGroup, KitOptions, KitProfile, KitSink, group_rng};
use crate::math::{add3, cross3, dot3, linear_to_srgb, normalize3, sub3};
use manifold_core::Rng;
use manifold_core::rng::hash3;
use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

/// Number of tree variants for `profile` (`16` Full, `2` Quick).
pub(crate) fn tree_variant_count(profile: KitProfile) -> u32 {
    match profile {
        KitProfile::Full => 16,
        KitProfile::Quick => 2,
    }
}

/// Parameters describing one procedural card-tree variant.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeParams {
    pub name: String,
    pub seed: u32,
    /// Top of the highest card corner after scaling (`7.0..=11.5` m, under 6 cells = 12 m).
    pub height_m: f32,
    /// Base trunk radius (`0.12..0.22` m) before final growth scaling (`height_m / z_top`).
    pub trunk_radius_m: f32,
    pub children: [u32; 3],
    pub card_spacing_m: f32,
    pub radial_segments: [u32; 4],
    pub leaf_atlas_px: u32,
    pub bark_px: u32,
}

impl TreeParams {
    /// Draw parameters for variant `index` from `rng` (`height_m`, `trunk_radius_m`, `seed` in order).
    pub fn variant(profile: KitProfile, index: u32, rng: &mut Rng) -> Self {
        let height_m = 7.0 + 4.5 * rng.f32();
        let trunk_radius_m = 0.12 + 0.10 * rng.f32();
        let seed = rng.next_u32();
        let (children, card_spacing_m, radial_segments, leaf_atlas_px, bark_px) = match profile {
            KitProfile::Full => ([6, 5, 4], 0.12, [10, 7, 5, 4], 1024, 512),
            KitProfile::Quick => ([4, 3, 0], 0.4, [6, 4, 3, 3], 128, 64),
        };
        Self {
            name: format!("kit_tree_{index:02}"),
            seed,
            height_m,
            trunk_radius_m,
            children,
            card_spacing_m,
            radial_segments,
            leaf_atlas_px,
            bark_px,
        }
    }
}

/// One tapered branch polyline in the kit frame (Z-up, metres).
#[derive(Clone, Debug)]
pub struct Branch {
    pub depth: u32,
    pub points: Vec<[f32; 3]>,
    pub radii: Vec<f32>,
}

/// One crossed foliage card anchored on an outer branch.
#[derive(Clone, Copy, Debug)]
pub struct Card {
    pub anchor: [f32; 3],
    /// Unit vector pointing along the card's upward axis.
    pub axis: [f32; 3],
    pub width_m: f32,
    pub height_m: f32,
    pub roll: f32,
    pub sprite: u32,
    pub branch: usize,
}

/// Grown tree skeleton and leaf cards (geometry only; no images).
#[derive(Clone, Debug)]
pub struct Tree {
    pub params: TreeParams,
    pub branches: Vec<Branch>,
    pub cards: Vec<Card>,
}

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn grow_branch(depth: u32, start: [f32; 3], init_dir: [f32; 3], length: f32, r_base: f32, rng: &mut Rng) -> Branch {
    let seg = (2.5 * r_base).max(0.15);
    let steps = (length / seg).ceil().max(1.0) as usize;
    let step_len = length / steps as f32;
    let w_up = match depth {
        0 => 0.15_f32,
        1 => 0.25,
        2 => 0.10,
        _ => -0.10,
    };
    let taper_end = if depth == 0 { 0.35_f32 } else { 0.25 };

    let mut points = Vec::with_capacity(steps + 1);
    let mut radii = Vec::with_capacity(steps + 1);
    let mut pos = start;
    let mut dir = normalize3(init_dir);
    points.push(pos);
    radii.push(r_base);

    for s in 1..=steps {
        let ang = rng.f32() * 6.0_f32.to_radians();
        let phi = rng.f32() * TAU;
        let (t1, t2) = tangent_basis(dir);
        let (sp, cp) = phi.sin_cos();
        let perp = add3(scale3(t1, cp), scale3(t2, sp));
        let (sa, ca) = ang.sin_cos();
        dir = normalize3(add3(scale3(dir, ca), scale3(perp, sa)));
        dir = normalize3(add3(dir, [0.0, 0.0, w_up]));

        pos = add3(pos, scale3(dir, step_len));
        let frac = s as f32 / steps as f32;
        let r = r_base * (1.0 - (1.0 - taper_end) * frac);
        points.push(pos);
        radii.push(r);
    }

    Branch { depth, points, radii }
}

fn branch_arc_lengths(branch: &Branch) -> Vec<f32> {
    let mut arc = Vec::with_capacity(branch.points.len());
    arc.push(0.0);
    for i in 1..branch.points.len() {
        let ds = len3(sub3(branch.points[i], branch.points[i - 1]));
        arc.push(arc[i - 1] + ds);
    }
    arc
}

/// Sample position, unit tangent, and radius along `branch` at normalized arc-length `t in [0, 1]`.
fn sample_branch(branch: &Branch, arc: &[f32], t: f32) -> ([f32; 3], [f32; 3], f32) {
    let total = *arc.last().unwrap_or(&0.0);
    let s = (t.clamp(0.0, 1.0)) * total;
    let last = branch.points.len() - 1;
    let mut i = 0usize;
    while i + 1 < last && arc[i + 1] < s {
        i += 1;
    }
    let seg_len = (arc[i + 1] - arc[i]).max(1.0e-6);
    let u = ((s - arc[i]) / seg_len).clamp(0.0, 1.0);
    let p0 = branch.points[i];
    let p1 = branch.points[i + 1];
    let pos = add3(p0, scale3(sub3(p1, p0), u));
    let dir = normalize3(sub3(p1, p0));
    let r = branch.radii[i] + (branch.radii[i + 1] - branch.radii[i]) * u;
    (pos, dir, r)
}

fn card_quad_axes(card: &Card) -> ([f32; 3], [f32; 3]) {
    let (u0, v0) = tangent_basis(card.axis);
    let (sr, cr) = card.roll.sin_cos();
    let r1 = add3(scale3(u0, cr), scale3(v0, sr));
    let r2 = add3(scale3(u0, -sr), scale3(v0, cr));
    (r1, r2)
}

fn card_corners(card: &Card) -> [[f32; 3]; 8] {
    let (r1, r2) = card_quad_axes(card);
    let hw1 = scale3(r1, 0.5 * card.width_m);
    let hw2 = scale3(r2, 0.5 * card.width_m);
    let top = add3(card.anchor, scale3(card.axis, card.height_m));
    [
        sub3(card.anchor, hw1),
        add3(card.anchor, hw1),
        sub3(top, hw1),
        add3(top, hw1),
        sub3(card.anchor, hw2),
        add3(card.anchor, hw2),
        sub3(top, hw2),
        add3(top, hw2),
    ]
}

/// Grow tree branches and leaf cards (geometry only), scaled so the highest card corner sits at
/// `p.height_m`.
pub fn grow_tree(p: &TreeParams) -> Tree {
    let mut rng = Rng::new(u64::from(p.seed));

    // Trunk (depth 0).
    let tilt = rng.f32() * 4.0_f32.to_radians();
    let az = rng.f32() * TAU;
    let (st, ct) = tilt.sin_cos();
    let (sa, ca) = az.sin_cos();
    let trunk_dir = [st * ca, st * sa, ct];
    let trunk_len = 0.55 * p.height_m;
    let mut branches = Vec::new();
    branches.push(grow_branch(0, [0.0, 0.0, -0.1], trunk_dir, trunk_len, p.trunk_radius_m, &mut rng));

    // Recursive child branches in breadth-first order (deterministic).
    let mut cursor = 0usize;
    while cursor < branches.len() {
        let depth = branches[cursor].depth;
        if depth < 3 {
            let count = p.children[depth as usize];
            if count > 0 {
                let parent = branches[cursor].clone();
                let arc = branch_arc_lengths(&parent);
                let parent_len = *arc.last().unwrap_or(&0.5);
                for k in 0..count {
                    let j = (rng.f32() * 2.0 - 1.0) * 0.3;
                    let t = (0.35 + 0.6 * (k as f32 + 0.5 + j) / count as f32).clamp(0.3, 0.97);
                    let (start_pt, parent_dir, parent_r) = sample_branch(&parent, &arc, t);
                    let az_c = 2.399_963_2 * k as f32 + (rng.f32() * 2.0 - 1.0) * 0.3;
                    let elev = (40.0 + 20.0 * rng.f32()).to_radians();
                    let (u, v) = tangent_basis(parent_dir);
                    let (saz, caz) = az_c.sin_cos();
                    let radial = add3(scale3(u, caz), scale3(v, saz));
                    let (sel, cel) = elev.sin_cos();
                    let child_dir = normalize3(add3(scale3(parent_dir, cel), scale3(radial, sel)));
                    let child_len = (parent_len * (0.62 - 0.25 * t) * (0.85 + 0.3 * rng.f32())).max(0.2);
                    let child_r = (0.7 * parent_r).max(0.008);
                    branches.push(grow_branch(depth + 1, start_pt, child_dir, child_len, child_r, &mut rng));
                }
            }
        }
        cursor += 1;
    }

    // Cross cards on the two outermost branch depths.
    let max_depth = branches.iter().map(|b| b.depth).max().unwrap_or(0);
    let min_card_depth = max_depth.saturating_sub(1);
    let mut cards = Vec::new();
    let mut push_card = |anchor: [f32; 3], bdir: [f32; 3], branch_idx: usize, rng: &mut Rng| {
        let horiz = [anchor[0], anchor[1], 0.0];
        let hlen = len3(horiz);
        let radial = if hlen > 1.0e-4 { scale3(horiz, 1.0 / hlen) } else { tangent_basis(bdir).0 };
        let perp = sub3(radial, scale3(bdir, dot3(radial, bdir)));
        let out = if len3(perp) > 1.0e-4 { normalize3(perp) } else { tangent_basis(bdir).0 };
        let tilt_ang = (35.0 + 20.0 * rng.f32()).to_radians();
        let (st_c, ct_c) = tilt_ang.sin_cos();
        let axis = normalize3(add3(scale3(bdir, ct_c), scale3(out, st_c)));
        let sz = 0.45 + 0.25 * rng.f32();
        let roll = rng.f32() * TAU;
        let sprite = rng.next_u32() % 16;
        cards.push(Card { anchor, axis, width_m: sz, height_m: sz, roll, sprite, branch: branch_idx });
    };

    for (b_idx, branch) in branches.iter().enumerate() {
        if branch.depth < min_card_depth {
            continue;
        }
        let arc = branch_arc_lengths(branch);
        let total = *arc.last().unwrap_or(&0.0);
        if total < 1.0e-4 {
            continue;
        }
        let spacing = p.card_spacing_m.max(0.05);
        let mut s = 0.3 * total;
        while s < total - 1.0e-4 {
            let (anchor, bdir, _) = sample_branch(branch, &arc, s / total);
            push_card(anchor, bdir, b_idx, &mut rng);
            s += spacing;
        }
        let (tip_anchor, tip_dir, _) = sample_branch(branch, &arc, 1.0);
        for _ in 0..3 {
            push_card(tip_anchor, tip_dir, b_idx, &mut rng);
        }
    }

    // Uniform scale so the highest card corner sits at `p.height_m`.
    let mut z_top = f32::NEG_INFINITY;
    for card in &cards {
        for corner in card_corners(card) {
            z_top = z_top.max(corner[2]);
        }
    }
    if z_top.is_finite() && z_top > 1.0e-4 {
        let s = p.height_m / z_top;
        for b in &mut branches {
            for pt in &mut b.points {
                *pt = scale3(*pt, s);
            }
            for r in &mut b.radii {
                *r *= s;
            }
        }
        for c in &mut cards {
            c.anchor = scale3(c.anchor, s);
            c.width_m *= s;
            c.height_m *= s;
        }
    }

    Tree { params: p.clone(), branches, cards }
}

/// Compute rotation-minimising frames along a polyline using the double-reflection method.
fn rmf_frames(points: &[[f32; 3]]) -> Vec<([f32; 3], [f32; 3], [f32; 3])> {
    let m = points.len();
    let mut tangents = Vec::with_capacity(m);
    for i in 0..m {
        let t = if i == 0 {
            sub3(points[1], points[0])
        } else if i + 1 == m {
            sub3(points[m - 1], points[m - 2])
        } else {
            sub3(points[i + 1], points[i - 1])
        };
        tangents.push(normalize3(t));
    }

    let mut frames = Vec::with_capacity(m);
    let t0 = tangents[0];
    let ref_v = if t0[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let mut r = normalize3(cross3(t0, ref_v));
    let mut s = cross3(t0, r);
    frames.push((t0, r, s));

    for i in 0..(m - 1) {
        let v1 = sub3(points[i + 1], points[i]);
        let c1 = dot3(v1, v1);
        let (r_l, t_l) = if c1 > 1.0e-12 {
            let rl = sub3(r, scale3(v1, 2.0 * dot3(v1, r) / c1));
            let tl = sub3(tangents[i], scale3(v1, 2.0 * dot3(v1, tangents[i]) / c1));
            (rl, tl)
        } else {
            (r, tangents[i])
        };
        let v2 = sub3(tangents[i + 1], t_l);
        let c2 = dot3(v2, v2);
        let r_next = if c2 > 1.0e-12 { sub3(r_l, scale3(v2, 2.0 * dot3(v2, r_l) / c2)) } else { r_l };
        let t_next = tangents[i + 1];
        let proj = sub3(r_next, scale3(t_next, dot3(r_next, t_next)));
        r = if len3(proj) > 1.0e-6 { normalize3(proj) } else { tangent_basis(t_next).0 };
        s = cross3(t_next, r);
        frames.push((t_next, r, s));
    }
    frames
}

fn tree_geometry(tree: &Tree) -> (MeshBuilder, MeshBuilder) {
    let mut bark = MeshBuilder::new();
    for branch in &tree.branches {
        let m = branch.points.len();
        if m < 2 {
            continue;
        }
        let segs = tree.params.radial_segments[branch.depth.min(3) as usize].max(3);
        let stride = segs + 1;
        let frames = rmf_frames(&branch.points);
        let arc = branch_arc_lengths(branch);
        let r_base = branch.radii[0].max(1.0e-4);
        let v_scale = 1.0 / (TAU * r_base);

        let ring_start = bark.positions.len() as u32;
        for i in 0..m {
            let (t, u_ax, v_ax) = frames[i];
            let rad = branch.radii[i];
            let dr_ds = if i == 0 {
                (branch.radii[1] - branch.radii[0]) / (arc[1] - arc[0]).max(1.0e-5)
            } else if i + 1 == m {
                (branch.radii[m - 1] - branch.radii[m - 2]) / (arc[m - 1] - arc[m - 2]).max(1.0e-5)
            } else {
                (branch.radii[i + 1] - branch.radii[i - 1]) / (arc[i + 1] - arc[i - 1]).max(1.0e-5)
            };
            let v_uv = arc[i] * v_scale;

            for k in 0..=segs {
                let u_uv = k as f32 / segs as f32;
                let phi = if k == segs { 0.0 } else { u_uv * TAU };
                let (sp, cp) = phi.sin_cos();
                let radial = add3(scale3(u_ax, cp), scale3(v_ax, sp));
                let pos = add3(branch.points[i], scale3(radial, rad));
                let nor = normalize3(sub3(radial, scale3(t, dr_ds)));
                bark.positions.push(pos);
                bark.normals.push(nor);
                bark.uvs.push([u_uv, v_uv]);
            }
        }

        // Side quads between rings.
        for i in 0..(m as u32 - 1) {
            let r0 = ring_start + i * stride;
            let r1 = r0 + stride;
            for k in 0..segs {
                let a = r0 + k;
                let b = a + 1;
                let c = r1 + k;
                let d = c + 1;
                bark.indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }

        // Tip fan cap (outward along +tangent).
        let tip_center = bark.positions.len() as u32;
        let tip_t = frames[m - 1].0;
        let tip_v = arc[m - 1] * v_scale;
        bark.positions.push(branch.points[m - 1]);
        bark.normals.push(tip_t);
        bark.uvs.push([0.5, tip_v]);
        let last_ring = ring_start + (m as u32 - 1) * stride;
        for k in 0..segs {
            bark.indices.extend_from_slice(&[last_ring + k, last_ring + k + 1, tip_center]);
        }

        // Bottom fan cap on the trunk (outward along -tangent).
        if branch.depth == 0 {
            let bot_center = bark.positions.len() as u32;
            let bot_n = scale3(frames[0].0, -1.0);
            bark.positions.push(branch.points[0]);
            bark.normals.push(bot_n);
            bark.uvs.push([0.5, 0.0]);
            for k in 0..segs {
                bark.indices.extend_from_slice(&[ring_start + k + 1, ring_start + k, bot_center]);
            }
        }
    }

    // Leaf cross cards.
    let mut leaves = MeshBuilder::new();
    let atlas_px = tree.params.leaf_atlas_px.max(16) as f32;
    let inset = 2.0 / atlas_px;
    for card in &tree.cards {
        let sx = (card.sprite % 4) as f32;
        let sy = ((card.sprite / 4) % 4) as f32;
        let u0 = sx * 0.25 + inset;
        let u1 = (sx + 1.0) * 0.25 - inset;
        let v0 = sy * 0.25 + inset;
        let v1 = (sy + 1.0) * 0.25 - inset;

        let (r1, r2) = card_quad_axes(card);
        let top = add3(card.anchor, scale3(card.axis, card.height_m));
        let dv = scale3(card.axis, -card.height_m);

        for right in [r1, r2] {
            let p00 = sub3(top, scale3(right, 0.5 * card.width_m));
            let du = scale3(right, card.width_m);
            leaves.add_quad(p00, du, dv, [u0, v0], [u1, v1]);
        }
    }

    (bark, leaves)
}

/// Total triangle count of `tree` (branches + leaf cards) without generating textures.
pub fn tree_triangle_count(tree: &Tree) -> u64 {
    let (bark, leaves) = tree_geometry(tree);
    (bark.triangle_count() + leaves.triangle_count()) as u64
}

/// Axis-aligned bounding box of `tree`'s branch and card vertices without generating textures.
pub fn tree_bounds(tree: &Tree) -> ([f32; 3], [f32; 3]) {
    let (bark, leaves) = tree_geometry(tree);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in bark.positions.iter().chain(&leaves.positions) {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

/// Generate a `px x px` 4×4 binary-alpha leaf-sprite atlas (sRGB RGBA8) with 8 rounds of colour
/// bleed into transparent texels so filtering/mips do not create dark fringes.
pub fn leaf_atlas(px: u32, seed: u32) -> Vec<u8> {
    let px = px.max(16);
    let sp = px / 4;
    let n = (px as usize) * (px as usize);
    let mut lin_rgb = vec![[0.0f32; 3]; n];
    let mut alpha = vec![0u8; n];

    struct LeafSpec {
        ox: f32,
        oy: f32,
        dir_x: f32,
        dir_y: f32,
        len: f32,
        width: f32,
        color: [f32; 3],
    }

    for sy in 0..4u32 {
        for sx in 0..4u32 {
            let mut srng = Rng::new(u64::from(hash3(sx, sy, seed)));
            let lean = (srng.f32() * 2.0 - 1.0) * 0.14;
            // Quadratic Bezier twig from bottom centre upward (sprite coords in [0, 1]^2, y down).
            let p0 = [0.5_f32, 0.96];
            let p1 = [0.5 + lean * 0.5, 0.52];
            let p2 = [0.5 + lean, 0.08];
            let eval_twig = |t: f32| -> ([f32; 2], [f32; 2]) {
                let mt = 1.0 - t;
                let pos = [
                    mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0],
                    mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1],
                ];
                let dx = 2.0 * mt * (p1[0] - p0[0]) + 2.0 * t * (p2[0] - p1[0]);
                let dy = 2.0 * mt * (p1[1] - p0[1]) + 2.0 * t * (p2[1] - p1[1]);
                let dl = (dx * dx + dy * dy).sqrt().max(1.0e-6);
                (pos, [dx / dl, dy / dl])
            };

            // Sample twig polyline segments for fast point-to-twig distance.
            const TWIG_SEGS: usize = 16;
            let mut twig_pts = [[0.0f32; 2]; TWIG_SEGS + 1];
            for (k, pt) in twig_pts.iter_mut().enumerate() {
                *pt = eval_twig(k as f32 / TWIG_SEGS as f32).0;
            }

            // 10 to 11 alternating leaves along the twig (within 7..=11, sized so sprite opaque
            // fraction reliably sits inside [0.15, 0.6]).
            let n_leaves = 10 + srng.below(2);
            let mut leaves = Vec::with_capacity(n_leaves);
            for k in 0..n_leaves {
                let t = 0.15 + 0.80 * (k as f32 + 0.5) / n_leaves as f32;
                let (pos, tang) = eval_twig(t);
                let side = if k % 2 == 0 { 1.0_f32 } else { -1.0 };
                let ang = (35.0 + 25.0 * srng.f32()).to_radians() * side;
                let (sa, ca) = ang.sin_cos();
                let dir_x = tang[0] * ca - tang[1] * sa;
                let dir_y = tang[0] * sa + tang[1] * ca;
                let len = 0.25 + 0.03 * srng.f32();
                let width = 0.48 * len;
                let cf = srng.f32();
                let color = [0.10 + 0.10 * cf, 0.22 + 0.10 * cf, 0.05 + 0.02 * cf];
                leaves.push(LeafSpec { ox: pos[0], oy: pos[1], dir_x, dir_y, len, width, color });
            }

            let twig_half_w = 0.0075_f32;
            let twig_col = [0.18_f32, 0.12, 0.07];
            let x_off = (sx * sp) as usize;
            let y_off = (sy * sp) as usize;

            for ly in 0..(sp as usize) {
                let fy = (ly as f32 + 0.5) / sp as f32;
                let row = (y_off + ly) * (px as usize);
                for lx in 0..(sp as usize) {
                    let fx = (lx as f32 + 0.5) / sp as f32;
                    let idx = row + x_off + lx;

                    // Test leaves first (leaves overlap twig cleanly).
                    let mut hit_col: Option<[f32; 3]> = None;
                    for leaf in &leaves {
                        let rx = fx - leaf.ox;
                        let ry = fy - leaf.oy;
                        let lx_coord = rx * leaf.dir_x + ry * leaf.dir_y;
                        if lx_coord <= 0.0 || lx_coord >= leaf.len {
                            continue;
                        }
                        let ly_coord = (-rx * leaf.dir_y + ry * leaf.dir_x).abs();
                        let half_w = 0.5 * leaf.width * (PI * lx_coord / leaf.len).sin().max(0.0).powf(0.8);
                        if ly_coord < half_w {
                            let shade = (0.85 + 0.15 * (lx_coord / leaf.len))
                                * if ly_coord < 0.06 * leaf.width { 0.75 } else { 1.0 };
                            hit_col = Some([leaf.color[0] * shade, leaf.color[1] * shade, leaf.color[2] * shade]);
                            break;
                        }
                    }

                    if hit_col.is_none() {
                        // Point-to-twig distance against sampled segments.
                        let mut min_d2 = f32::INFINITY;
                        for seg in twig_pts.windows(2) {
                            let ax = seg[0][0];
                            let ay = seg[0][1];
                            let bx = seg[1][0] - ax;
                            let by = seg[1][1] - ay;
                            let denom = (bx * bx + by * by).max(1.0e-12);
                            let proj = (((fx - ax) * bx + (fy - ay) * by) / denom).clamp(0.0, 1.0);
                            let dx = fx - (ax + bx * proj);
                            let dy = fy - (ay + by * proj);
                            min_d2 = min_d2.min(dx * dx + dy * dy);
                        }
                        if min_d2 <= twig_half_w * twig_half_w {
                            hit_col = Some(twig_col);
                        }
                    }

                    if let Some(col) = hit_col {
                        lin_rgb[idx] = col;
                        alpha[idx] = 255;
                    }
                }
            }
        }
    }

    // 8 rounds of linear-RGB colour bleed into transparent texels (alpha stays 0).
    let w = px as usize;
    let mut colored: Vec<bool> = alpha.iter().map(|&a| a != 0).collect();
    let mut next_colored = colored.clone();
    let mut next_rgb = lin_rgb.clone();

    for _ in 0..8 {
        let mut any = false;
        for y in 0..w {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(w - 1);
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if colored[idx] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut sum = [0.0f32; 3];
                let mut cnt = 0u32;
                for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        let nidx = nrow + nx;
                        if colored[nidx] {
                            sum[0] += lin_rgb[nidx][0];
                            sum[1] += lin_rgb[nidx][1];
                            sum[2] += lin_rgb[nidx][2];
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    next_rgb[idx] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                    next_colored[idx] = true;
                    any = true;
                }
            }
        }
        if !any {
            break;
        }
        colored.copy_from_slice(&next_colored);
        lin_rgb.copy_from_slice(&next_rgb);
    }

    let mut rgba = vec![0u8; n * 4];
    for i in 0..n {
        let o = i * 4;
        rgba[o] = (linear_to_srgb(lin_rgb[i][0].clamp(0.0, 1.0)) * 255.0).round() as u8;
        rgba[o + 1] = (linear_to_srgb(lin_rgb[i][1].clamp(0.0, 1.0)) * 255.0).round() as u8;
        rgba[o + 2] = (linear_to_srgb(lin_rgb[i][2].clamp(0.0, 1.0)) * 255.0).round() as u8;
        rgba[o + 3] = alpha[i];
    }
    rgba
}

/// Generate tileable `px x px` bark base-colour (sRGB RGBA8) and OpenGL normal map (RGBA8).
pub fn bark_maps(px: u32, seed: u32) -> (Vec<u8>, Vec<u8>) {
    let px = px.max(16);
    let n = (px as usize) * (px as usize);
    let size_f = px as f32;
    let mut heights_m = vec![0.0f32; n];
    let mut albedo = vec![255u8; n * 4];

    for y in 0..px {
        let v = (y as f32 + 0.5) / size_f;
        let row = (y as usize) * (px as usize);
        for x in 0..px {
            let u = (x as f32 + 0.5) / size_f;
            let idx = row + x as usize;
            let ridge = 1.0 - (2.0 * value_noise2_periodic_xy(u, v, 12, 2, seed) - 1.0).abs();
            let hb = (0.65 * ridge + 0.35 * (0.5 + 0.5 * fbm2_periodic(u, v, 16, 4, 0.5, seed ^ 2))).clamp(0.0, 1.0);
            heights_m[idx] = hb * 0.012;
            let r = 0.08 + (0.25 - 0.08) * hb;
            let g = 0.065 + (0.22 - 0.065) * hb;
            let b = 0.05 + (0.18 - 0.05) * hb;
            let o = idx * 4;
            albedo[o] = (linear_to_srgb(r) * 255.0).round() as u8;
            albedo[o + 1] = (linear_to_srgb(g) * 255.0).round() as u8;
            albedo[o + 2] = (linear_to_srgb(b) * 255.0).round() as u8;
            albedo[o + 3] = 255;
        }
    }

    let normal = height_to_normal_map(&heights_m, px, px, 0.6 / size_f, true);
    (albedo, normal)
}

/// Build the full glTF scene for `tree` (bark + leaf primitives and embedded images).
pub fn tree_scene(tree: &Tree) -> Result<KitScene, String> {
    let (bark_mb, leaf_mb) = tree_geometry(tree);
    let bark_prim = bark_mb.finish(0);
    let leaf_prim = leaf_mb.finish(1);

    let (bark_alb, bark_nrm) = bark_maps(tree.params.bark_px, tree.params.seed);
    let atlas = leaf_atlas(tree.params.leaf_atlas_px, tree.params.seed ^ 0x4EAF);

    let mut scene = KitScene::new(&tree.params.name);
    scene.images = vec![
        KitImage {
            name: format!("{}_bark_albedo", tree.params.name),
            width: tree.params.bark_px,
            height: tree.params.bark_px,
            rgba: bark_alb,
        },
        KitImage {
            name: format!("{}_bark_normal", tree.params.name),
            width: tree.params.bark_px,
            height: tree.params.bark_px,
            rgba: bark_nrm,
        },
        KitImage {
            name: format!("{}_leaf_atlas", tree.params.name),
            width: tree.params.leaf_atlas_px,
            height: tree.params.leaf_atlas_px,
            rgba: atlas,
        },
    ];

    let mut bark_mat = KitMaterial::new("bark");
    bark_mat.base_color_texture = Some(0);
    bark_mat.normal_texture = Some(1);
    bark_mat.roughness_factor = 0.85;
    bark_mat.metallic_factor = 0.0;

    let mut leaf_mat = KitMaterial::new("leaves");
    leaf_mat.base_color_texture = Some(2);
    leaf_mat.alpha = KitAlpha::Mask(0.5);
    leaf_mat.double_sided = true;
    leaf_mat.roughness_factor = 0.55;
    leaf_mat.metallic_factor = 0.0;
    leaf_mat.diffuse_transmission = Some(LEAF_TRANSLUCENCY);

    scene.materials = vec![bark_mat, leaf_mat];
    scene.meshes.push(KitMesh { name: tree.params.name.clone(), primitives: vec![bark_prim, leaf_prim] });
    let mut node = KitNode::new(&tree.params.name);
    node.mesh = Some(0);
    scene.nodes.push(node);
    scene.roots.push(0);
    Ok(scene)
}

/// Add a closed, edge-manifold vertical cylinder (seam bit-identical) to `mb`.
fn add_closed_cylinder(mb: &mut MeshBuilder, radius: f32, z_bot: f32, z_top: f32, segs: u32) {
    let segs = segs.max(3);
    let bot_ring = mb.positions.len() as u32;
    for s in 0..=segs {
        let u = s as f32 / segs as f32;
        let phi = if s == segs { 0.0 } else { u * TAU };
        let (sp, cp) = phi.sin_cos();
        mb.positions.push([radius * cp, radius * sp, z_bot]);
        mb.normals.push([cp, sp, 0.0]);
        mb.uvs.push([u, 1.0]);
    }
    let top_ring = mb.positions.len() as u32;
    for s in 0..=segs {
        let u = s as f32 / segs as f32;
        let phi = if s == segs { 0.0 } else { u * TAU };
        let (sp, cp) = phi.sin_cos();
        mb.positions.push([radius * cp, radius * sp, z_top]);
        mb.normals.push([cp, sp, 0.0]);
        mb.uvs.push([u, 0.0]);
    }
    for s in 0..segs {
        let b0 = bot_ring + s;
        let b1 = b0 + 1;
        let t0 = top_ring + s;
        let t1 = t0 + 1;
        mb.indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
    }
    let bot_c = mb.positions.len() as u32;
    mb.positions.push([0.0, 0.0, z_bot]);
    mb.normals.push([0.0, 0.0, -1.0]);
    mb.uvs.push([0.5, 1.0]);
    for s in 0..segs {
        mb.indices.extend_from_slice(&[bot_ring + s + 1, bot_ring + s, bot_c]);
    }
    let top_c = mb.positions.len() as u32;
    mb.positions.push([0.0, 0.0, z_top]);
    mb.normals.push([0.0, 0.0, 1.0]);
    mb.uvs.push([0.5, 0.0]);
    for s in 0..segs {
        mb.indices.extend_from_slice(&[top_ring + s, top_ring + s + 1, top_c]);
    }
}

/// Add a closed, edge-manifold ellipsoid (`segments x rings`, seam bit-identical) to `mb`.
fn add_closed_ellipsoid(mb: &mut MeshBuilder, centre: [f32; 3], semi: [f32; 3], segs: u32, rings: u32) {
    let segs = segs.max(3);
    let rings = rings.max(2);
    let stride = segs + 1;

    let top_pole = mb.positions.len() as u32;
    mb.positions.push([centre[0], centre[1], centre[2] + semi[2]]);
    mb.normals.push([0.0, 0.0, 1.0]);
    mb.uvs.push([0.5, 0.0]);

    let ring_start = mb.positions.len() as u32;
    for r in 1..rings {
        let v = r as f32 / rings as f32;
        let theta = v * PI;
        let (st, ct) = theta.sin_cos();
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let phi = if s == segs { 0.0 } else { u * TAU };
            let (sp, cp) = phi.sin_cos();
            let ux = st * cp;
            let uy = st * sp;
            let uz = ct;
            mb.positions.push([centre[0] + semi[0] * ux, centre[1] + semi[1] * uy, centre[2] + semi[2] * uz]);
            let nor = normalize3([ux / semi[0].max(1e-4), uy / semi[1].max(1e-4), uz / semi[2].max(1e-4)]);
            mb.normals.push(nor);
            mb.uvs.push([u, v]);
        }
    }

    let bot_pole = mb.positions.len() as u32;
    mb.positions.push([centre[0], centre[1], centre[2] - semi[2]]);
    mb.normals.push([0.0, 0.0, -1.0]);
    mb.uvs.push([0.5, 1.0]);

    for s in 0..segs {
        mb.indices.extend_from_slice(&[top_pole, ring_start + s, ring_start + s + 1]);
    }
    let interior = rings - 1;
    for r in 0..interior.saturating_sub(1) {
        let row0 = ring_start + r * stride;
        let row1 = row0 + stride;
        for s in 0..segs {
            let p00 = row0 + s;
            let p10 = p00 + 1;
            let p01 = row1 + s;
            let p11 = p01 + 1;
            mb.indices.extend_from_slice(&[p00, p01, p11, p00, p11, p10]);
        }
    }
    let last_row = ring_start + (interior - 1) * stride;
    for s in 0..segs {
        mb.indices.extend_from_slice(&[last_row + s, bot_pole, last_row + s + 1]);
    }
}

/// Compute the crown ellipsoid centre and semi-axes (`0.8 x` cards' bounding-box half-extents).
pub(crate) fn crown_ellipsoid(tree: &Tree) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for card in &tree.cards {
        for c in card_corners(card) {
            for k in 0..3 {
                lo[k] = lo[k].min(c[k]);
                hi[k] = hi[k].max(c[k]);
            }
        }
    }
    if !lo[0].is_finite() {
        return ([0.0, 0.0, 0.6 * tree.params.height_m], [1.0, 1.0, 1.0]);
    }
    let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    let semi = [
        (0.4 * (hi[0] - lo[0])).max(0.25),
        (0.4 * (hi[1] - lo[1])).max(0.25),
        (0.4 * (hi[2] - lo[2])).max(0.25),
    ];
    (centre, semi)
}

/// Build the opaque shadow-proxy scene for `tree` (closed 8-sided trunk + 16×10 crown ellipsoid).
pub fn proxy_scene(tree: &Tree) -> Result<KitScene, String> {
    let (centre, semi) = crown_ellipsoid(tree);
    let trunk_z_bot = tree.branches[0].points[0][2];
    let trunk_r = tree.branches[0].radii[0];
    let trunk_z_top = (centre[2] - 0.5 * semi[2]).max(trunk_z_bot + 0.2);

    let mut mb = MeshBuilder::new();
    add_closed_cylinder(&mut mb, trunk_r, trunk_z_bot, trunk_z_top, 8);
    add_closed_ellipsoid(&mut mb, centre, semi, 16, 10);
    let prim: KitPrimitive = mb.finish(0);

    let proxy_name = format!("{}_proxy", tree.params.name);
    let mut mat = KitMaterial::new("crown_proxy");
    mat.base_color_factor = [0.08, 0.12, 0.05, 1.0];
    mat.roughness_factor = 0.9;
    mat.metallic_factor = 0.0;

    let mut scene = KitScene::new(&proxy_name);
    scene.materials.push(mat);
    scene.meshes.push(KitMesh { name: proxy_name.clone(), primitives: vec![prim] });
    let mut node = KitNode::new(&proxy_name);
    node.mesh = Some(0);
    scene.nodes.push(node);
    scene.roots.push(0);
    Ok(scene)
}

/// Back-lit translucency of the kit's leaf material (`KitMaterial::diffuse_transmission`).
const LEAF_TRANSLUCENCY: f32 = 0.35;

/// Generate the `trees` kit group (card trees + opaque crown proxies).
pub(crate) fn generate_trees(opts: &KitOptions, sink: &mut dyn KitSink) -> Result<Vec<KitMeshEntry>, String> {
    let count = tree_variant_count(opts.profile);
    let mut rng = group_rng(opts.seed, KitGroup::Trees);
    let mut entries = Vec::with_capacity((count * 2) as usize);

    for idx in 0..count {
        let params = TreeParams::variant(opts.profile, idx, &mut rng);
        let tree = grow_tree(&params);

        // Tree GLB.
        let scene = tree_scene(&tree)?;
        let tree_path = format!("meshes/{}.glb", params.name);
        let bytes = write_glb(&scene)?;
        sink.put(&tree_path, &bytes)?;

        let (lo, hi) = bounds(&scene.meshes[0].primitives);
        let import_hints = KitImportHints {
            real_scale: true,
            keep_origin: true,
            texture_size: params.leaf_atlas_px.max(params.bark_px),
        };
        let mut facts = BTreeMap::new();
        facts.insert("height_m".to_string(), round_1e6(params.height_m));
        facts.insert("leaf_cards".to_string(), tree.cards.len() as f64);
        facts.insert("alpha_cutoff".to_string(), 0.5);
        facts.insert("translucency".to_string(), f64::from(LEAF_TRANSLUCENCY));
        facts.insert("branches".to_string(), tree.branches.len() as f64);

        entries.push(KitMeshEntry {
            name: params.name.clone(),
            group: KitGroup::Trees.name().to_string(),
            file: tree_path,
            triangles: scene.triangle_count(),
            vertices: scene.vertex_count(),
            primitives: scene.meshes[0].primitives.len() as u32,
            materials: scene.materials.len() as u32,
            bounds_min_m: [round_1e6(lo[0]), round_1e6(lo[1]), round_1e6(lo[2])],
            bounds_max_m: [round_1e6(hi[0]), round_1e6(hi[1]), round_1e6(hi[2])],
            origin: "base centre at the ground".to_string(),
            import: import_hints,
            maps: vec!["base_color".to_string(), "normal".to_string()],
            tangents: true,
            tags: vec!["foliage".to_string(), "alpha_cut".to_string()],
            facts,
            clips: Vec::new(),
            notes: "cards keep geometric normals; leaf alpha is binary with bled colour".to_string(),
        });

        // Proxy GLB (same import hints as its tree for R38 set_shadow_proxy alignment).
        let proxy = proxy_scene(&tree)?;
        let proxy_name = format!("{}_proxy", params.name);
        let proxy_path = format!("meshes/{proxy_name}.glb");
        let pbytes = write_glb(&proxy)?;
        sink.put(&proxy_path, &pbytes)?;

        let (plo, phi) = bounds(&proxy.meshes[0].primitives);
        entries.push(KitMeshEntry {
            name: proxy_name,
            group: KitGroup::Trees.name().to_string(),
            file: proxy_path,
            triangles: proxy.triangle_count(),
            vertices: proxy.vertex_count(),
            primitives: 1,
            materials: 1,
            bounds_min_m: [round_1e6(plo[0]), round_1e6(plo[1]), round_1e6(plo[2])],
            bounds_max_m: [round_1e6(phi[0]), round_1e6(phi[1]), round_1e6(phi[2])],
            origin: "base centre at the ground".to_string(),
            import: import_hints,
            maps: Vec::new(),
            tangents: true,
            tags: vec!["shadow_proxy".to_string()],
            facts: BTreeMap::new(),
            clips: Vec::new(),
            notes: format!(
                "proxy of {} for set_shadow_proxy (R38); import it with the same options as the tree",
                params.name
            ),
        });
    }

    Ok(entries)
}
