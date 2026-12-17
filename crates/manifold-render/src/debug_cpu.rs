//! Pure-CPU Architectural / Non-Euclidean Overlapping Map & Ray-Cast Preview Renderers.
//!
//! Enables LLMs to inspect world topology, impossible overlaps, portals, lights, spawn, and exits
//! even on zero-GPU headless CI machines!

use crate::env::{PHYSICAL_MAX_RAY_STEPS, PHYSICAL_PRIMARY_RANGE};
use manifold_assets::{AtlasImage, CpuMeshHit, MeshGpuFrame, cpu_ray_mesh_in_cell_layers, cpu_ray_view_model_layers};
use manifold_core::consts::EPS;
use manifold_core::march::{Surf, entry_below_floor, is_open_sky_cell, march, snap_to_edge};
use manifold_core::solid::{Tag, open_boundary_edge, ray_solid_at};
use manifold_core::topo::{EDGE_A, EDGE_N, EDGE_T, pass_link, unfold_all, xf_of};
use manifold_core::view::Camera;
use manifold_core::world::{CellId, EdgeKind, World};

/// Primary-ray range of the stylised G-buffer pass in cells (`t_max` in `gbuffer.wgsl`), used by
/// stylised CPU/GPU parity checks.
pub const PARITY_RANGE: f32 = 60.0;
/// Portal crossings a stylised primary ray may make (`MAX_RAY_STEPS` in `march.wgsl`), shared by
/// the stylised GPU walk, [`trace_primary_with_meshes`] and the parity checks.
pub const PARITY_MAX_STEPS: u32 = 192;
/// Primary-ray range of the physical G-buffer pass in cells ([`PHYSICAL_PRIMARY_RANGE`]).
pub const PHYSICAL_PARITY_RANGE: f32 = PHYSICAL_PRIMARY_RANGE;
/// Portal crossings a physical primary ray may make ([`PHYSICAL_MAX_RAY_STEPS`]).
pub const PHYSICAL_PARITY_MAX_STEPS: u32 = PHYSICAL_MAX_RAY_STEPS;

/// Render a top-down unfolded architectural map PNG centered on `root`.
/// Non-Euclidean overlapping sheets render translucently so impossible loops and cone rooms are clearly visible!
pub fn render_unfolded_map_png(world: &World, root: CellId, max_depth: u32, px_size: u32) -> Result<Vec<u8>, String> {
    let size = px_size.max(256);
    let mut img = AtlasImage::new(size, size);
    img.fill_rect(0, 0, size as i32, size as i32, [16, 20, 26, 255]);

    if world.is_empty() || (root as usize) >= world.len() {
        return img.encode_png();
    }

    let unfolded = unfold_all(world, root, max_depth, 1024, pass_link);
    let span = (max_depth.clamp(4, 16) as f32) * 1.4;
    let scale = (size as f32 * 0.45) / span;
    let cx = size as f32 * 0.5;
    let cy = size as f32 * 0.5;

    let to_px = |p: [f32; 2]| -> (i32, i32) {
        ((cx + (p[0] - 0.5) * scale).round() as i32, (cy - (p[1] - 0.5) * scale).round() as i32)
    };

    for u in &unfolded {
        let c = world.cell(u.cell);
        let p00 = u.to_root.point([0.0, 0.0]);
        let p11 = u.to_root.point([1.0, 1.0]);
        let (x0, y0) = to_px(p00);
        let (x1, y1) = to_px(p11);
        let lx = x0.min(x1);
        let rx = x0.max(x1);
        let ty = y0.min(y1);
        let by = y0.max(y1);

        let base_col = if c.ceil_mat == manifold_core::consts::mat::SKY {
            [55u8, 110, 165]
        } else if c.light.lit() {
            [185, 175, 130]
        } else {
            [72, 78, 90]
        };

        // Alpha-blend floor fill so overlapping non-Euclidean sheets visibly layer!
        for py in ty.max(0)..=by.min(size as i32 - 1) {
            for px in lx.max(0)..=rx.min(size as i32 - 1) {
                let idx = ((py as u32 * size + px as u32) * 4) as usize;
                img.rgba[idx] = ((img.rgba[idx] as u16 * 3 + base_col[0] as u16 * 2) / 5) as u8;
                img.rgba[idx + 1] = ((img.rgba[idx + 1] as u16 * 3 + base_col[1] as u16 * 2) / 5) as u8;
                img.rgba[idx + 2] = ((img.rgba[idx + 2] as u16 * 3 + base_col[2] as u16 * 2) / 5) as u8;
            }
        }

        // Draw walls & portals along all 4 edges
        for e in 0..4u8 {
            let edge = &c.edges[e as usize];
            if edge.kind == EdgeKind::Open && !edge.flip && edge.dz == 0.0 {
                continue;
            }
            let a = EDGE_A[e as usize];
            let t = EDGE_T[e as usize];
            let b = [a[0] + t[0], a[1] + t[1]];
            let pa = to_px(u.to_root.point(a));
            let pb = to_px(u.to_root.point(b));
            let line_col = if edge.kind == EdgeKind::Exit {
                [40, 235, 110, 255]
            } else if edge.flip {
                [235, 75, 220, 255] // Magenta highlights orientation-reversing mirror portals!
            } else if edge.kind == EdgeKind::Wall {
                [230, 235, 245, 255]
            } else {
                [85, 200, 250, 255]
            };
            draw_line(&mut img, pa.0, pa.1, pb.0, pb.1, line_col);
        }

        if u.cell == world.meta.spawn.cell && u.depth == 0 {
            let sp = to_px([world.meta.spawn.x, world.meta.spawn.y]);
            img.fill_rect(sp.0 - 3, sp.1 - 3, 7, 7, [255, 90, 60, 255]);
        }
    }

    img.encode_png()
}

/// Pure-CPU first-person ray-cast preview PNG using `manifold_core::march` (zero GPU required).
pub fn render_cpu_preview_png(world: &World, camera: &Camera, width: u32, height: u32) -> Result<Vec<u8>, String> {
    let w = width.max(32);
    let h = height.max(32);
    let mut img = AtlasImage::new(w, h);
    let aspect = w as f32 / h as f32;

    for py in 0..h {
        let ny = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
        for px in 0..w {
            let nx = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
            let dir = camera.ray(nx, ny, aspect);
            let hit = march(world, camera.cell, camera.pos, dir, 48.0, 96);
            let shade = (1.0 / (1.0 + 0.14 * hit.t)).clamp(0.1, 1.0);
            let base = match hit.surf {
                Surf::Sky => [110.0, 165.0, 230.0],
                Surf::Floor => [125.0, 120.0, 100.0],
                Surf::Ceil => [185.0, 182.0, 172.0],
                Surf::Wall => [170.0, 158.0, 118.0],
                Surf::Pillar => [135.0, 140.0, 150.0],
                Surf::ExitPanel => [50.0, 195.0, 105.0],
                Surf::Prop => [95.0, 110.0, 130.0],
                Surf::Riser | Surf::Soffit => [115.0, 115.0, 125.0],
                Surf::Miss | Surf::Void => [18.0, 20.0, 26.0],
            };
            let n_bias = 0.75 + 0.25 * hit.n[2].abs();
            let s = if hit.surf == Surf::Sky { 1.0 } else { shade * n_bias };
            img.set_px(
                px as i32,
                py as i32,
                [
                    (base[0] * s).clamp(0.0, 255.0) as u8,
                    (base[1] * s).clamp(0.0, 255.0) as u8,
                    (base[2] * s).clamp(0.0, 255.0) as u8,
                    255,
                ],
            );
        }
    }
    img.encode_png()
}

/// Primary-ray hit of [`trace_primary_with_meshes`], in the G-buffer's terms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuPrimaryHit {
    /// Surface id as the G-buffer stores it (`SURF_*` in `march.wgsl`; `11` = mesh).
    pub surf: u32,
    pub cell: CellId,
    /// Distance along the portal-unfolded ray.
    pub t: f32,
    pub portal_steps: u32,
    /// The mesh hit (`inst_idx` indexes `frame.instances`, `t` is from the hit cell's entry).
    pub mesh: Option<CpuMeshHit>,
    /// The hit is a view model, found by the camera-cell test before the world walk.
    pub view_model: bool,
}

/// [`trace_primary_with_meshes`] with the large texture array too (`large`: the registry's
/// `large_mesh_textures`, indexed by the bits under `MESH_TEX_LARGE_BIT`), for alpha cut-outs on
/// large-textured triangles. Layers are taken at full size: on a device that stores large layers
/// reduced (`Renderer::large_mesh_texture_size() < LARGE_MESH_TEX_SIZE`) cut-out edges may differ.
#[allow(clippy::too_many_arguments)]
pub fn trace_primary_with_mesh_layers<L: AsRef<[u8]>>(
    world: &World,
    frame: &MeshGpuFrame,
    textures: &[L],
    large: &[L],
    cell: CellId,
    o: [f32; 3],
    d: [f32; 3],
    t_max: f32,
) -> CpuPrimaryHit {
    trace_primary_with_mesh_layers_impl(world, frame, textures, large, cell, o, d, t_max, PARITY_MAX_STEPS, false)
}

/// Physical-mode twin of [`trace_primary_with_mesh_layers`]: walks up to `t_max` (default
/// [`PHYSICAL_PRIMARY_RANGE`]) and [`PHYSICAL_MAX_RAY_STEPS`] portal crossings, and classifies a
/// level or rising ray (`d[2] >= 0.0`) that runs out inside an open-sky cell as `SURF_SKY` (`12`) at
/// `(cell, t_total)`, otherwise far-field `SURF_MISS` (`0`) at `(cell, t_max)`.
#[allow(clippy::too_many_arguments)]
pub fn trace_primary_with_mesh_layers_physical<L: AsRef<[u8]>>(
    world: &World,
    frame: &MeshGpuFrame,
    textures: &[L],
    large: &[L],
    cell: CellId,
    o: [f32; 3],
    d: [f32; 3],
    t_max: f32,
) -> CpuPrimaryHit {
    trace_primary_with_mesh_layers_impl(world, frame, textures, large, cell, o, d, t_max, PHYSICAL_MAX_RAY_STEPS, true)
}

#[allow(clippy::too_many_arguments)]
fn trace_primary_with_mesh_layers_impl<L: AsRef<[u8]>>(
    world: &World,
    frame: &MeshGpuFrame,
    textures: &[L],
    large: &[L],
    cell: CellId,
    o: [f32; 3],
    d: [f32; 3],
    t_max: f32,
    max_steps: u32,
    physical: bool,
) -> CpuPrimaryHit {
    const SURF_MESH: u32 = 11;
    const SURF_SKY: u32 = 12;
    let miss = |cell, t, steps| CpuPrimaryHit { surf: 0, cell, t, portal_steps: steps, mesh: None, view_model: false };
    let runout = |cell, d: [f32; 3], t_total, steps| {
        // Both shading models: a level or rising ray that runs out under open sky is sky.
        if d[2] >= 0.0 && is_open_sky_cell(world.cell(cell)) {
            CpuPrimaryHit { surf: SURF_SKY, cell, t: t_total, portal_steps: steps, mesh: None, view_model: false }
        } else {
            miss(cell, t_max, steps)
        }
    };
    if (cell as usize) >= world.len() {
        return miss(cell, if physical { t_max } else { 0.0 }, 0);
    }
    if let Some(h) = cpu_ray_view_model_layers(frame, textures, large, cell, o, d) {
        return CpuPrimaryHit { surf: SURF_MESH, cell, t: h.t, portal_steps: 0, mesh: Some(h), view_model: true };
    }
    let (mut cell, mut o, mut d) = (cell, o, d);
    let (mut t_total, mut steps) = (0.0f32, 0u32);
    loop {
        let remaining = t_max - t_total;
        // This cell only (`max_steps = 0`): its nearest surface, or a miss at its exit.
        let in_cell = march(world, cell, o, d, remaining, 0);
        let t_axis = |p: f32, v: f32| {
            if v > 0.0 {
                (1.0 - p) / v
            } else if v < 0.0 {
                -p / v
            } else {
                f32::INFINITY
            }
        };
        let (tx, ty) = (t_axis(o[0], d[0]), t_axis(o[1], d[1]));
        let (t_exit, e) = if tx < ty {
            (tx.max(0.0), if d[0] > 0.0 { 0u8 } else { 2 })
        } else {
            (ty.max(0.0), if d[1] > 0.0 { 1u8 } else { 3 })
        };
        let surface_t = (in_cell.surf != Surf::Miss).then_some(in_cell.t);
        let limit = surface_t.unwrap_or(t_exit).min(remaining.max(0.0));
        if let Some(m) = cpu_ray_mesh_in_cell_layers(frame, textures, large, cell, o, d, limit) {
            return CpuPrimaryHit {
                surf: SURF_MESH,
                cell,
                t: t_total + m.t,
                portal_steps: steps,
                mesh: Some(m),
                view_model: false,
            };
        }
        if let Some(st) = surface_t {
            return CpuPrimaryHit {
                surf: crate::surf_to_gpu_id(in_cell.surf),
                cell,
                t: t_total + st,
                portal_steps: steps,
                mesh: None,
                view_model: false,
            };
        }
        if !t_exit.is_finite() || t_exit > remaining || t_total + t_exit > t_max || steps >= max_steps {
            return runout(cell, d, t_total, steps);
        }
        t_total += t_exit;
        o = [o[0] + d[0] * t_exit, o[1] + d[1] * t_exit, o[2] + d[2] * t_exit];
        let edge = &world.cell(cell).edges[e as usize];
        if !edge.linked() {
            // The world's edge: sky (12) on an open world boundary, the void (1) otherwise.
            let surf = if open_boundary_edge(world.cell(cell), e) { 12 } else { 1 };
            return CpuPrimaryHit { surf, cell, t: t_total, portal_steps: steps, mesh: None, view_model: false };
        }
        let x = xf_of(e, edge);
        let p = snap_to_edge(x.point([o[0], o[1]]), edge.to_edge);
        let v = x.dir([d[0], d[1]]);
        o = [p[0], p[1], o[2] + edge.dz];
        d = [v[0], v[1], d[2]];
        cell = edge.to;
        steps += 1;
        // Entering inside a riser, soffit or solid: the hit is on the entry plane.
        let nc = world.cell(cell);
        let back = [EDGE_N[edge.to_edge as usize][0], EDGE_N[edge.to_edge as usize][1]];
        let gap = nc.floor.at(o[0], o[1]) - o[2];
        let entry = if gap > EPS {
            // A riser, or the floor of a twist wedge (`entry_below_floor`).
            Some(entry_below_floor(world, cell, edge.to_edge, gap).0)
        } else if nc.ceil_mat != manifold_core::consts::mat::SKY && o[2] > nc.ceil.at(o[0], o[1]) + EPS {
            Some(Surf::Soffit)
        } else {
            ray_solid_at(nc, [o[0] - back[0] * EPS, o[1] - back[1] * EPS], o[2], o[2]).map(|tag| match tag {
                Tag::Slab { .. } => Surf::Wall,
                Tag::Pillar { .. } => Surf::Pillar,
                Tag::ExitPanel { .. } => Surf::ExitPanel,
                Tag::Prop { .. } => Surf::Prop,
            })
        };
        if let Some(s) = entry {
            return CpuPrimaryHit {
                surf: crate::surf_to_gpu_id(s),
                cell,
                t: t_total,
                portal_steps: steps,
                mesh: None,
                view_model: false,
            };
        }
    }
}

/// CPU twin of the G-buffer pass with mesh instances: first the view-model test in the camera's
/// cell ([`manifold_assets::cpu_ray_view_model`]: within `VIEW_MODEL_REACH`, through walls), then
/// the cell walk of [`march`] with every cell's other mesh instances tested against its nearest
/// surface ([`manifold_assets::cpu_ray_mesh_in_cell_textured`]). `textures` is the mesh texture
/// array (for alpha cutouts; `&[]` tests base alpha only). Open world boundaries
/// (`flag::OPEN_BOUNDARY`) follow `march`: no slab on an unlinked `Wall` edge on the world's edge,
/// sky (`12`) where the ray leaves through one (`open_boundary_edge`).
pub fn trace_primary_with_meshes<L: AsRef<[u8]>>(
    world: &World,
    frame: &MeshGpuFrame,
    textures: &[L],
    cell: CellId,
    o: [f32; 3],
    d: [f32; 3],
    t_max: f32,
) -> CpuPrimaryHit {
    let empty: &[L] = &[];
    trace_primary_with_mesh_layers(world, frame, textures, empty, cell, o, d, t_max)
}

fn draw_line(img: &mut AtlasImage, mut x0: i32, mut y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        img.set_px(x0, y0, col);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}
