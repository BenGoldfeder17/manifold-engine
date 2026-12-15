//! CPU tests for probe geometry, atlas layout, ray directions, SH projection, material means,
//! update schedule, and environment uniform constants (R24a1).

use bytemuck::Zeroable;
use manifold_assets::{AssetRegistry, AtlasImage, MaterialOverride, bake_pbr_texture_maps, builtin_material_defs};
use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{GpuCell, LightBake, pack_cells};
use manifold_core::world::{EdgeKind, LevelMeta};
use manifold_render::env::build_env_uniforms;
use manifold_render::probes::{
    MATERIAL_MEAN_BAKE_SIZE, PROBE_HYSTERESIS, PROBE_NEAR_DEPTH, PROBE_NEAR_MAX, PROBE_RAMP_FULL, PROBE_RAYS,
    PROBE_ROUND_ROBIN, PROBE_SCALE, PROBE_TEXELS, PROBE_TOP_CELLS, PROBE_VIS_SOFTNESS, PROBES_PER_CELL,
    ProbeAtlasLayout, ProbeSchedule, material_means, probe_blend_constant, probe_position, probe_ray_dir,
    sh_irradiance,
};
use manifold_render::{FrameScene, RenderConfig, ShadingModel, light_shader_source_for, probe_shader_source};
use std::collections::{BTreeSet, VecDeque};
use std::f32::consts::PI;

fn srgb_eotf(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[test]
fn atlas_layout_sizes() {
    let l0 = ProbeAtlasLayout::for_cells(0, 8192);
    assert_eq!(l0.extent(), (16, 5));
    assert_eq!(l0.capacity, 0);

    let l7 = ProbeAtlasLayout::for_cells(7, 8192);
    assert_eq!(l7.extent(), (112, 5));
    assert_eq!(l7.capacity, 7);

    let l1100 = ProbeAtlasLayout::for_cells(1100, 8192);
    assert_eq!(l1100.extent(), (8192, 15));
    assert_eq!(l1100.bytes(), 983_040);

    let l64k = ProbeAtlasLayout::for_cells(65_536, 8192);
    assert_eq!(l64k.extent(), (8192, 640));
    assert_eq!(l64k.bytes(), 41_943_040);
    assert_eq!(l64k.capacity, 65_536);

    let l900k = ProbeAtlasLayout::for_cells(900_000, 8192);
    assert_eq!(l900k.capacity, 838_656);

    let l2048 = ProbeAtlasLayout::for_cells(65_536, 2048);
    assert_eq!(l2048.width_cells, 128);
    assert_eq!(l2048.capacity, 52_352);
}

#[test]
fn texel_addresses_are_unique_and_in_bounds() {
    let layout = ProbeAtlasLayout::for_cells(1100, 8192);
    let (w, h) = layout.extent();
    let mut seen = vec![false; (w * h) as usize];
    for c in 0..1100 {
        for p in 0..PROBES_PER_CELL {
            for k in 0..PROBE_TEXELS {
                let (x, y) = layout.texel(c, p, k).unwrap_or_else(|| panic!("missing texel ({c}, {p}, {k})"));
                assert!(x < w && y < h, "out of bounds ({x}, {y}) for extent ({w}, {h})");
                let idx = (y * w + x) as usize;
                assert!(!seen[idx], "duplicate texel ({x}, {y})");
                seen[idx] = true;
            }
        }
    }
    assert_eq!(layout.texel(1100, 0, 0), None);
    assert_eq!(layout.texel(0, 16, 0), None);
    assert_eq!(layout.texel(0, 0, 5), None);
}

#[test]
fn probe_positions_follow_floor_ceiling_and_top() {
    let mut c = GpuCell::zeroed();
    c.floor = [0.0, 0.0, 0.0, 0.0];
    c.ceil = [1.5, 0.0, 0.0, 0.0];

    let want_z = [0.15f32, 0.55, 0.95, 1.35];
    for (layer, &z) in want_z.iter().enumerate() {
        let p = probe_position(&c, (layer as u32) * 4, PROBE_TOP_CELLS);
        assert!((p[0] - 0.25).abs() < 1.0e-5);
        assert!((p[1] - 0.25).abs() < 1.0e-5);
        assert!((p[2] - z).abs() < 1.0e-5, "layer {layer}: got {} want {z}", p[2]);
    }
    let p3 = probe_position(&c, 3, PROBE_TOP_CELLS);
    assert!((p3[0] - 0.75).abs() < 1.0e-5);
    assert!((p3[1] - 0.75).abs() < 1.0e-5);

    c.ceil = [20.0, 0.0, 0.0, 0.0];
    let want_tall = [0.15f32, 2.1, 4.05, 6.0];
    for (layer, &z) in want_tall.iter().enumerate() {
        let p = probe_position(&c, (layer as u32) * 4, 6.0);
        assert!((p[2] - z).abs() < 1.0e-5, "tall layer {layer}: got {} want {z}", p[2]);
    }

    c.floor = [0.0, 0.2, 0.0, 0.0];
    c.ceil = [1.5, 0.0, 0.0, 0.0];
    let p_slope = probe_position(&c, 0, PROBE_TOP_CELLS);
    assert!((p_slope[2] - 0.10).abs() < 1.0e-5, "sloped floor probe 0: got {}", p_slope[2]);

    c.floor = [0.0, 0.0, 0.0, 0.0];
    c.ceil = [0.2, 0.0, 0.0, 0.0];
    for layer in 0..4u32 {
        let p = probe_position(&c, layer * 4, PROBE_TOP_CELLS);
        assert!((p[2] - 0.1).abs() < 1.0e-5, "thin cell layer {layer}: got {}", p[2]);
    }
}

#[test]
fn ray_directions_are_a_rotated_cube() {
    const Y0: f32 = 0.282_095;
    const Y1: f32 = 0.488_603;
    let mut checked = 0usize;
    for cell in 0..25u32 {
        for probe in 0..8u32 {
            for frame in 0..5u32 {
                let mut dirs = [[0.0f32; 3]; 8];
                for (r, d) in dirs.iter_mut().enumerate() {
                    *d = probe_ray_dir(cell, probe, r as u32, frame);
                    let len = dot3(*d, *d).sqrt();
                    assert!((len - 1.0).abs() < 1.0e-5, "non-unit dir {d:?} len {len}");
                }
                for r in 0..8usize {
                    let opp = dirs[7 - r];
                    for k in 0..3 {
                        assert!((dirs[r][k] + opp[k]).abs() < 1.0e-5, "ray {r} not opposite to {}", 7 - r);
                    }
                    for bit in [1usize, 2, 4] {
                        let d = dot3(dirs[r], dirs[r ^ bit]);
                        assert!((d - 1.0 / 3.0).abs() < 1.0e-4, "adjacent cube dot {d}");
                    }
                }
                for axis in 0..3usize {
                    for sign in [1.0f32, -1.0] {
                        let pos = dirs.iter().filter(|d| d[axis] * sign > 0.0).count();
                        assert!(pos >= 3, "axis {axis} sign {sign}: only {pos} positive rays");
                    }
                }
                let mut gram = [[0.0f32; 4]; 4];
                let scale = 4.0 * PI / PROBE_RAYS as f32;
                for d in &dirs {
                    let b = [Y0, Y1 * d[0], Y1 * d[1], Y1 * d[2]];
                    for i in 0..4 {
                        for j in 0..4 {
                            gram[i][j] += scale * b[i] * b[j];
                        }
                    }
                }
                for (i, row) in gram.iter().enumerate() {
                    for (j, &val) in row.iter().enumerate() {
                        let want = if i == j { 1.0 } else { 0.0 };
                        assert!((val - want).abs() < 1.0e-4, "gram[{i}][{j}] = {val} want {want}");
                    }
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 1000);
    assert_ne!(probe_ray_dir(7, 3, 0, 0), probe_ray_dir(7, 3, 0, 1));
}

#[test]
fn sh_irradiance_of_constant_and_linear_fields() {
    const Y0: f32 = 0.282_095;
    const Y1: f32 = 0.488_603;
    let project = |f: fn([f32; 3]) -> f32| -> [f32; 4] {
        let mut sh = [0.0f32; 4];
        let w = 4.0 * PI / PROBE_RAYS as f32;
        for r in 0..PROBE_RAYS {
            let d = probe_ray_dir(11, 5, r, 17);
            let l = f(d);
            sh[0] += w * l * Y0;
            sh[1] += w * l * Y1 * d[0];
            sh[2] += w * l * Y1 * d[1];
            sh[3] += w * l * Y1 * d[2];
        }
        sh
    };

    let sh_const = project(|_| 1.0);
    for n in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.577_350_27, -0.577_350_27, 0.577_350_27],
    ] {
        let e = sh_irradiance(sh_const, n);
        assert!((e - PI).abs() < 1.0e-4, "const irradiance at {n:?}: got {e} want {PI}");
    }

    let sh_lin = project(|d| 1.0 + 0.5 * d[2]);
    let e_pos = sh_irradiance(sh_lin, [0.0, 0.0, 1.0]);
    let e_neg = sh_irradiance(sh_lin, [0.0, 0.0, -1.0]);
    assert!((e_pos - (PI + PI / 3.0)).abs() < 1.0e-3, "E(+z)={e_pos}");
    assert!((e_neg - (PI - PI / 3.0)).abs() < 1.0e-3, "E(-z)={e_neg}");
}

#[test]
fn material_means_match_the_baked_maps() {
    let reg = AssetRegistry::empty();
    let means = material_means(&reg);
    let defs = builtin_material_defs();

    for id in [mat::CONCRETE, mat::WOOD_PLANKS, mat::BRUSHED_STEEL] {
        let def = defs.iter().find(|d| d.id == id).expect("builtin material def");
        let maps = bake_pbr_texture_maps(def, MATERIAL_MEAN_BAKE_SIZE);
        let n = (MATERIAL_MEAN_BAKE_SIZE * MATERIAL_MEAN_BAKE_SIZE) as usize;
        let (mut r, mut g, mut b, mut rough) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let o = i * 4;
            r += f64::from(srgb_eotf(maps.albedo_rgba[o] as f32 / 255.0));
            g += f64::from(srgb_eotf(maps.albedo_rgba[o + 1] as f32 / 255.0));
            b += f64::from(srgb_eotf(maps.albedo_rgba[o + 2] as f32 / 255.0));
            rough += f64::from(maps.orm_rgba[o + 1] as f32 / 255.0);
        }
        let inv = 1.0 / n as f64;
        let want = [(r * inv) as f32, (g * inv) as f32, (b * inv) as f32, (rough * inv) as f32];
        let got = means[id as usize];
        for k in 0..4 {
            assert!((got[k] - want[k]).abs() < 1.0e-5, "id {id} ch {k}: got {} want {}", got[k], want[k]);
        }
    }

    assert_eq!(means[128], means[127]);
    assert_eq!(means[254], means[127]);
    assert_eq!(means[255], [0.0; 4]);
    for (id, m) in means.iter().enumerate().take(255) {
        for (ch, &v) in m.iter().enumerate().take(3) {
            assert!(v > 0.0 && v < 1.0, "id {id} ch {ch} out of (0, 1): {v}");
        }
        assert!(m[3] > 0.0 && m[3] <= 1.0, "id {id} rough out of (0, 1]: {}", m[3]);
    }
}

#[test]
fn override_layers_set_the_mean() {
    let mut reg = AssetRegistry::empty();
    let baseline = material_means(&reg)[5];

    let rgba = [128u8, 128, 128, 255].repeat(64 * 64);
    reg.set_material_override(5, MaterialOverride::new(AtlasImage { width: 64, height: 64, rgba }))
        .expect("set override 5");

    let slot = reg.custom_pbr_slots[5] as usize;
    let orm = &reg.custom_pbr_layers[slot + 2];
    let orm_texels = orm.len() / 4;
    let want_rough =
        (orm.as_chunks::<4>().0.iter().map(|px| f64::from(px[1]) / 255.0).sum::<f64>() / orm_texels as f64) as f32;

    let overridden = material_means(&reg)[5];
    for (ch, &v) in overridden.iter().enumerate().take(3) {
        assert!((v - 0.2158).abs() < 2.0e-3, "ch {ch}: got {v} want ~0.2158");
    }
    assert!((overridden[3] - want_rough).abs() < 1.0e-3, "override rough: got {} want {want_rough}", overridden[3]);

    assert!(reg.clear_material_override(5));
    assert_eq!(material_means(&reg)[5], baseline);

    // Re-set then drop custom_pbr_layers so the slot points past the end -> falls back to built-in.
    let rgba2 = [128u8, 128, 128, 255].repeat(64 * 64);
    reg.set_material_override(5, MaterialOverride::new(AtlasImage { width: 64, height: 64, rgba: rgba2 }))
        .expect("re-set override 5");
    reg.custom_pbr_layers.clear();
    assert_eq!(material_means(&reg)[5], baseline);
}

#[test]
fn schedule_near_cells_then_round_robin() {
    let mut wb = WorldBuilder::new();
    let p = wb.grid(30, 30);
    let world = wb.finish(LevelMeta::default());
    let n = world.len();
    assert_eq!(n, 900);
    let packed = pack_cells(&world, &LightBake::flat(n, 0.5));
    let centre = p.at(15, 15);

    // Reference BFS distances from `centre`.
    let mut dist = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    dist[centre as usize] = 0;
    q.push_back(centre);
    while let Some(c) = q.pop_front() {
        let d = dist[c as usize];
        for e in 0..4 {
            let to = packed[c as usize].e_to[e];
            let kind = (packed[c as usize].e_info[e] >> 8) & 0xFF;
            if to != u32::MAX
                && kind != EdgeKind::Wall as u32
                && kind != EdgeKind::Exit as u32
                && dist[to as usize] == u32::MAX
            {
                dist[to as usize] = d + 1;
                q.push_back(to);
            }
        }
    }

    let mut sched = ProbeSchedule::default();
    sched.reset(&packed);
    let plan1 = sched.plan(centre, n as u32);
    assert_eq!(plan1.cells.len(), PROBE_NEAR_MAX + PROBE_ROUND_ROBIN);
    assert_eq!(plan1.cells[0], centre);

    let near = &plan1.cells[..PROBE_NEAR_MAX];
    let near_set: BTreeSet<u32> = near.iter().copied().collect();
    assert_eq!(near_set.len(), PROBE_NEAR_MAX);
    let mut prev_d = 0u32;
    for &c in near {
        let d = dist[c as usize];
        assert!(d >= prev_d, "BFS distances decreased: {d} < {prev_d}");
        assert!(d <= PROBE_NEAR_DEPTH, "cell {c} exceeds depth {PROBE_NEAR_DEPTH}: {d}");
        prev_d = d;
    }

    let rr = &plan1.cells[PROBE_NEAR_MAX..];
    assert_eq!(rr.len(), PROBE_ROUND_ROBIN);
    let rr_set: BTreeSet<u32> = rr.iter().copied().collect();
    assert_eq!(rr_set.len(), PROBE_ROUND_ROBIN);
    assert!(rr.iter().all(|c| !near_set.contains(c)));

    assert_eq!(plan1.groups.len(), 1);
    assert_eq!(plan1.groups[0].first, 0);
    assert_eq!(plan1.groups[0].count, (PROBE_NEAR_MAX + PROBE_ROUND_ROBIN) as u32);
    assert_eq!(plan1.groups[0].blend, 0.0);
    assert_eq!(plan1.rr_first, 0);

    // Count how many cells round-robin examined in plan 1.
    let mut expected_examined = 0u32;
    let mut added = 0usize;
    while added < PROBE_ROUND_ROBIN && expected_examined < n as u32 {
        if !near_set.contains(&expected_examined) {
            added += 1;
        }
        expected_examined += 1;
    }

    sched.commit(&plan1);
    let plan2 = sched.plan(centre, n as u32);
    assert_eq!(plan2.rr_first, expected_examined);
    assert_eq!(plan2.groups.len(), 2);
    assert_eq!(plan2.groups[0].first, 0);
    assert_eq!(plan2.groups[0].count, PROBE_ROUND_ROBIN as u32);
    assert_eq!(plan2.groups[0].blend, 0.0);
    assert_eq!(plan2.groups[1].first, PROBE_ROUND_ROBIN as u32);
    assert_eq!(plan2.groups[1].count, PROBE_NEAR_MAX as u32);
    assert!((plan2.groups[1].blend - 0.5).abs() < 1.0e-6);
}

#[test]
fn schedule_respects_walls_and_portals() {
    // Buffer patch absorbs round-robin cells so the near list is isolated cleanly.
    let run_case = |kind: EdgeKind, flip: bool| -> Vec<u32> {
        let mut wb = WorldBuilder::new();
        let _pad = wb.grid(20, 10); // cells 0..200
        let ra = wb.grid(3, 3); // cells 200..209
        let rb = wb.grid(3, 3); // cells 209..218
        wb.link_ex(ra.at(2, 1), 0, rb.at(0, 1), 2, kind, flip, 0.0);
        let world = wb.finish(LevelMeta::default());
        let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
        let mut sched = ProbeSchedule::default();
        sched.reset(&packed);
        let plan = sched.plan(ra.at(1, 1), world.len() as u32);
        plan.cells
    };

    let walled = run_case(EdgeKind::Wall, false);
    assert_eq!(walled.len(), 9 + PROBE_ROUND_ROBIN);
    let near_walled: BTreeSet<u32> = walled[..9].iter().copied().collect();
    assert_eq!(near_walled, (200..209).collect::<BTreeSet<u32>>());
    assert!(walled.iter().all(|&c| !(209..218).contains(&c)));

    let portaled = run_case(EdgeKind::Door, true);
    assert_eq!(portaled.len(), 18 + PROBE_ROUND_ROBIN);
    let near_portaled: BTreeSet<u32> = portaled[..18].iter().copied().collect();
    assert_eq!(near_portaled, (200..218).collect::<BTreeSet<u32>>());
}

#[test]
fn ramp_reaches_hysteresis_at_33() {
    assert_eq!(probe_blend_constant(0), 0.0);
    assert_eq!(probe_blend_constant(1), 0.5);
    assert!((probe_blend_constant(32) - 32.0 / 33.0).abs() < 1.0e-6);
    assert_eq!(probe_blend_constant(33), PROBE_HYSTERESIS);
    assert_eq!(probe_blend_constant(255), PROBE_HYSTERESIS);

    let mut wb = WorldBuilder::new();
    let p = wb.grid(2, 2);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));
    let mut sched = ProbeSchedule::default();
    sched.reset(&packed);
    for _ in 0..40 {
        let plan = sched.plan(p.at(0, 0), world.len() as u32);
        sched.commit(&plan);
    }
    assert_eq!(sched.updates(p.at(0, 0)), PROBE_RAMP_FULL);
    assert_eq!(PROBE_RAMP_FULL, 33);
}

#[test]
fn reset_and_bad_input() {
    let mut wb = WorldBuilder::new();
    let p = wb.grid(30, 30);
    let world = wb.finish(LevelMeta::default());
    let packed = pack_cells(&world, &LightBake::flat(world.len(), 0.5));

    let mut sched = ProbeSchedule::default();
    let g0 = sched.generation();
    sched.reset(&packed);
    let g1 = sched.generation();
    assert!(g1 > g0);
    let plan = sched.plan(p.at(0, 0), world.len() as u32);
    sched.commit(&plan);
    assert_eq!(sched.updates(p.at(0, 0)), 1);

    sched.reset(&packed);
    assert!(sched.generation() > g1);
    assert_eq!(sched.updates(p.at(0, 0)), 0);

    // Camera outside world: round-robin cells only.
    let rr_only = sched.plan(u32::MAX, world.len() as u32);
    assert_eq!(rr_only.cells.len(), PROBE_ROUND_ROBIN);
    assert_eq!(rr_only.cells[0], 0);

    // Capacity cap: only cells < 10.
    let capped = sched.plan(p.at(15, 15), 10);
    assert!(!capped.cells.is_empty());
    assert!(capped.cells.iter().all(|&c| c < 10));

    // Empty world: empty plans.
    sched.reset(&[]);
    assert_eq!(sched.cell_count(), 0);
    let empty = sched.plan(0, 100);
    assert!(empty.cells.is_empty());
    assert!(empty.groups.is_empty());
}

#[test]
fn env_probe_block_carries_the_constants() {
    let scene = FrameScene::default();
    let cfg = RenderConfig::default();

    let phys = build_env_uniforms(&scene, &cfg, true, None);
    assert_eq!(phys.probe, [PROBE_SCALE, PROBE_HYSTERESIS, PROBE_VIS_SOFTNESS, PROBE_TOP_CELLS]);
    assert_eq!(phys.probe_grid, [0; 4]);

    let styl = build_env_uniforms(&scene, &cfg, false, None);
    assert_eq!(styl.probe, [0.0; 4]);
    assert_eq!(styl.probe_grid, [0; 4]);

    assert_eq!(PROBE_SCALE, 0.015_625);
    assert!(
        include_str!("../src/light_phys.wgsl").contains("const PROBE_SCALE: f32 = 0.015625;"),
        "light_phys.wgsl PROBE_SCALE must match Rust PROBE_SCALE"
    );
}

#[test]
fn probe_module_still_validates() {
    let probe_src = probe_shader_source();
    let light_src = light_shader_source_for(ShadingModel::Physical);

    for (name, src) in [("probe", &probe_src), ("light:physical", &light_src)] {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name} parse error:\n{e}"));
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
        validator.validate(&module).unwrap_or_else(|e| panic!("{name} validation error:\n{e:?}"));
    }

    assert!(probe_src.contains("fn cell_surface_sample"));
    assert!(probe_src.contains("fn probe_ray_dir"));
    assert!(!probe_src.contains("evaluate_material"));
    assert!(light_src.contains("fn probe_pos"));
}
