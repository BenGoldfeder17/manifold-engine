//! Tests for R2a: six code-only fixtures, FNV-1a look hashing, determinism, CPU/GPU parity,
//! and fixture visual claims.
//!
//! Set `MANIFOLD_R2A_OUT=<dir>` to also write the six High-quality fixture PNGs from
//! `fixtures_show_what_they_claim`.

use manifold_assets::{AtlasImage, GAME_MATERIAL_FIRST, INST_FLAG_VIEWMODEL};
use manifold_core::consts::flag;
use manifold_core::validate::validate;
use manifold_render::fixtures::{
    ALL_FIXTURES, FixtureId, LOOK_SIZE, LookCase, PORTALS_ROOM_B, PORTALS_ROOM_C, fixture, fnv1a64, look_cases,
    look_config, look_hash_line, render_fixture, render_fixture_with, run_look_hashes, upload_fixture,
};
use manifold_render::test_support;
use manifold_render::{DebugView, GBufferSample, RayQuality, RenderConfig, UpscaleMode};
use std::collections::BTreeSet;

const SURF_SPRITE: u32 = 10;
const SURF_SKY: u32 = 12;

#[test]
fn fnv1a64_matches_reference_vectors() {
    assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
}

#[test]
fn fixture_names_round_trip() {
    for id in ALL_FIXTURES {
        assert_eq!(FixtureId::from_name(id.name()), Some(id));
    }
    assert_eq!(FixtureId::from_name("Room_Lights"), None);
    assert_eq!(FixtureId::from_name(""), None);
    assert_eq!(FixtureId::from_name("unknown"), None);
}

#[test]
fn fixtures_are_valid_and_built_deterministically() {
    for id in ALL_FIXTURES {
        let a = fixture(id);
        let b = fixture(id);
        let rep = validate(&a.world);
        assert!(rep.errors.is_empty(), "{}: validate errors: {:?}", id.name(), rep.errors);
        assert!((a.camera.cell as usize) < a.world.len(), "{}: camera cell out of range", id.name());

        assert_eq!(a.world, b.world, "{}: world not deterministic", id.name());
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&a.gpu_cells),
            bytemuck::cast_slice::<_, u8>(&b.gpu_cells),
            "{}: gpu_cells not deterministic",
            id.name()
        );
        let flat_a = a.meshes.to_flat();
        let flat_b = b.meshes.to_flat();
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&flat_a.tris),
            bytemuck::cast_slice::<_, u8>(&flat_b.tris),
            "{}: meshes.tris not deterministic",
            id.name()
        );
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&a.meshes.instances),
            bytemuck::cast_slice::<_, u8>(&b.meshes.instances),
            "{}: meshes.instances not deterministic",
            id.name()
        );
        assert_eq!(a.camera, b.camera, "{}: camera", id.name());
        assert_eq!(a.dynamic_lights, b.dynamic_lights, "{}: dynamic_lights", id.name());
        assert_eq!(a.flashlight, b.flashlight, "{}: flashlight", id.name());
        assert_eq!(a.sprites, b.sprites, "{}: sprites", id.name());
        assert_eq!(a.placed_decals, b.placed_decals, "{}: placed_decals", id.name());
    }

    let sun = fixture(FixtureId::CourtyardSun);
    assert!(
        sun.world.cells.iter().any(|c| c.flags & flag::OPEN_BOUNDARY != 0),
        "courtyard_sun must flag at least one OPEN_BOUNDARY cell"
    );

    let portals = fixture(FixtureId::Portals);
    let mut has_flip = false;
    let mut has_turn = false;
    let mut room_a_to_b = false;
    let mut room_a_to_c = false;
    for (ci, cell) in portals.world.cells.iter().enumerate() {
        for (e, edge) in cell.edges.iter().enumerate() {
            if edge.linked() {
                if edge.flip {
                    has_flip = true;
                }
                if edge.to_edge != ((e as u8 + 2) % 4) {
                    has_turn = true;
                }
                if ci < 9 {
                    if PORTALS_ROOM_B.contains(&edge.to) {
                        room_a_to_b = true;
                    }
                    if PORTALS_ROOM_C.contains(&edge.to) {
                        room_a_to_c = true;
                    }
                }
            }
        }
    }
    assert!(has_flip, "portals must contain a mirrored link");
    assert!(has_turn, "portals must contain a rotated link");
    assert!(room_a_to_b, "room A must link into PORTALS_ROOM_B");
    assert!(room_a_to_c, "room A must link into PORTALS_ROOM_C");

    let mats = fixture(FixtureId::Materials);
    assert!(
        mats.world.cells.iter().any(|c| c.floor_mat >= GAME_MATERIAL_FIRST),
        "materials must use a game material id >= GAME_MATERIAL_FIRST"
    );
    assert_ne!(mats.registry.custom_pbr_slots[130], u32::MAX, "slot 130 override must be set");

    let meshes = fixture(FixtureId::Meshes);
    assert!(meshes.meshes.instances.len() >= 8, "meshes must have at least 8 instances");
    let vm_count = meshes.meshes.instances.iter().filter(|i| i.meta[2] & INST_FLAG_VIEWMODEL != 0).count();
    assert_eq!(vm_count, 1, "meshes must have exactly 1 view-model instance");

    let dyn_fx = fixture(FixtureId::Dynamic);
    assert_eq!(dyn_fx.dynamic_lights.len(), 2);
    assert_eq!(dyn_fx.sprites.len(), 4);
}

#[test]
fn look_case_list_is_fixed() {
    let all = look_cases(None);
    assert_eq!(all.len(), 78);
    for id in ALL_FIXTURES {
        assert_eq!(all.iter().filter(|c| c.fixture == id).count(), 13);
    }
    assert_eq!(
        all[0],
        LookCase {
            fixture: FixtureId::RoomLights,
            quality: RayQuality::Off,
            view: DebugView::None,
            upscale: UpscaleMode::Bilinear,
            frames: 1,
        }
    );
    assert_eq!(
        *all.last().unwrap(),
        LookCase {
            fixture: FixtureId::Dynamic,
            quality: RayQuality::High,
            view: DebugView::None,
            upscale: UpscaleMode::TsrRcas,
            frames: 4,
        }
    );
    let portals = look_cases(Some(FixtureId::Portals));
    assert_eq!(portals.len(), 13);
    assert!(portals.iter().all(|c| c.fixture == FixtureId::Portals));
}

fn mean_rgba8_luma(rgba: &[u8]) -> f64 {
    let mut sum = 0.0f64;
    let px = rgba.as_chunks::<4>().0;
    for &[r, g, b, _] in px {
        sum += 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
    }
    sum / px.len().max(1) as f64
}

#[test]
fn fixtures_show_what_they_claim() {
    let Some(ctx) = test_support::gpu_context_or_skip("fixtures_show_what_they_claim") else { return };
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: LOOK_SIZE,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    let save_dir = std::env::var_os("MANIFOLD_R2A_OUT").map(std::path::PathBuf::from);
    if let Some(dir) = &save_dir {
        std::fs::create_dir_all(dir).expect("create MANIFOLD_R2A_OUT");
    }

    for id in ALL_FIXTURES {
        let f = fixture(id);
        let mut r = test_support::renderer_for(&ctx, cfg);
        upload_fixture(&ctx, &mut r, &f);
        let frame = render_fixture_with(&ctx, &mut r, &f, 1);
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer readback");
        let n = gb.samples.len() as f64;

        if let Some(dir) = &save_dir {
            let img = AtlasImage { width: frame.width, height: frame.height, rgba: frame.rgba.clone() };
            std::fs::write(dir.join(format!("{}.png", id.name())), img.encode_png().unwrap()).unwrap();
        }

        let luma = mean_rgba8_luma(&frame.rgba);
        assert!((8.0..=240.0).contains(&luma), "{}: mean RGBA8 luminance {luma:.2} out of [8, 240]", id.name());

        let wall_frac = gb.samples.iter().filter(|s| s.surf == GBufferSample::SURF_WALL).count() as f64 / n;
        let floor_frac = gb.samples.iter().filter(|s| s.surf == GBufferSample::SURF_FLOOR).count() as f64 / n;

        match id {
            FixtureId::RoomLights => {
                assert!(wall_frac > 0.02, "room_lights wall_frac={wall_frac:.4}");
                assert!(floor_frac > 0.02, "room_lights floor_frac={floor_frac:.4}");
            }
            FixtureId::CourtyardSun => {
                let sky_frac = gb.samples.iter().filter(|s| s.surf == SURF_SKY).count() as f64 / n;
                assert!(sky_frac > 0.05, "courtyard_sun sky_frac={sky_frac:.4}");
                assert!(floor_frac > 0.10, "courtyard_sun floor_frac={floor_frac:.4}");
            }
            FixtureId::Portals => {
                assert!(wall_frac > 0.02, "portals wall_frac={wall_frac:.4}");
                assert!(floor_frac > 0.02, "portals floor_frac={floor_frac:.4}");
                let b_frac = gb.samples.iter().filter(|s| PORTALS_ROOM_B.contains(&s.cell)).count() as f64 / n;
                let c_frac = gb.samples.iter().filter(|s| PORTALS_ROOM_C.contains(&s.cell)).count() as f64 / n;
                let mir_frac = gb.samples.iter().filter(|s| s.mirrored).count() as f64 / n;
                assert!(b_frac > 0.01, "portals room B frac={b_frac:.4}");
                assert!(c_frac > 0.01, "portals room C frac={c_frac:.4}");
                assert!(mir_frac > 0.01, "portals mirrored frac={mir_frac:.4}");
            }
            FixtureId::Meshes => {
                assert!(wall_frac > 0.02, "meshes wall_frac={wall_frac:.4}");
                assert!(floor_frac > 0.02, "meshes floor_frac={floor_frac:.4}");
                let mut hit_insts = BTreeSet::new();
                let mut saw_vm = false;
                for s in &gb.samples {
                    if let Some((inst, _)) = s.mesh_hit() {
                        hit_insts.insert(inst);
                        if gb.instances[inst as usize].meta[2] & INST_FLAG_VIEWMODEL != 0 {
                            saw_vm = true;
                        }
                    }
                }
                assert!(hit_insts.len() >= 5, "meshes hit only {} distinct instances", hit_insts.len());
                assert!(saw_vm, "meshes view model not hit in G-buffer");
            }
            FixtureId::Materials => {
                let game_floor_px = gb
                    .samples
                    .iter()
                    .filter(|s| {
                        s.surf == GBufferSample::SURF_FLOOR
                            && (s.cell as usize) < f.world.len()
                            && f.world.cell(s.cell).floor_mat >= GAME_MATERIAL_FIRST
                    })
                    .count();
                assert!(game_floor_px > 0, "materials: no floor pixels in a cell with floor_mat >= 128");
            }
            FixtureId::Dynamic => {
                let sprite_frac = gb.samples.iter().filter(|s| s.surf == SURF_SPRITE).count() as f64 / n;
                assert!(sprite_frac > 0.005, "dynamic sprite_frac={sprite_frac:.4}");
            }
        }
    }
}

#[test]
fn every_fixture_agrees_with_the_cpu_tracer() {
    let Some(ctx) = test_support::gpu_context_or_skip("every_fixture_agrees_with_the_cpu_tracer") else { return };
    let cfg = RenderConfig {
        quality: RayQuality::High,
        upscale_mode: UpscaleMode::Bilinear,
        output_size: LOOK_SIZE,
        debug_view: DebugView::None,
        ..RenderConfig::default()
    };
    for id in ALL_FIXTURES {
        let f = fixture(id);
        let mut r = test_support::renderer_for(&ctx, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &f.gpu_cells);
        let rep = r.check_cpu_gpu_parity(&ctx.device, &ctx.queue, &f.world, f.camera);
        assert!(
            rep.agreement_ratio >= 0.99995,
            "{}: CPU/GPU parity {:.4}% ({}/{})",
            id.name(),
            rep.agreement_ratio * 100.0,
            rep.matching_pixels,
            rep.total_pixels
        );
    }
}

#[test]
fn look_hashes_are_reproducible() {
    let Some(ctx) = test_support::gpu_context_or_skip("look_hashes_are_reproducible") else { return };
    let run1 = run_look_hashes(&ctx, None);
    let run2 = run_look_hashes(&ctx, None);
    assert_eq!(run1.len(), 78);
    assert_eq!(run1, run2, "two full look-hashes runs differed");

    for line in &run1 {
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts.len(), 8, "unexpected line format: {line}");
        assert_eq!(parts[1], "stylised", "line: {line}");
        assert!(parts[6].starts_with("rgba=") && parts[6].len() == 21, "line: {line}");
        assert!(parts[7].starts_with("resolved=") && parts[7].len() == 25, "line: {line}");
    }

    let cases = look_cases(None);
    for target in [
        LookCase {
            fixture: FixtureId::Portals,
            quality: RayQuality::Ultra,
            view: DebugView::None,
            upscale: UpscaleMode::Bilinear,
            frames: 1,
        },
        LookCase {
            fixture: FixtureId::Meshes,
            quality: RayQuality::High,
            view: DebugView::None,
            upscale: UpscaleMode::TsrRcas,
            frames: 4,
        },
    ] {
        let idx = cases.iter().position(|&c| c == target).expect("target in look_cases");
        let f = fixture(target.fixture);
        let solo = render_fixture(&ctx, &f, look_config(&target), target.frames);
        let solo_line = look_hash_line(&target, &solo);
        assert_eq!(solo_line, run1[idx], "standalone render differed from full run for {target:?}");
    }
}

#[test]
fn different_inputs_give_different_hashes() {
    let Some(ctx) = test_support::gpu_context_or_skip("different_inputs_give_different_hashes") else { return };
    let f = fixture(FixtureId::RoomLights);
    let off = render_fixture(
        &ctx,
        &f,
        look_config(&LookCase {
            fixture: FixtureId::RoomLights,
            quality: RayQuality::Off,
            view: DebugView::None,
            upscale: UpscaleMode::Bilinear,
            frames: 1,
        }),
        1,
    );
    let ultra = render_fixture(
        &ctx,
        &f,
        look_config(&LookCase {
            fixture: FixtureId::RoomLights,
            quality: RayQuality::Ultra,
            view: DebugView::None,
            upscale: UpscaleMode::Bilinear,
            frames: 1,
        }),
        1,
    );
    let albedo = render_fixture(
        &ctx,
        &f,
        look_config(&LookCase {
            fixture: FixtureId::RoomLights,
            quality: RayQuality::High,
            view: DebugView::Albedo,
            upscale: UpscaleMode::Bilinear,
            frames: 1,
        }),
        1,
    );
    let normal = render_fixture(
        &ctx,
        &f,
        look_config(&LookCase {
            fixture: FixtureId::RoomLights,
            quality: RayQuality::High,
            view: DebugView::Normal,
            upscale: UpscaleMode::Bilinear,
            frames: 1,
        }),
        1,
    );
    let high_none = render_fixture(
        &ctx,
        &f,
        look_config(&LookCase {
            fixture: FixtureId::RoomLights,
            quality: RayQuality::High,
            view: DebugView::None,
            upscale: UpscaleMode::Bilinear,
            frames: 1,
        }),
        1,
    );

    assert_ne!(fnv1a64(&off.rgba), fnv1a64(&ultra.rgba));
    assert_ne!(fnv1a64(&off.resolved), fnv1a64(&ultra.resolved));
    assert_ne!(fnv1a64(&albedo.rgba), fnv1a64(&high_none.rgba));
    assert_ne!(fnv1a64(&normal.rgba), fnv1a64(&high_none.rgba));
}
