//! Issue 162 (GPU): a stand-in only secondary rays see, a stand-in hidden from the camera only,
//! and per-material ray masks.

use crate::foliage_scene::{registry_with, sun_sky};
use manifold_assets::bvh::RayMask;
use manifold_assets::starter::MeshPlacement;
use manifold_assets::{CoordSpace, MeshAsset, MeshMaterial, MeshNode, PartBuilder};
use manifold_core::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::{Camera, PostEffectsState};
use manifold_core::world::{LevelMeta, Pose, SkySettings};
use manifold_render::test_support::{gpu_context_or_skip, render_frames, renderer_for};
use manifold_render::{FrameScene, GBufferSample, QualityPreset, RayQuality, RenderConfig, ShadingModel, UpscaleMode};

fn bright_box(id: &str, material: Option<MeshMaterial>) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.add_box([-0.60, -0.60, 0.0], [0.60, 0.60, 0.9], [1.0, 0.95, 0.55, 1.0], 0.6, 8.0);
    let mut part = pb.finish();
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    if material.is_some() {
        part.surface.material = 1;
    }
    let mesh = MeshAsset::finish_full(id, "test", id, CoordSpace::ManifoldZUp, nodes, vec![part], vec![], vec![], 0.9);
    match material {
        Some(m) => mesh.with_materials(vec![m]),
        None => mesh,
    }
}

fn srgb_luma(rgba: &[u8], idx: usize) -> f32 {
    let o = idx * 4;
    0.2126 * (rgba[o] as f32 / 255.0) + 0.7152 * (rgba[o + 1] as f32 / 255.0) + 0.0722 * (rgba[o + 2] as f32 / 255.0)
}

/// Mean luma of `img` over the pixel indices `px`.
fn mean(img: &[u8], px: &[usize]) -> f64 {
    px.iter().map(|&i| srgb_luma(img, i) as f64).sum::<f64>() / px.len().max(1) as f64
}

#[test]
fn stand_ins_are_seen_by_exactly_their_rays() {
    let _gpu = crate::gpu_lock();
    let Some(ctx) = gpu_context_or_skip("stand_ins_are_seen_by_exactly_their_rays") else { return };
    // Sun from +Y: the box's shadow falls toward -Y, off the camera's sightline, while the glossy
    // floor in front of the bright box reflects it.
    let el = 55.0_f32.to_radians();
    let sky = SkySettings {
        sun_dir: [0.0, el.cos(), el.sin()],
        zenith_color: [0.06, 0.08, 0.12],
        horizon_color: [0.10, 0.12, 0.16],
        ..sun_sky()
    };
    let mut b = WorldBuilder::new();
    let patch = b.euclidean_room(12, 12, 0.0, 10.0, mat::MARBLE_WHITE, mat::CONCRETE, mat::SKY, true, 0);
    b.open_boundary(&patch);
    let world = b.finish(LevelMeta { name: "glossy yard".into(), sky, fog_density: 0.0, ..LevelMeta::default() });

    let no_shadow_mat = MeshMaterial { name: "m".into(), casts_shadow: false, ..MeshMaterial::default() };
    let no_secondary_mat = MeshMaterial { name: "m".into(), visible_to_secondary: false, ..MeshMaterial::default() };
    let reg = registry_with(vec![
        bright_box("box", None),
        bright_box("box_no_shadow_mat", Some(no_shadow_mat)),
        bright_box("box_no_secondary_mat", Some(no_secondary_mat)),
    ]);
    let cam = Camera {
        cell: patch.at(2, 6),
        pos: [0.5, 0.5, 1.4],
        yaw: 0.0,
        pitch: -0.26,
        fov_y: 64.0_f32.to_radians(),
        ..Camera::default()
    };
    let pose = Pose::new(patch.at(6, 6), 0.5, 0.5, 0.0);
    let cfg = RenderConfig {
        shading: ShadingModel::Stylised,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: (256, 144),
        quality: RayQuality::High,
        ..RenderConfig::default()
    };
    let mut r = renderer_for(&ctx, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(&world, &LightBake::flat(world.len(), 0.25)));
    r.upload_mesh_assets(&ctx.device, &ctx.queue, &reg);

    let mut shot = |mesh: Option<(&str, RayMask)>| {
        let placements: Vec<MeshPlacement<'_>> = mesh
            .iter()
            .map(|&(mesh_id, ray_mask)| MeshPlacement { mesh_id, pose, z_offset: 0.7, ray_mask, ..Default::default() })
            .collect();
        let frame = reg.build_gpu_frame(&world, &placements);
        let img = render_frames(&ctx, &mut r, 1, |reset| FrameScene {
            world: Some(&world),
            camera: cam,
            meshes: Some(&frame),
            sky: world.meta.sky,
            fog_density: 0.0,
            post: PostEffectsState { bloom_intensity: 0.0, ..PostEffectsState::default() },
            reset_history: reset,
            ..FrameScene::default()
        });
        let gb = r.read_gbuffer(&ctx.device, &ctx.queue).expect("gbuffer");
        let mesh_px = gb.samples.iter().filter(|s| s.mesh_hit().is_some()).count();
        (img, gb, mesh_px)
    };

    let (img_none, _, _) = shot(None);
    let (img_all, gb_all, seen_all) = shot(Some(("box", RayMask::ALL)));
    assert!(seen_all > 200, "the box covers part of the view ({seen_all} px)");

    // Floor pixels (visible with the box in place) the box brightens by reflection, and those it shadows.
    let mut refl = Vec::new();
    let mut shad = Vec::new();
    for (i, sample) in gb_all.samples.iter().enumerate() {
        if sample.surf != GBufferSample::SURF_FLOOR {
            continue;
        }
        let (ln, la) = (srgb_luma(&img_none, i), srgb_luma(&img_all, i));
        if la > ln + 0.10 * ln.max(0.1) {
            refl.push(i);
        } else if ln > 0.08 && (ln - la) / ln > 0.15 {
            shad.push(i);
        }
    }
    assert!(refl.len() >= 40, "expected >= 40 floor reflection pixels, found {}", refl.len());
    assert!(shad.len() >= 25, "expected >= 25 floor shadow pixels, found {}", shad.len());
    let (refl_none, refl_all) = (mean(&img_none, &refl), mean(&img_all, &refl));
    let (shad_none, shad_all) = (mean(&img_none, &shad), mean(&img_all, &shad));
    let near = |a: f64, b: f64| (a - b).abs() / b.max(1.0e-4) <= 0.04;

    // (name, mesh, mask, seen by the camera, reflected, casts a shadow)
    let cases = [
        ("SECONDARY_ONLY", "box", RayMask::SECONDARY_ONLY, false, true, false),
        ("NO_PRIMARY", "box", RayMask::NO_PRIMARY, false, true, true),
        ("PRIMARY_ONLY", "box", RayMask::PRIMARY_ONLY, true, false, false),
        ("material casts_shadow=false", "box_no_shadow_mat", RayMask::ALL, true, true, false),
        ("material secondary=false", "box_no_secondary_mat", RayMask::ALL, true, false, true),
    ];
    for (name, mesh, mask, seen, reflected, shadow) in cases {
        let (img, _, mesh_px) = shot(Some((mesh, mask)));
        let (refl_got, shad_got) = (mean(&img, &refl), mean(&img, &shad));
        println!(
            "issue 162 {name}: mesh px {mesh_px} (all {seen_all}), reflection {refl_got:.4} (none {refl_none:.4}, all \
             {refl_all:.4}), shadow {shad_got:.4} (none {shad_none:.4}, all {shad_all:.4})"
        );
        if seen {
            assert_eq!(mesh_px, seen_all, "{name}: the camera sees the box exactly as with ALL");
        } else {
            assert_eq!(mesh_px, 0, "{name}: the camera must not see the box");
        }
        let refl_want = if reflected { refl_all } else { refl_none };
        assert!(near(refl_got, refl_want), "{name}: reflection region {refl_got:.4}, want {refl_want:.4}");
        let shad_want = if shadow { shad_all } else { shad_none };
        assert!(near(shad_got, shad_want), "{name}: shadow region {shad_got:.4}, want {shad_want:.4}");
    }
}
