//! GPU checks of glTF meshes after a real export/import round trip: sRGB base-colour textures are
//! decoded exactly once, UVs past 1 tile instead of smearing, alpha-masked texels are not hit,
//! and smooth vertex normals interpolate. Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_GLTF_OUT=<dir>` to also write the rendered PNGs (lit scene + debug views).

use manifold_assets::gltf_mesh::{MESH_TEX_BYTES, MeshVertex, StaticTri};
use manifold_assets::math::{pack_rgba_f32, pack_rough_emit};
use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshNode, MeshPart, PartBuilder, export_glb, load_gltf_bytes,
    starter::MeshPlacement,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, RayQuality, RenderConfig, Renderer, UpscaleMode,
    create_headless_context,
};
use std::f32::consts::{PI, TAU};

const W: u32 = 320;
const H: u32 = 180;
const IDENTITY: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

fn texture(f: impl Fn(usize, usize) -> [u8; 4]) -> Vec<u8> {
    let mut t = Vec::with_capacity(MESH_TEX_BYTES);
    for y in 0..256 {
        for x in 0..256 {
            t.extend_from_slice(&f(x, y));
        }
    }
    t
}

fn finish(id: &str, parts: Vec<MeshPart>, textures: Vec<Vec<u8>>, height: f32) -> MeshAsset {
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], IDENTITY, [1.0; 3])];
    MeshAsset::finish_full(id, "test", "test", CoordSpace::ManifoldZUp, nodes, parts, vec![], textures, height)
}

/// Upright unit quad facing -X (toward a camera looking +X); `u` runs left to right in view.
fn quad(id: &str, u_max: f32, tex: Vec<u8>, cutoff: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(0);
    pb.set_alpha_cutoff(cutoff);
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [u_max, 1.0], [u_max, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    finish(id, vec![pb.finish()], vec![tex], 0.8)
}

/// UV sphere with shared vertices; `smooth` gives radial vertex normals, otherwise each triangle
/// gets its own vertices with the face normal.
fn sphere(id: &str, smooth: bool) -> MeshAsset {
    let (nr, ns) = (12usize, 18usize);
    let colour = pack_rgba_f32([0.85, 0.85, 0.85, 1.0]);
    let mut part = PartBuilder::new(0).finish();
    let p = |r: usize, s: usize| {
        let (th, ph) = (r as f32 / nr as f32 * PI, s as f32 / ns as f32 * TAU);
        [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]
    };
    let mut tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let base = part.vertices.len() as u32;
        let face = {
            let (e1, e2) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
            [n[0] / l, n[1] / l, n[2] / l]
        };
        for v in [a, b, c] {
            let normal = if smooth { v } else { face };
            part.vertices.push(MeshVertex { pos: v, normal, uv: [0.0; 2], color: [1.0; 4] });
        }
        part.tris.push(StaticTri {
            indices: [base, base + 1, base + 2],
            tex_layer: manifold_assets::NO_MESH_TEX,
            rgba: colour,
            rough_emit: pack_rough_emit(0.5, 0.0),
            metallic: 0.0,
            alpha_cutoff: 0.0,
        });
    };
    for r in 0..nr {
        for s in 0..ns {
            let (a, b, c, d) = (p(r, s), p(r + 1, s), p(r + 1, s + 1), p(r, s + 1));
            if r > 0 {
                tri(a, b, d);
            }
            if r + 1 < nr {
                tri(b, c, d);
            }
        }
    }
    finish(id, vec![part], vec![], 0.6)
}

/// Export to `.glb` and import it again, so the test covers the real file path.
fn via_glb(m: MeshAsset) -> MeshAsset {
    let bytes = export_glb(&m);
    load_gltf_bytes(m.id.clone(), &bytes, m.target_height).expect("round trip")
}

const PATCH_SRGB: [u8; 3] = [200, 120, 60];
const CARD: [u8; 3] = [230, 40, 200];

fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::builtin_starter();
    let flat = texture(|_, _| [PATCH_SRGB[0], PATCH_SRGB[1], PATCH_SRGB[2], 255]);
    // One stripe per tile: left half dark, right half light.
    let stripes = texture(|x, _| if x < 128 { [30, 30, 30, 255] } else { [235, 235, 235, 255] });
    // Card: left half fully transparent, right half opaque magenta.
    let card = texture(|x, _| if x < 128 { [CARD[0], CARD[1], CARD[2], 0] } else { [CARD[0], CARD[1], CARD[2], 255] });
    for m in [
        quad("opaque_card", 1.0, card.clone(), 0.0),
        quad("srgb_patch", 1.0, flat, 0.0),
        quad("tiled_quad", 4.0, stripes, 0.0),
        quad("cutout_card", 1.0, card, 0.5),
        sphere("smooth_ball", true),
        sphere("faceted_ball", false),
    ] {
        reg.add_mesh(via_glb(m), false).unwrap();
    }
    reg
}

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "gltf test"
geometry_mode = "euclidean"
fog_density = 0.0
[sky]
enabled = true
zenith_color = [0.1, 0.24, 0.58]
horizon_color = [0.55, 0.7, 0.88]
sun_dir = [-0.5, 0.35, 0.79]
sun_color = [1.0, 0.96, 0.88]
sun_intensity = 2.6
[spawn]
room = "yard"
x = 0.5
y = 2.5
[[rooms]]
id = "yard"
width = 6
depth = 5
floor_mat = "white_tile"
wall_mat = "plaster"
open_sky = true
light_every = 0
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

fn place(world: &World, id: &'static str, x: f32, y: f32) -> MeshPlacement<'static> {
    let (cx, cy) = (x.floor() as u32, y.floor() as u32);
    MeshPlacement {
        mesh_id: id,
        pose: Pose::new(cell_at(world, cx, cy), x - cx as f32, y - cy as f32, 0.0),
        z_offset: 0.0,
        scale: 1.0,
        anim_time: 0.0,
        highlighted: false,
        ..Default::default()
    }
}

/// Cell at room coordinates (x, y), found by walking east/north from the spawn cell (0, 2).
fn cell_at(world: &World, x: u32, y: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    let walk = |c: u32, e: usize| world.cell(c).edges[e].to;
    if y < 2 {
        for _ in y..2 {
            c = walk(c, 3);
        }
    } else {
        for _ in 2..y {
            c = walk(c, 1);
        }
    }
    for _ in 0..x {
        c = walk(c, 0);
    }
    c
}

struct Scene {
    world: World,
    reg: AssetRegistry,
}

impl Scene {
    fn render(
        &self,
        ctx: &GpuContext,
        ids: &[(&'static str, f32, f32)],
        cam: (f32, f32, f32, f32, f32),
        debug: DebugView,
        quality: RayQuality,
    ) -> Vec<u8> {
        let placements: Vec<_> = ids.iter().map(|&(id, x, y)| place(&self.world, id, x, y)).collect();
        let frame = self.reg.build_gpu_frame(&self.world, &placements);
        let cells = pack_cells(&self.world, &LightBake::flat(self.world.len(), 0.35));
        let cfg = RenderConfig {
            quality,
            upscale_mode: UpscaleMode::Bilinear,
            output_size: (W, H),
            debug_view: debug,
            ..RenderConfig::default()
        };
        let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
        r.upload_cells(&ctx.device, &ctx.queue, &cells);
        r.upload_mesh_textures(&ctx.device, &ctx.queue, &self.reg.mesh_textures);
        let (x, y, z, pitch, yaw) = cam;
        let (cx, cy) = (x.floor() as u32, y.floor() as u32);
        let camera = Camera {
            cell: cell_at(&self.world, cx, cy),
            pos: [x - cx as f32, y - cy as f32, z],
            yaw,
            pitch,
            fov_y: 50.0_f32.to_radians(),
            ..Camera::default()
        };
        let scene = FrameScene {
            world: Some(&self.world),
            camera,
            meshes: Some(&frame),
            sky: self.world.meta.sky,
            fog_density: 0.0,
            reset_history: true,
            ..FrameScene::default()
        };
        r.render_to_rgba8(&ctx.device, &ctx.queue, &scene).0
    }
}

fn px(img: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * W + x) * 4) as usize;
    [img[i], img[i + 1], img[i + 2]]
}

fn save(name: &str, img: &[u8]) {
    let Some(dir) = std::env::var_os("MANIFOLD_GLTF_OUT") else { return };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let img = manifold_assets::AtlasImage { width: W, height: H, rgba: img.to_vec() };
    std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
}

#[test]
fn gltf_textures_uvs_cutouts_and_smooth_normals_render_correctly() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let s = Scene { world: world(), reg: registry() };
    let albedo = DebugView::Albedo;

    // Overview for the eye: all five meshes in the sunny yard (lit, and as albedo).
    let all = [
        ("srgb_patch", 3.5, 4.2),
        ("tiled_quad", 3.5, 3.3),
        ("cutout_card", 3.5, 2.4),
        ("smooth_ball", 3.2, 1.5),
        ("faceted_ball", 3.2, 0.7),
    ];
    let overview = (0.3, 2.5, 0.75, -0.12, 0.0);
    save("overview_lit.png", &s.render(&ctx, &all, overview, DebugView::None, RayQuality::High));
    save("overview_albedo.png", &s.render(&ctx, &all, overview, albedo, RayQuality::High));
    save("overview_normals.png", &s.render(&ctx, &all, overview, DebugView::Normal, RayQuality::High));

    // 1. sRGB: a flat texture of known sRGB colour shows that colour in the albedo view (the
    //    texture is stored as sRGB albedo and decoded exactly once, in the resolve pass).
    let close = (2.75, 2.5, 0.4, 0.0, 0.0);
    let img = s.render(&ctx, &[("srgb_patch", 3.5, 2.5)], close, albedo, RayQuality::High);
    save("srgb_patch_albedo.png", &img);
    let mut sum = [0u32; 3];
    for y in H / 2 - 6..H / 2 + 6 {
        for x in W / 2 - 6..W / 2 + 6 {
            let p = px(&img, x, y);
            (0..3).for_each(|c| sum[c] += p[c] as u32);
        }
    }
    let avg = sum.map(|v| v as f32 / 144.0);
    for c in 0..3 {
        assert!((avg[c] - PATCH_SRGB[c] as f32).abs() <= 6.0, "patch albedo {avg:?} vs sRGB {PATCH_SRGB:?}");
    }

    // 2. Tiling: UVs 0..4 across the quad give four dark/light cycles (7 transitions along a row).
    let img = s.render(&ctx, &[("tiled_quad", 3.5, 2.5)], close, albedo, RayQuality::High);
    save("tiled_quad_albedo.png", &img);
    // The 0.8-cell quad 0.75 cells away spans about x = 57..263 of the 320-pixel row.
    let row: Vec<bool> = (0..W).map(|x| px(&img, x, H / 2)[0] > 128).collect();
    let (x0, x1) = (66u32, 254u32);
    let transitions = (x0 + 1..=x1).filter(|&x| row[x as usize] != row[x as usize - 1]).count();
    assert_eq!(transitions, 7, "tiling across the quad ({x0}..{x1})");

    // 3. Cutout: the transparent half of the card is not hit (we see the yard behind it), the
    //    opaque half is the card's magenta.
    let img = s.render(&ctx, &[("cutout_card", 3.5, 2.5)], close, albedo, RayQuality::High);
    save("cutout_card_albedo.png", &img);
    let is_card =
        |p: [u8; 3]| p[0].abs_diff(CARD[0]) < 25 && p[1].abs_diff(CARD[1]) < 25 && p[2].abs_diff(CARD[2]) < 25;
    assert!(is_card(px(&img, W / 2 + 25, H / 2)), "opaque half {:?}", px(&img, W / 2 + 25, H / 2));
    assert!(!is_card(px(&img, W / 2 - 25, H / 2)), "transparent half was hit: {:?}", px(&img, W / 2 - 25, H / 2));
    // ...and its shadow is cut out too. The sun shines from -X, so the card's shadow falls on the
    // floor behind it; look at that floor from the far side and count shaded floor pixels
    // below the card's foot.
    let top = (4.6, 2.5, 1.2, -0.75, PI);
    let bare = s.render(&ctx, &[], top, DebugView::None, RayQuality::High);
    let darkened = |id: &'static str| {
        let lit = s.render(&ctx, &[(id, 3.5, 2.5)], top, DebugView::None, RayQuality::High);
        save(&format!("{id}_shadow.png"), &lit);
        // Rows below the card's foot: only floor (and its shadow) there.
        (W * (H * 3 / 5)..W * H)
            .filter(|&i| {
                let (a, b) = (px(&lit, i % W, i / W), px(&bare, i % W, i / W));
                (a[0] as i32 + a[1] as i32 + a[2] as i32) + 60 < (b[0] as i32 + b[1] as i32 + b[2] as i32)
            })
            .count()
    };
    let (cut, opaque) = (darkened("cutout_card"), darkened("opaque_card"));
    assert!(opaque > 500, "the opaque card casts no visible shadow ({opaque} px)");
    assert!(cut * 10 < opaque * 8 && cut * 10 > opaque * 2, "cutout card darkens {cut} px vs opaque {opaque}");

    // 4. Smooth vs faceted: along a row through each sphere, the normal view changes in many
    //    small steps on the smooth one and in a few large jumps on the faceted one.
    let max_jump = |id: &'static str| {
        let img = s.render(&ctx, &[(id, 3.3, 2.5)], (2.5, 2.5, 0.3, 0.0, 0.0), DebugView::Normal, RayQuality::High);
        save(&format!("{id}_normals.png"), &img);
        let row: Vec<[u8; 3]> = (W / 2 - 40..W / 2 + 40).map(|x| px(&img, x, H / 2)).collect();
        row.windows(2).map(|w| (0..3).map(|c| w[0][c].abs_diff(w[1][c]) as u32).sum::<u32>()).max().unwrap()
    };
    let (smooth, faceted) = (max_jump("smooth_ball"), max_jump("faceted_ball"));
    assert!(smooth * 3 < faceted, "smooth sphere max normal step {smooth} vs faceted {faceted}");
}
