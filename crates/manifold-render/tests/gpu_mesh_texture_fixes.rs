//! Mesh texture cases found in review: textured meshes close to the camera keep their texture
//! detail (the mip level uses the true pixel footprint, not the micro-grain floor); cutout edges
//! do not take the colour of transparent texels; large-layer cutouts on a baseline device agree
//! with the CPU twin; growing a texture array keeps the uploaded layers on the GPU (and a timing
//! of growth, ignored by default). Skips when no hardware GPU is available.
//!
//! Set `MANIFOLD_TEX_FIXES_OUT=<dir>` to also write the rendered PNGs.

use manifold_assets::{
    AssetRegistry, CoordSpace, MESH_TEX_LARGE_BIT, MeshAsset, MeshGpuFrame, MeshImportOptions, MeshNode, PartBuilder,
    starter::MeshPlacement, tri_alpha_layers_stored,
};
use manifold_core::blueprint::LevelBlueprint;
use manifold_core::gpu::{LightBake, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::{Pose, World};
use manifold_render::{
    BackendPreference, DebugView, FrameScene, GpuContext, QualityPreset, RayQuality, RenderConfig, Renderer,
    UpscaleMode, create_headless_context, create_headless_context_with_texture_layers,
};

fn world() -> World {
    LevelBlueprint::from_toml_str(
        r#"
name = "texture fixes"
geometry_mode = "euclidean"
fog_density = 0.0
[spawn]
room = "hall"
x = 0.5
y = 7.5
[[rooms]]
id = "hall"
width = 15
depth = 15
ceil_z = 3.0
floor_mat = "white_tile"
light_every = 2
"#,
    )
    .and_then(|b| b.compile())
    .expect("test world")
}

/// Cell at room coordinates (x, 7): east of the spawn cell (0, 7).
fn cell_east(world: &World, x: u32) -> u32 {
    let mut c = world.meta.spawn.cell;
    for _ in 0..x {
        c = world.cell(c).edges[0].to;
    }
    c
}

/// `id` standing at room x = `x` on the row y = 7.5.
fn placement(world: &World, id: &'static str, x: f32, scale: f32, z_offset: f32) -> MeshPlacement<'static> {
    let cx = x.floor() as u32;
    MeshPlacement {
        mesh_id: id,
        pose: Pose::new(cell_east(world, cx), x - cx as f32, 0.5, 0.0),
        z_offset,
        scale,
        anim_time: 0.0,
        highlighted: false,
        ..Default::default()
    }
}

fn frame_scene<'a>(world: &'a World, frame: &'a MeshGpuFrame, camera: Camera) -> FrameScene<'a> {
    FrameScene {
        world: Some(world),
        camera,
        meshes: Some(frame),
        fog_density: 0.0,
        reset_history: true,
        ..FrameScene::default()
    }
}

/// 1-texel black / white checker of side `n`.
fn checker(n: usize) -> Vec<u8> {
    (0..n * n)
        .flat_map(|i| {
            let v = if (i % n + i / n).is_multiple_of(2) { 0 } else { 255 };
            [v, v, v, 255]
        })
        .collect()
}

/// A 1-cell upright square quad facing -X, UVs 0..1 over it, textured with `small` (256 layers)
/// and `large` (1024 layers) at layer value `layer`; `cutoff` > 0 makes it an alpha cutout.
fn quad(id: &str, layer: u32, small: Vec<Vec<u8>>, large: Vec<Vec<u8>>, cutoff: f32) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    pb.set_texture(layer);
    if cutoff > 0.0 {
        pb.set_alpha_cutoff(cutoff);
    }
    pb.add_quad_uv(
        [[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, -0.5, 1.0], [0.0, 0.5, 1.0]],
        [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [1.0; 4],
        0.6,
        0.0,
    );
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let opts = MeshImportOptions::target_height(1.0).with_texture_size(if large.is_empty() { 256 } else { 1024 });
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        small,
        opts,
    )
    .with_large_textures(large)
}

struct Shot {
    rgba: Vec<u8>,
    w: u32,
    h: u32,
}

impl Shot {
    fn px(&self, x: u32, y: u32) -> [u8; 3] {
        let i = ((y * self.w + x) * 4) as usize;
        [self.rgba[i], self.rgba[i + 1], self.rgba[i + 2]]
    }

    fn luma(&self, x: u32, y: u32) -> f32 {
        let p = self.px(x, y);
        (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0
    }

    /// Standard deviation of the luma in the central `2 half` square, and the most dark / light
    /// flips along one of its rows.
    fn centre_stats(&self, half: u32) -> (f32, usize) {
        let (cx, cy) = (self.w / 2, self.h / 2);
        let v: Vec<f32> = (cy - half..cy + half)
            .flat_map(|y| (cx - half..cx + half).map(move |x| (x, y)))
            .map(|(x, y)| self.luma(x, y))
            .collect();
        let m = v.iter().sum::<f32>() / v.len() as f32;
        let sd = (v.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / v.len() as f32).sqrt();
        let flips = (cy - half..cy + half)
            .map(|y| {
                let row: Vec<f32> = (cx - half..cx + half).map(|x| self.luma(x, y)).collect();
                let rm = row.iter().sum::<f32>() / row.len() as f32;
                row.windows(2).filter(|p| (p[0] < rm) != (p[1] < rm)).count()
            })
            .max()
            .unwrap();
        (sd, flips)
    }

    fn save(&self, name: &str) {
        let Some(dir) = std::env::var_os("MANIFOLD_TEX_FIXES_OUT") else { return };
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let img = manifold_assets::AtlasImage { width: self.w, height: self.h, rgba: self.rgba.clone() };
        std::fs::write(dir.join(name), img.encode_png().unwrap()).unwrap();
    }
}

/// Albedo view at native resolution `size` of `pl`, seen from room x = `cam_x` at height 0.5
/// looking +X along the row y = 7.5.
fn render(
    ctx: &GpuContext,
    reg: &AssetRegistry,
    world: &World,
    pl: MeshPlacement,
    cam_x: f32,
    size: (u32, u32),
) -> Shot {
    let mut r = renderer(ctx, world, size);
    r.upload_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    r.upload_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures);
    shoot(ctx, &mut r, reg, world, pl, cam_x, size)
}

/// Albedo-view renderer at native resolution `size` with `world`'s cells and no textures.
fn renderer(ctx: &GpuContext, world: &World, size: (u32, u32)) -> Renderer {
    let cfg = RenderConfig {
        quality: RayQuality::Low,
        upscale_mode: UpscaleMode::Bilinear,
        quality_preset: QualityPreset::NativeAA,
        output_size: size,
        debug_view: DebugView::Albedo,
        ..RenderConfig::default()
    };
    let mut r = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    r.upload_cells(&ctx.device, &ctx.queue, &pack_cells(world, &LightBake::flat(world.len(), 0.35)));
    r
}

/// [`render`] with a renderer whose textures are already uploaded.
fn shoot(
    ctx: &GpuContext,
    r: &mut Renderer,
    reg: &AssetRegistry,
    world: &World,
    pl: MeshPlacement,
    cam_x: f32,
    size: (u32, u32),
) -> Shot {
    let frame = reg.build_gpu_frame(world, &[pl]);
    let cx = cam_x.floor() as u32;
    let camera = Camera {
        cell: cell_east(world, cx),
        pos: [cam_x - cx as f32, 0.5, 0.5],
        yaw: 0.0,
        pitch: 0.0,
        fov_y: 50f32.to_radians(),
        ..Camera::default()
    };
    let rgba = r.render_to_rgba8(&ctx.device, &ctx.queue, &frame_scene(world, &frame, camera)).0;
    Shot { rgba, w: size.0, h: size.1 }
}

#[test]
fn a_small_textured_mesh_close_up_keeps_its_texels() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let w = world();
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(quad("checker", 0, vec![checker(256)], vec![], 0.0), false).unwrap();
    let size = (1280, 720);
    // The same checker with the same projection on screen (about one texel per pixel): a 1-cell
    // quad 3 cells away, and the quad at scale 0.1 only 0.3 cells away (inside the 0.0015-cell
    // footprint floor of the micro-grain band, which used to force mip level 1.7 there).
    let far = render(&ctx, &reg, &w, placement(&w, "checker", 6.5, 1.0, 0.0), 3.5, size);
    far.save("checker_scale1_at3.png");
    let near = render(&ctx, &reg, &w, placement(&w, "checker", 6.5, 0.1, 0.45), 6.2, size);
    near.save("checker_scale01_at03.png");
    let (far_sd, far_flips) = far.centre_stats(40);
    let (near_sd, near_flips) = near.centre_stats(40);
    eprintln!(
        "scale 1 at 3 cells: sd {far_sd:.1}, {far_flips} flips; scale 0.1 at 0.3 cells: sd {near_sd:.1}, {near_flips} flips"
    );
    assert!(far_sd > 30.0 && far_flips > 40, "reference checker not resolved: sd {far_sd:.1}, {far_flips} flips");
    assert!(near_sd > 30.0 && near_flips > 40, "close small checker is blurred: sd {near_sd:.1}, {near_flips} flips");
    assert!(
        near_sd > far_sd * 0.6,
        "close small checker much softer than the same projection far away: sd {near_sd:.1} vs {far_sd:.1}"
    );
}

#[test]
fn cutout_edges_do_not_take_the_colour_of_transparent_texels() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let w = world();
    // A white card cut into 16-texel stripes; the transparent texels are black or white. Seen
    // from 10 cells (trilinear between mips 1 and 2) the visible edges must not turn grey.
    let card = |transparent: [u8; 4]| -> Vec<u8> {
        (0..256 * 256).flat_map(|i| if (i % 256 / 16) % 2 == 0 { transparent } else { [255, 255, 255, 255] }).collect()
    };
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(quad("card_black", 0, vec![card([0, 0, 0, 0])], vec![], 0.5), false).unwrap();
    reg.add_mesh(quad("card_white", 0, vec![card([255, 255, 255, 0])], vec![], 0.5), false).unwrap();
    let size = (1280, 720);
    let darkest_card_pixel = |id: &'static str| {
        let shot = render(&ctx, &reg, &w, placement(&w, id, 12.5, 1.0, 0.0), 2.5, size);
        shot.save(&format!("{id}_cutout.png"));
        // Pixels of the card (bright) in the middle of the image; the wall behind is grey-blue.
        let mut card_px = 0;
        let mut darkest = 255f32;
        for y in size.1 / 2 - 15..size.1 / 2 + 15 {
            for x in size.0 / 2 - 15..size.0 / 2 + 15 {
                let p = shot.px(x, y);
                // The wall is about (190, 195, 200); the card is white, a fringe grey.
                let l = shot.luma(x, y);
                if l > 120.0 && p[0].abs_diff(p[2]) < 6 && !(p[2] > p[0] + 3) {
                    card_px += 1;
                    darkest = darkest.min(l);
                }
            }
        }
        (card_px, darkest)
    };
    let (n_white, white) = darkest_card_pixel("card_white");
    let (n_black, black) = darkest_card_pixel("card_black");
    eprintln!(
        "transparent white: {n_white} card px, darkest {white:.0}; transparent black: {n_black} card px, darkest {black:.0}"
    );
    assert!(n_white > 100 && n_black > 100, "card not visible: {n_white} / {n_black} px");
    assert!(white > 225.0, "the card with white transparent texels has dark pixels: {white:.0}");
    assert!(
        black > white - 15.0,
        "cutout edges darken towards the transparent texels' black: darkest {black:.0} vs {white:.0}"
    );
}

/// Fraction of the pixels in `rect` (x0, x1, y0, y1) that do not show the white card.
fn see_through(shot: &Shot, rect: (u32, u32, u32, u32)) -> f32 {
    let (mut n, mut see) = (0, 0);
    for y in rect.2..rect.3 {
        for x in rect.0..rect.1 {
            n += 1;
            if shot.px(x, y).iter().any(|&c| c < 235) {
                see += 1;
            }
        }
    }
    see as f32 / n as f32
}

#[test]
fn large_layer_cutouts_agree_with_the_cpu_twin_on_a_baseline_device() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let baseline = create_headless_context_with_texture_layers(BackendPreference::Auto, 256).expect("baseline device");
    // A white 1024 cutout layer made of 4x4 blocks (one 256 texel each). Left half (u < 0.5):
    // only the texel under each block's centre, (2, 2), is opaque; right half: only it is
    // transparent. Averaged, the left half is almost transparent and the right almost opaque;
    // sampled like the CPU twin at 256, the opposite.
    let tex: Vec<u8> = (0..1024 * 1024)
        .flat_map(|i| {
            let (x, y) = (i % 1024, i / 1024);
            let centre = x % 4 == 2 && y % 4 == 2;
            let opaque = if x < 512 { centre } else { !centre };
            [255, 255, 255, if opaque { 255 } else { 0 }]
        })
        .collect();
    let w = world();
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(quad("blocks", MESH_TEX_LARGE_BIT, vec![], vec![tex], 0.5), false).unwrap();

    // CPU twin: cut fraction of each half, for large layers stored at 1024 and at 256.
    let tris = &reg.mesh("blocks").unwrap().rest_bvh.tris;
    let twin = |stored: u32| {
        let (mut cut, mut n) = ([0f32; 2], [0f32; 2]);
        for tri in tris.iter() {
            for i in 0..200 {
                for j in 0..200 - i {
                    let (bu, bv) = ((i as f32 + 0.33) / 200.0, (j as f32 + 0.33) / 200.0);
                    let half = (tri.uv_at(bu, bv)[0] >= 0.5) as usize;
                    n[half] += 1.0;
                    if tri_alpha_layers_stored(tri, &reg.mesh_textures, &reg.large_mesh_textures, stored, bu, bv)
                        < tri.alpha_cutoff()
                    {
                        cut[half] += 1.0;
                    }
                }
            }
        }
        [cut[0] / n[0], cut[1] / n[1]]
    };
    let size = (640, 360);
    let (cx, cy) = (size.0 / 2, size.1 / 2);
    let (left, right) = ((cx - 130, cx - 20, cy - 60, cy + 60), (cx + 20, cx + 130, cy - 60, cy + 60));
    for (label, device, stored) in [("normal", &ctx, 1024u32), ("baseline", &baseline, 256)] {
        let shot = render(device, &reg, &w, placement(&w, "blocks", 6.5, 1.0, 0.0), 5.3, size);
        shot.save(&format!("blocks_{label}.png"));
        let gpu = [see_through(&shot, left), see_through(&shot, right)];
        let cpu = twin(stored);
        eprintln!(
            "{label} device: GPU see-through left {:.3} right {:.3}; CPU twin at {stored}: cut left {:.3} right {:.3}",
            gpu[0], gpu[1], cpu[0], cpu[1]
        );
        for h in 0..2 {
            assert!(
                (gpu[h] - cpu[h]).abs() < 0.08,
                "{label} device, half {h}: GPU see-through {:.3} vs CPU twin cut {:.3}",
                gpu[h],
                cpu[h]
            );
        }
    }
}

/// A flat opaque `n x n` layer.
fn flat(n: usize, c: [u8; 3]) -> Vec<u8> {
    (0..n * n).flat_map(|_| [c[0], c[1], c[2], 255]).collect()
}

#[test]
fn growing_the_texture_arrays_keeps_the_uploaded_layers_and_their_mips_on_the_gpu() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let w = world();
    let (orange, blue, green) = ([240u8, 140, 20], [20u8, 60, 230], [30u8, 200, 60]);
    let mut reg = AssetRegistry::builtin_starter();
    reg.add_mesh(quad("small_sign", 0, vec![flat(256, orange)], vec![], 0.0), false).unwrap();
    reg.add_mesh(quad("large_sign", MESH_TEX_LARGE_BIT, vec![], vec![flat(1024, orange)], 0.0), false).unwrap();
    let size = (320, 180);
    let mut r = renderer(&ctx, &w, size);
    r.append_mesh_textures(&ctx.device, &ctx.queue, &reg.mesh_textures);
    assert!(r.append_large_mesh_textures(&ctx.device, &ctx.queue, &reg.large_mesh_textures).is_none());
    assert_eq!((r.mesh_texture_layers(), r.large_mesh_texture_layers()), ((1, 1), (1, 1)));

    // Both arrays are full: one more layer makes them grow. The append contract says the first
    // layers are handed in unchanged; a different first layer (blue) tells whether growing
    // reads them again from the CPU. It must not: they are copied on the GPU, mips included,
    // so the signs stay orange near (level 0) and far (small mips).
    r.append_mesh_textures(&ctx.device, &ctx.queue, &[flat(256, blue), flat(256, green)]);
    assert!(r.append_large_mesh_textures(&ctx.device, &ctx.queue, &[flat(1024, blue), flat(1024, green)]).is_none());
    assert_eq!((r.mesh_texture_layers().0, r.large_mesh_texture_layers().0), (2, 2));
    assert!(r.mesh_texture_layers().1 >= 2 && r.large_mesh_texture_layers().1 >= 2);
    for id in ["small_sign", "large_sign"] {
        for (label, cam_x) in [("near", 5.6f32), ("far", 0.5)] {
            let shot = shoot(&ctx, &mut r, &reg, &w, placement(&w, id, 6.5, 1.0, 0.0), cam_x, size);
            shot.save(&format!("grown_{id}_{label}.png"));
            let p = shot.px(size.0 / 2, size.1 / 2);
            eprintln!("{id} {label}: {p:?}");
            assert!(
                p[0].abs_diff(orange[0]) < 30 && p[1].abs_diff(orange[1]) < 30 && p[2].abs_diff(orange[2]) < 30,
                "{id} {label}: the first layer shows {p:?} after the array grew (orange expected)"
            );
        }
    }
}

/// Timing of appends that grow the texture arrays (run with `--ignored --nocapture`).
#[test]
#[ignore]
fn measure_texture_array_growth() {
    let ctx = match create_headless_context(BackendPreference::Auto) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    let w = world();
    let finish = |_: &mut Renderer| {
        // Wait for the GPU so that queued copies and writes are counted.
        ctx.queue.submit([]);
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    };
    // 64 large layers appended one at a time.
    let mut r = renderer(&ctx, &w, (64, 64));
    let big = checker(1024);
    let mut layers: Vec<Vec<u8>> = Vec::new();
    let (t, mut worst, mut grows) = (std::time::Instant::now(), 0f64, 0);
    for _ in 0..64 {
        layers.push(big.clone());
        let cap = r.large_mesh_texture_layers().1;
        let t1 = std::time::Instant::now();
        r.append_large_mesh_textures(&ctx.device, &ctx.queue, &layers);
        finish(&mut r);
        worst = worst.max(t1.elapsed().as_secs_f64() * 1e3);
        grows += (r.large_mesh_texture_layers().1 != cap) as u32;
    }
    eprintln!(
        "64 single large appends: {:.0} ms total, {grows} growths, worst append {worst:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    drop(layers);

    // The 256 array from 1024 to 2048 layers in steps of 32.
    let mut r = renderer(&ctx, &w, (64, 64));
    let small = checker(256);
    let mut layers: Vec<Vec<u8>> = vec![small.clone(); 1024];
    r.append_mesh_textures(&ctx.device, &ctx.queue, &layers);
    finish(&mut r);
    let (mut worst_grow, mut grows, mut other) = (0f64, 0, 0f64);
    while layers.len() < 2048 {
        layers.extend(std::iter::repeat_n(small.clone(), 32));
        let cap = r.mesh_texture_layers().1;
        let t1 = std::time::Instant::now();
        r.append_mesh_textures(&ctx.device, &ctx.queue, &layers);
        finish(&mut r);
        let dt = t1.elapsed().as_secs_f64() * 1e3;
        if r.mesh_texture_layers().1 != cap {
            grows += 1;
            worst_grow = worst_grow.max(dt);
        } else {
            other = other.max(dt);
        }
    }
    eprintln!(
        "256 array 1024 -> {} layers by 32: {grows} growths, worst growing append {worst_grow:.1} ms, worst other append {other:.1} ms",
        r.mesh_texture_layers().0
    );
}
