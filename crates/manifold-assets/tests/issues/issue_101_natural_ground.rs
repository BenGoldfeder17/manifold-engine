//! Issue #101: built-in `GRASS_TURF` looked like a saturated sports-lawn lime and `AUTUMN_LEAVES`
//! like bright orange squares in outdoor scenes. Both are now muted natural tones; the CPU bake
//! (starter PNGs, GI means), the material definitions and the WGSL library agree on them.

use manifold_assets::{MaterialAssetDef, bake_pbr_texture_maps, builtin_material_defs, materials_wgsl};
use manifold_core::consts::mat;

fn def(id: u8) -> MaterialAssetDef {
    builtin_material_defs().into_iter().find(|d| d.id == id).expect("built-in material")
}

/// Mean sRGB colour of the baked albedo, and the share of texels that are both vivid
/// (saturation above 0.7) and bright (value above 0.55): the "cartoon" texels.
fn albedo_stats(id: u8) -> ([f32; 3], f32) {
    let maps = bake_pbr_texture_maps(&def(id), 128);
    let (mut sum, mut vivid) = ([0.0f64; 3], 0usize);
    let n = maps.albedo_rgba.len() / 4;
    for px in maps.albedo_rgba.chunks(4) {
        let c = [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0];
        for k in 0..3 {
            sum[k] += c[k] as f64;
        }
        let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
        if hi > 0.55 && (hi - lo) / hi > 0.7 {
            vivid += 1;
        }
    }
    (
        [
            (sum[0] / n as f64) as f32,
            (sum[1] / n as f64) as f32,
            (sum[2] / n as f64) as f32,
        ],
        vivid as f32 / n as f32,
    )
}

fn saturation(c: [f32; 3]) -> f32 {
    let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
    (hi - lo) / hi
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[test]
fn grass_turf_is_a_muted_olive_not_a_lime() {
    let (mean, vivid) = albedo_stats(mat::GRASS_TURF);
    eprintln!("grass_turf mean {mean:?}, saturation {:.2}, vivid share {vivid:.3}", saturation(mean));
    assert!(mean[1] > mean[0] && mean[0] > mean[2], "grass should still read green: {mean:?}");
    // The old turf was (0.20, 0.45, 0.16): green 2.25 times red, saturation 0.65.
    assert!(mean[1] / mean[0] < 1.45, "green dominates red like a sports lawn: {mean:?}");
    assert!(saturation(mean) < 0.56, "too saturated: {mean:?}");
    assert!((0.22..0.36).contains(&luma(mean)), "not a natural grass brightness: {mean:?}");
    assert_eq!(vivid, 0.0, "vivid texels in the turf");

    // The variation is a hue shift (dry patches), not only lighter and darker green.
    let maps = bake_pbr_texture_maps(&def(mat::GRASS_TURF), 128);
    let ratios: Vec<f32> = maps.albedo_rgba.chunks(4).map(|p| p[0] as f32 / p[1].max(1) as f32).collect();
    let (lo, hi) = ratios.iter().fold((f32::MAX, f32::MIN), |(l, h), &r| (l.min(r), h.max(r)));
    assert!(hi - lo > 0.2, "red / green hardly varies across the turf: {lo:.2}..{hi:.2}");
}

#[test]
fn autumn_leaves_are_leaf_litter_not_orange_squares() {
    let (mean, vivid) = albedo_stats(mat::AUTUMN_LEAVES);
    eprintln!("autumn_leaves mean {mean:?}, luma {:.2}, vivid share {vivid:.3}", luma(mean));
    assert!(mean[0] > mean[1] && mean[1] > mean[2], "leaf litter should read warm brown: {mean:?}");
    // The old material averaged about (0.78, 0.44, 0.12), a bright orange.
    assert!(luma(mean) < 0.30, "too bright for a forest floor: {mean:?}");
    assert!(mean[0] < 0.45, "too orange: {mean:?}");
    assert!(vivid < 0.01, "{:.1} % of the texels are vivid", vivid * 100.0);

    // Leaves are sparse flecks on a darker bed: most texels are near the bed colour.
    let d = def(mat::AUTUMN_LEAVES);
    let maps = bake_pbr_texture_maps(&d, 128);
    let leafy = maps
        .albedo_rgba
        .chunks(4)
        .filter(|p| p[0] as f32 / 255.0 > (d.base_color[0] + d.secondary_color[0]) * 0.5)
        .count();
    let share = leafy as f32 / (128.0 * 128.0);
    assert!((0.05..0.40).contains(&share), "leaf coverage {share:.2} is not sparse flecks");
}

#[test]
fn definitions_and_shader_library_agree_on_the_new_tones() {
    let src = materials_wgsl();
    // The old constants are gone from the shader library...
    for old in [
        "vec3<f32>(0.20, 0.45, 0.16)",
        "vec3<f32>(0.72, 0.30, 0.10), vec3<f32>(0.84, 0.58, 0.14)",
    ] {
        assert!(!src.contains(old), "the shader library still has {old}");
    }
    // ...and the definitions' colours are the ones the shader draws.
    let wgsl = |c: [f32; 3]| format!("vec3<f32>({:.2}, {:.2}, {:.2})", c[0], c[1], c[2]);
    for id in [mat::GRASS_TURF, mat::AUTUMN_LEAVES] {
        let d = def(id);
        assert!(src.contains(&wgsl(d.base_color)), "{}: base colour {:?} is not in the shader", d.slug, d.base_color);
        assert!(
            src.contains(&wgsl(d.secondary_color)),
            "{}: secondary colour {:?} is not in the shader",
            d.slug,
            d.secondary_color
        );
        // Physics-facing values are unchanged.
        assert_eq!(d.metallic, 0.0);
    }
    assert_eq!(def(mat::GRASS_TURF).roughness, 0.92);
    assert_eq!(def(mat::AUTUMN_LEAVES).roughness, 0.88);
}

/// Every committed starter PNG of both materials (albedo, normal and ORM, under `assets/textures`
/// and their copies under `website/public/starter/textures`) is the current bake (regenerate with
/// `manifold bake-assets`).
#[test]
fn committed_starter_maps_match_the_bake() {
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut checked = 0;
    for dir in ["assets/textures", "website/public/starter/textures"] {
        let root = repo.join(dir);
        for id in [mat::GRASS_TURF, mat::AUTUMN_LEAVES] {
            let d = def(id);
            for kind in ["albedo", "normal", "orm"] {
                let path = root.join(format!("{}_{kind}.png", d.slug));
                let Ok(bytes) = std::fs::read(&path) else {
                    eprintln!("skipping {}: starter content is not materialized", path.display());
                    continue;
                };
                let img = image::load_from_memory(&bytes).expect("starter map decodes").to_rgba8();
                let maps = bake_pbr_texture_maps(&d, img.width());
                let baked = match kind {
                    "albedo" => &maps.albedo_rgba,
                    "normal" => &maps.normal_rgba,
                    _ => &maps.orm_rgba,
                };
                assert_eq!(img.as_raw(), baked, "{} is stale: run `manifold bake-assets`", path.display());
                checked += 1;
            }
        }
    }
    // Every file is committed in this repository; only a source tree without the starter content
    // (a packaged crate) checks none.
    if repo.join("assets/textures").is_dir() {
        assert_eq!(checked, 12, "a committed starter map of grass_turf or autumn_leaves is missing");
    }
}
