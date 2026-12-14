//! Large (`1024x1024`) mesh texture layers: opt-in per mesh (`texture_size = 1024` in
//! `assets.toml` and in mesh recipes), a second registry array with a fixed capacity, a clean
//! fallback to `256x256` layers with a warning when it is full, and the CPU twin of the GPU
//! cutout test reading both arrays.

use manifold_assets::{
    AssetRegistry, CoordSpace, LARGE_MESH_TEX_BYTES, LARGE_MESH_TEXTURE_LAYERS, MESH_TEX_BYTES, MESH_TEX_LARGE_BIT,
    MeshAsset, MeshImportOptions, MeshNode, MeshRecipe, NO_MESH_TEX, PartBuilder, build_mesh_recipe, export_glb,
    is_large_layer, resample_rgba_box, tri_alpha_layers,
};
use std::fs;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("meshes")).unwrap();
    d
}

/// A `1024x1024` picture whose left half is `a` and right half `b` (opaque).
fn picture(a: [u8; 3], b: [u8; 3]) -> Vec<u8> {
    (0..1024 * 1024)
        .flat_map(|i| {
            let c = if i % 1024 < 512 { a } else { b };
            [c[0], c[1], c[2], 255]
        })
        .collect()
}

/// `n` quads side by side, quad `k` textured with `layers[k]` (a value for `set_texture`).
fn quads(id: &str, layers: &[u32], large: Vec<Vec<u8>>, small: Vec<Vec<u8>>, options: MeshImportOptions) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    for (k, &layer) in layers.iter().enumerate() {
        let y = k as f32;
        pb.set_texture(layer);
        pb.add_quad(
            [[0.0, y, 0.0], [0.0, y + 0.9, 0.0], [0.0, y + 0.9, 1.0], [0.0, y, 1.0]],
            [-1.0, 0.0, 0.0],
            [1.0; 4],
            0.5,
            0.0,
        );
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        small,
        options,
    )
    .with_large_textures(large)
}

#[test]
fn large_layers_fill_their_own_array_and_overflow_to_256_with_a_warning() {
    let mut reg = AssetRegistry::builtin_starter();
    assert_eq!(reg.large_texture_capacity(), LARGE_MESH_TEXTURE_LAYERS);
    reg.set_large_texture_capacity(2);
    let pics: Vec<Vec<u8>> = (0..3u8).map(|k| picture([k * 80, 0, 0], [0, 0, 255])).collect();
    let bit = MESH_TEX_LARGE_BIT;
    let mesh = quads("three", &[bit, 1 | bit, 2 | bit], pics.clone(), vec![], MeshImportOptions::target_height(1.0));
    let small_before = reg.mesh_textures.len();
    let (large_rev, small_rev) = (reg.large_mesh_textures_revision(), reg.mesh_textures_revision());
    reg.add_mesh(mesh, false).unwrap();

    // Two fit the large array; the third became a 256x256 layer, with a warning.
    assert_eq!(reg.large_mesh_textures.len(), 2);
    assert_eq!(reg.mesh_textures.len(), small_before + 1);
    assert!(reg.large_mesh_textures_revision() > large_rev && reg.mesh_textures_revision() > small_rev);
    assert!(reg.warnings.iter().any(|w| w.contains("three") && w.contains("256x256")), "{:?}", reg.warnings);
    let reduced = &reg.mesh_textures[small_before];
    assert_eq!(&**reduced, resample_rgba_box(1024, 1024, &pics[2], 256).as_slice());
    assert_eq!(&reduced[..4], &[160, 0, 0, 255]);

    // The GPU triangles name the right array and layer.
    let m = reg.mesh("three").unwrap();
    let mut layers: Vec<u32> = m.rest_bvh.tris.iter().map(|t| t.tex_layer).collect();
    layers.sort_unstable();
    layers.dedup();
    assert_eq!(layers, vec![small_before as u32, bit, 1 | bit]);

    // A runtime layer when the array is full also falls back (and says so).
    let warnings = reg.warnings.len();
    let l = reg.add_large_texture_layer(pics[0].clone()).unwrap();
    assert!(!is_large_layer(l) && l as usize == reg.mesh_textures.len() - 1);
    assert_eq!(reg.warnings.len(), warnings + 1);
    reg.set_large_texture_capacity(3);
    assert_eq!(reg.add_large_texture_layer(pics[1].clone()).unwrap(), 2 | bit);
    assert!(reg.add_large_texture_layer(vec![0; MESH_TEX_BYTES]).is_err(), "a 256 layer is not a large layer");

    // A mesh without layers of its own may name existing large layers, but not missing ones.
    let shared = quads("shared", &[2 | bit], vec![], vec![], MeshImportOptions::target_height(1.0));
    reg.add_mesh(shared, false).unwrap();
    let missing = quads("missing", &[3 | bit], vec![], vec![], MeshImportOptions::target_height(1.0));
    assert!(reg.add_mesh(missing, false).unwrap_err().contains("large texture layer 3"));
}

#[test]
fn the_cpu_cutout_twin_reads_the_large_array() {
    let mut half = picture([255, 255, 255], [255, 255, 255]);
    for (i, px) in half.chunks_mut(4).enumerate() {
        if i % 1024 < 512 {
            px[3] = 0; // left half transparent
        }
    }
    let mut reg = AssetRegistry::builtin_starter();
    let mesh = quads("card", &[MESH_TEX_LARGE_BIT], vec![half], vec![], MeshImportOptions::target_height(1.0));
    reg.add_mesh(mesh, false).unwrap();
    let tri = reg.mesh("card").unwrap().rest_bvh.tris[0];
    assert!(is_large_layer(tri.tex_layer));
    let alpha = |u: f32, v: f32| tri_alpha_layers(&tri, &reg.mesh_textures, &reg.large_mesh_textures, u, v);
    // The quad's first triangle has UV (0,0), (1,0), (1,1): u = 0.1 is the left (clear) half.
    assert_eq!(alpha(0.1, 0.05), 0.0);
    assert_eq!(alpha(0.9, 0.05), 1.0);
    // Without the large array only the base alpha counts.
    assert_eq!(tri_alpha_layers(&tri, &reg.mesh_textures, &[], 0.1, 0.05), 1.0);
}

fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(rgba).unwrap();
    }
    fs::write(path, buf).unwrap();
}

#[test]
fn texture_size_1024_is_opt_in_per_mesh_in_the_manifest_and_in_recipes() {
    let d = scratch("large-textures-opt-in");
    // An exported mesh carrying one large layer, loaded twice: with and without the key.
    let mesh = quads(
        "poster",
        &[MESH_TEX_LARGE_BIT],
        vec![picture([250, 10, 10], [10, 10, 250])],
        vec![],
        MeshImportOptions::target_height(1.0).with_texture_size(1024),
    );
    fs::write(d.join("meshes/poster_big.glb"), export_glb(&mesh)).unwrap();
    fs::write(d.join("meshes/poster_small.glb"), export_glb(&mesh)).unwrap();
    fs::write(
        d.join("assets.toml"),
        "[[meshes]]\nid = \"poster_big\"\ntarget_height = 1.0\ntexture_size = 1024\n\n[[meshes]]\nid = \"poster_small\"\ntarget_height = 1.0\n",
    )
    .unwrap();
    let reg = AssetRegistry::load_from_dir(&d);
    assert_eq!(reg.warnings.len(), 1, "{:?}", reg.warnings);
    assert!(
        reg.warnings[0].contains("poster_small")
            && reg.warnings[0].contains("reduced:")
            && reg.warnings[0].contains("1024x1024 stored at 256x256"),
        "expected only poster_small reduction warning, got {:?}",
        reg.warnings
    );
    let big = reg.mesh("poster_big").unwrap();
    assert_eq!((big.textures.len(), big.large_textures.len()), (0, 1));
    assert_eq!(big.import.texture_size, manifold_assets::TextureSize::S1024);
    let small = reg.mesh("poster_small").unwrap();
    assert_eq!((small.textures.len(), small.large_textures.len()), (1, 0));
    assert_eq!(reg.large_mesh_textures.len(), 1);
    assert_eq!(reg.large_mesh_textures[0].len(), LARGE_MESH_TEX_BYTES);

    // A recipe with texture_size = 1024: a 600x600 image stays large, a 200x200 one stays 256.
    let tex_dir = d.join("textures");
    fs::create_dir_all(&tex_dir).unwrap();
    let flat = |n: u32, c: [u8; 4]| -> Vec<u8> { (0..n * n).flat_map(|_| c).collect() };
    write_png(&tex_dir.join("photo.png"), 600, 600, &flat(600, [30, 200, 90, 255]));
    write_png(&tex_dir.join("icon.png"), 200, 200, &flat(200, [200, 30, 90, 255]));
    let recipe: MeshRecipe = toml::from_str(
        r#"
id = "framed_photo"
target_height = 0.8
texture_size = 1024
[[parts]]
shape = "box"
size = [1.0, 0.1, 1.0]
texture = "textures/photo.png"
[[parts]]
shape = "box"
pos = [0.0, 0.0, 1.0]
size = [0.3, 0.1, 0.3]
texture = "textures/icon.png"
"#,
    )
    .unwrap();
    let (_, _, asset) = build_mesh_recipe(&d, &recipe).unwrap();
    assert_eq!((asset.textures.len(), asset.large_textures.len()), (1, 1));
    assert_eq!(&asset.large_textures[0][..4], &[30, 200, 90, 255]);
    let manifest = manifold_assets::catalog_io::read_manifest(&d).unwrap().unwrap();
    let e = manifest.meshes.iter().find(|e| e.id == "framed_photo").unwrap();
    assert_eq!(e.texture_size, Some(manifold_assets::TextureSizeKey::Side(1024)));
    // The registry compiles the recipe again on load: still one large layer.
    let reg = AssetRegistry::load_from_dir(&d);
    let m = reg.mesh("framed_photo").unwrap();
    assert_eq!((m.textures.len(), m.large_textures.len()), (1, 1));
    assert!(m.rest_bvh.tris.iter().any(|t| is_large_layer(t.tex_layer)));
    assert!(m.rest_bvh.tris.iter().all(|t| t.tex_layer != NO_MESH_TEX));
    let _ = fs::remove_dir_all(&d);
}
