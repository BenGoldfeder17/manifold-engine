//! Asset-side mesh texture and import cases found in review: a mesh built from a recipe is not
//! also loaded from its `.glb` (whose texture layers would stay in the arrays unused).

use manifold_assets::{
    AssetRegistry, CoordSpace, LARGE_MESH_TEX_BYTES, MESH_TEX_BYTES, MESH_TEX_LARGE_BIT, MeshAsset, MeshImportOptions, MeshNode,
    MeshRecipe, PartBuilder, build_mesh_recipe,
};
use std::fs;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold-review-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("meshes")).unwrap();
    d
}

fn write_png(path: &Path, n: u32, c: [u8; 4]) {
    let rgba: Vec<u8> = (0..n * n).flat_map(|_| c).collect();
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, n, n);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(&rgba).unwrap();
    }
    fs::write(path, buf).unwrap();
}

#[test]
fn a_recipe_mesh_and_its_glb_take_their_texture_layers_once() {
    let d = scratch("recipe-glb");
    fs::create_dir_all(d.join("textures")).unwrap();
    write_png(&d.join("textures/photo.png"), 600, [30, 200, 90, 255]);
    write_png(&d.join("textures/icon.png"), 200, [200, 30, 90, 255]);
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
    // `asset build` writes both meshes/framed_photo.glb and recipes/meshes/framed_photo.toml.
    let (toml_path, glb, _) = build_mesh_recipe(&d, &recipe).unwrap();
    assert!(glb.is_file() && toml_path.is_file());
    let reg = AssetRegistry::load_from_dir(&d);
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    let m = reg.mesh("framed_photo").unwrap();
    assert_eq!((m.textures.len(), m.large_textures.len()), (1, 1));
    assert_eq!(
        (reg.mesh_textures.len(), reg.large_mesh_textures.len()),
        (1, 1),
        "the .glb's layers were loaded as well as the recipe's"
    );

    // A recipe that does not compile leaves the .glb in place (with a warning).
    fs::write(&toml_path, "id = \"framed_photo\"\ntarget_height = 0.8\n").unwrap();
    let reg = AssetRegistry::load_from_dir(&d);
    assert!(reg.warnings.iter().any(|w| w.contains("framed_photo")), "{:?}", reg.warnings);
    let m = reg.mesh("framed_photo").expect("the .glb still loads");
    assert_eq!(m.textures.len() + m.large_textures.len(), 2);
    assert_eq!(reg.mesh_textures.len() + reg.large_mesh_textures.len(), 2);
    let _ = fs::remove_dir_all(&d);
}

/// One quad per entry of `layers` (a value for `set_texture`), with own `small` / `large` layers.
fn quads(id: &str, layers: &[u32], small: Vec<Vec<u8>>, large: Vec<Vec<u8>>) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    for (k, &layer) in layers.iter().enumerate() {
        let y = k as f32;
        pb.set_texture(layer);
        pb.add_quad([[0.0, y, 0.0], [0.0, y + 0.9, 0.0], [0.0, y + 0.9, 1.0], [0.0, y, 1.0]], [-1.0, 0.0, 0.0], [1.0; 4], 0.5, 0.0);
    }
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let opts = MeshImportOptions::target_height(1.0).with_texture_size(if large.is_empty() { 256 } else { 1024 });
    MeshAsset::finish_full_with_options(id, "test", "test", CoordSpace::ManifoldZUp, nodes, vec![pb.finish()], vec![], small, opts)
        .with_large_textures(large)
}

fn used_layers(reg: &AssetRegistry, id: &str) -> Vec<u32> {
    let mut l: Vec<u32> = reg.mesh(id).unwrap().rest_bvh.tris.iter().map(|t| t.tex_layer).collect();
    l.sort_unstable();
    l.dedup();
    l
}

#[test]
fn a_mesh_with_one_kind_of_own_layers_keeps_naming_shared_layers_of_the_other() {
    let small = vec![7u8; MESH_TEX_BYTES];
    let large = vec![9u8; LARGE_MESH_TEX_BYTES];
    let bit = MESH_TEX_LARGE_BIT;
    let mut reg = AssetRegistry::builtin_starter();
    // Shared layers: 256 layers 0 and 1, large layer 0.
    assert_eq!(reg.add_texture_layer(small.clone()).unwrap(), 0);
    assert_eq!(reg.add_texture_layer(small.clone()).unwrap(), 1);
    assert_eq!(reg.add_large_texture_layer(large.clone()).unwrap(), bit);

    // Own large layer + shared 256 layer 1: the 256 triangles still name layer 1.
    reg.add_mesh(quads("own_large", &[bit, 1], vec![], vec![large.clone()]), false).unwrap();
    assert_eq!(used_layers(&reg, "own_large"), vec![1, 1 | bit]);
    // Own 256 layer + shared large layer 0: the large triangles still name large layer 0.
    reg.add_mesh(quads("own_small", &[0, bit], vec![small.clone()], vec![]), false).unwrap();
    assert_eq!(used_layers(&reg, "own_small"), vec![2, bit]);
    assert_eq!((reg.mesh_textures.len(), reg.large_mesh_textures.len()), (3, 2));

    // Shared layers that do not exist are refused, as for a mesh without layers of its own.
    let e = reg.add_mesh(quads("bad_small", &[bit, 5], vec![], vec![large.clone()]), false).unwrap_err();
    assert!(e.contains("texture layer 5"), "{e}");
    let e = reg.add_mesh(quads("bad_large", &[0, 4 | bit], vec![small.clone()], vec![]), false).unwrap_err();
    assert!(e.contains("large texture layer 4"), "{e}");
    assert_eq!((reg.mesh_textures.len(), reg.large_mesh_textures.len()), (3, 2), "a refused mesh added layers");
}
