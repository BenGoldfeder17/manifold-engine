//! Asset-side mesh texture and import cases found in review: a mesh built from a recipe is not
//! also loaded from its `.glb` (whose texture layers would stay in the arrays unused).

use manifold_assets::{AssetRegistry, MeshRecipe, build_mesh_recipe};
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
