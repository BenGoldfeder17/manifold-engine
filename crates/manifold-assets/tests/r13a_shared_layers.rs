//! Shared `Arc<[u8]>` mesh texture layers and the `TextureSize` / `TextureSizeKey` option (R13a).

use manifold_assets::{
    AssetManifest, AssetRegistry, CoordSpace, LARGE_MESH_TEX_BYTES, MESH_TEX_BYTES, MESH_TEX_LARGE_BIT, MeshAsset,
    MeshImportOptions, MeshNode, PartBuilder, TextureSize, TextureSizeKey,
};
use std::sync::Arc;
use std::time::Instant;

fn mesh_with_small_and_large(id: &str, small: Vec<Vec<u8>>, large: Vec<Vec<u8>>) -> MeshAsset {
    let mut pb = PartBuilder::new(0);
    if !small.is_empty() {
        pb.set_texture(0);
        pb.add_quad(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            [0.0, -1.0, 0.0],
            [1.0; 4],
            0.5,
            0.0,
        );
    }
    if !large.is_empty() {
        pb.set_texture(MESH_TEX_LARGE_BIT);
        pb.add_quad(
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
            [0.0, -1.0, 0.0],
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
        MeshImportOptions::target_height(1.0),
    )
    .with_large_textures(large)
}

#[test]
fn the_registry_shares_the_meshs_layers() {
    let mut reg = AssetRegistry::empty();
    let pre = reg.add_texture_layer(vec![11u8; MESH_TEX_BYTES]).unwrap() as usize;
    assert_eq!(pre, 0);

    let mesh = mesh_with_small_and_large(
        "shared_prop",
        vec![vec![42u8; MESH_TEX_BYTES]],
        vec![vec![99u8; LARGE_MESH_TEX_BYTES]],
    );
    reg.add_mesh(mesh, false).unwrap();

    let stored = reg.mesh("shared_prop").unwrap();
    let base = stored.tex_base as usize;
    let large_base = stored.large_tex_base as usize;
    assert_eq!(base, 1);
    assert_eq!(large_base, 0);
    assert!(
        Arc::ptr_eq(&reg.mesh_textures[base], &stored.textures[0]),
        "registry 256 layer must share the mesh's Arc without copying bytes"
    );
    assert!(
        Arc::ptr_eq(&reg.large_mesh_textures[large_base], &stored.large_textures[0]),
        "registry 1024 layer must share the mesh's Arc without copying bytes"
    );
}

#[test]
fn a_cloned_registry_shares_every_layer() {
    let mut reg = AssetRegistry::empty();
    reg.add_texture_layer(vec![7u8; MESH_TEX_BYTES]).unwrap();
    let mesh = mesh_with_small_and_large(
        "clone_prop",
        vec![vec![15u8; MESH_TEX_BYTES], vec![30u8; MESH_TEX_BYTES]],
        vec![vec![60u8; LARGE_MESH_TEX_BYTES], vec![120u8; LARGE_MESH_TEX_BYTES]],
    );
    reg.add_mesh(mesh, false).unwrap();

    let cloned = reg.clone();
    assert_eq!(cloned.mesh_textures.len(), reg.mesh_textures.len());
    assert_eq!(cloned.large_mesh_textures.len(), reg.large_mesh_textures.len());
    for (a, b) in reg.mesh_textures.iter().zip(&cloned.mesh_textures) {
        assert!(Arc::ptr_eq(a, b), "cloned registry 256 layer must share Arc");
    }
    for (a, b) in reg.large_mesh_textures.iter().zip(&cloned.large_mesh_textures) {
        assert!(Arc::ptr_eq(a, b), "cloned registry 1024 layer must share Arc");
    }
    let m_a = reg.mesh("clone_prop").unwrap();
    let m_b = cloned.mesh("clone_prop").unwrap();
    for (a, b) in m_a.textures.iter().zip(&m_b.textures) {
        assert!(Arc::ptr_eq(a, b));
    }
    for (a, b) in m_a.large_textures.iter().zip(&m_b.large_textures) {
        assert!(Arc::ptr_eq(a, b));
    }
}

#[test]
fn texture_size_keys_parse_and_round_trip() {
    let raw = r#"
[[meshes]]
id = "m_1024"
texture_size = 1024

[[meshes]]
id = "m_2048"
texture_size = 2048

[[meshes]]
id = "m_auto"
texture_size = "auto"

[[meshes]]
id = "m_512"
texture_size = 512

[[meshes]]
id = "m_huge"
texture_size = "huge"
"#;
    let manifest: AssetManifest = toml::from_str(raw).expect("parse manifest with TextureSizeKey");
    let by_id = |id: &str| manifest.meshes.iter().find(|e| e.id == id).unwrap();

    assert_eq!(by_id("m_1024").texture_size, Some(TextureSizeKey::Side(1024)));
    assert_eq!(by_id("m_1024").import_options(1.0).texture_size, TextureSize::S1024);
    assert!(by_id("m_1024").import_warnings().is_empty());

    assert_eq!(by_id("m_2048").texture_size, Some(TextureSizeKey::Side(2048)));
    assert_eq!(by_id("m_2048").import_options(1.0).texture_size, TextureSize::S2048);
    assert!(by_id("m_2048").import_warnings().is_empty());

    assert_eq!(by_id("m_auto").texture_size, Some(TextureSizeKey::Name("auto".into())));
    assert_eq!(by_id("m_auto").import_options(1.0).texture_size, TextureSize::Auto);
    assert!(by_id("m_auto").import_warnings().is_empty());

    assert_eq!(by_id("m_512").import_options(1.0).texture_size, TextureSize::S256);
    let w512 = by_id("m_512").import_warnings();
    assert_eq!(w512.len(), 1, "{w512:?}");
    assert!(w512[0].contains("512") && w512[0].contains("256"), "{w512:?}");

    assert_eq!(by_id("m_huge").import_options(1.0).texture_size, TextureSize::S256);
    let whuge = by_id("m_huge").import_warnings();
    assert_eq!(whuge.len(), 1, "{whuge:?}");
    assert!(whuge[0].contains("huge") && whuge[0].contains("256"), "{whuge:?}");

    // Serialisation of S1024 writes `texture_size = 1024` identically to before; S256 omits it.
    let mut entry_1024 = manifold_assets::starter::MeshManifestEntry {
        id: "poster".into(),
        category: "custom".into(),
        path: "meshes/poster.glb".into(),
        target_height: 1.0,
        ..Default::default()
    };
    entry_1024.set_import_options(&MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::S1024));
    let toml_1024 = toml::to_string(&entry_1024).unwrap();
    assert!(
        toml_1024.lines().any(|l| l.trim() == "texture_size = 1024"),
        "S1024 must serialise as `texture_size = 1024`, got:\n{toml_1024}"
    );

    let mut entry_auto = entry_1024.clone();
    entry_auto.set_import_options(&MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::Auto));
    let toml_auto = toml::to_string(&entry_auto).unwrap();
    assert!(
        toml_auto.lines().any(|l| l.trim() == "texture_size = \"auto\""),
        "Auto must serialise as `texture_size = \"auto\"`, got:\n{toml_auto}"
    );

    let mut entry_256 = entry_1024.clone();
    entry_256.set_import_options(&MeshImportOptions::target_height(1.0));
    let toml_256 = toml::to_string(&entry_256).unwrap();
    assert!(!toml_256.contains("texture_size"), "S256 must omit texture_size, got:\n{toml_256}");
}

#[test]
fn options_from_numbers_keep_todays_rule() {
    let o1024 = MeshImportOptions::target_height(1.0).with_texture_size(1024);
    let o256 = MeshImportOptions::target_height(1.0).with_texture_size(256);
    let o300 = MeshImportOptions::target_height(1.0).with_texture_size(300);
    let o4096 = MeshImportOptions::target_height(1.0).with_texture_size(4096);
    let oauto = MeshImportOptions::target_height(1.0).with_texture_size(TextureSize::Auto);

    assert_eq!(o1024.texture_size, TextureSize::S1024);
    assert_eq!(o256.texture_size, TextureSize::S256);
    assert_eq!(o300.texture_size, TextureSize::S256);
    assert_eq!(o4096.texture_size, TextureSize::S2048);
    assert_eq!(oauto.texture_size, TextureSize::Auto);

    assert!(!o256.wants_large_textures());
    assert!(!o300.wants_large_textures());
    assert!(o1024.wants_large_textures());
    assert!(o4096.wants_large_textures());
    assert!(oauto.wants_large_textures());

    assert_eq!(TextureSize::S256.max_side(), 256);
    assert_eq!(TextureSize::S1024.max_side(), 1024);
    assert_eq!(TextureSize::S2048.max_side(), 2048);
    assert_eq!(TextureSize::Auto.max_side(), 2048);
}

#[test]
#[ignore]
fn bench_add_mesh_four_1024_layers() {
    let four: Vec<Vec<u8>> = (0..4u8).map(|k| vec![k.wrapping_mul(50).wrapping_add(1); LARGE_MESH_TEX_BYTES]).collect();
    let template = mesh_with_small_and_large("bench_four_1024", vec![], four.clone());
    let shared_bytes = template.large_textures.iter().map(|t| t.len()).sum::<usize>();

    let mut head_ms = Vec::with_capacity(10);
    let mut clone_copy_ms = Vec::with_capacity(10);
    for _ in 0..10 {
        // Measure byte-copy cost (what add_mesh previously did cloning Vec<u8> layers).
        let t_copy = Instant::now();
        let copied: Vec<Vec<u8>> = four.to_vec();
        std::hint::black_box(&copied);
        clone_copy_ms.push(t_copy.elapsed().as_secs_f64() * 1000.0);

        let mut reg = AssetRegistry::empty();
        let mesh = template.clone();
        let t0 = Instant::now();
        reg.add_mesh(mesh, false).unwrap();
        head_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert!(Arc::ptr_eq(&reg.large_mesh_textures[0], &reg.mesh("bench_four_1024").unwrap().large_textures[0]));
    }
    head_ms.sort_by(f64::total_cmp);
    clone_copy_ms.sort_by(f64::total_cmp);
    println!(
        "add_mesh four 1024 layers ({:.2} MiB Arc-shared, 0 bytes copied): head median={:.4} ms (prior 16 MiB Vec copy alone={:.4} ms)",
        shared_bytes as f64 / (1024.0 * 1024.0),
        head_ms[5],
        clone_copy_ms[5]
    );
}
