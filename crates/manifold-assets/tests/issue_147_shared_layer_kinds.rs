//! Issue #147: shared texture layers added straight to the registry carry a layer kind, so a
//! shared normal or ORM map is filtered (and reduced) as what it is, not as sRGB colour.

use manifold_assets::mesh_texture::{HUGE_MESH_TEX_SIZE, LARGE_MESH_TEX_SIZE};
use manifold_assets::{AssetRegistry, MESH_TEX_BYTES, MESH_TEX_SIZE, MeshLayerKind, MeshTexClass, mesh_tex_class};

fn striped_layer(side: u32, even: [u8; 4], odd: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((side * side * 4) as usize);
    for _y in 0..side {
        for x in 0..side {
            out.extend_from_slice(if x % 2 == 0 { &even } else { &odd });
        }
    }
    out
}

fn solid_layer(side: u32, px: [u8; 4]) -> Vec<u8> {
    striped_layer(side, px, px)
}

#[test]
fn each_class_records_the_kind_it_was_given() {
    let mut reg = AssetRegistry::empty();
    let c = reg.add_texture_layer(vec![9u8; MESH_TEX_BYTES]).unwrap();
    let n = reg.add_texture_layer_of_kind(solid_layer(MESH_TEX_SIZE, [128, 128, 255, 255]), MeshLayerKind::Normal);
    let n = n.unwrap();
    let d = reg.add_texture_layer_of_kind(vec![200u8; MESH_TEX_BYTES], MeshLayerKind::ORM).unwrap();
    let e = reg.add_texture_layer_of_kind(vec![50u8; MESH_TEX_BYTES], MeshLayerKind::EMISSIVE).unwrap();
    assert_eq!([c, n, d, e], [0, 1, 2, 3]);
    assert_eq!(
        reg.mesh_texture_kinds,
        vec![
            MeshLayerKind::Colour,
            MeshLayerKind::Normal,
            MeshLayerKind::Data,
            MeshLayerKind::Colour
        ]
    );

    let lc = reg.add_large_texture_layer(solid_layer(LARGE_MESH_TEX_SIZE, [1, 2, 3, 255])).unwrap();
    let ln = reg
        .add_large_texture_layer_of_kind(solid_layer(LARGE_MESH_TEX_SIZE, [128, 128, 255, 255]), MeshLayerKind::Normal)
        .unwrap();
    assert_eq!(mesh_tex_class(lc), Some(MeshTexClass::Large));
    assert_eq!(ln, MeshTexClass::Large.word(1));
    assert_eq!(reg.mesh_layer_kind_class(MeshTexClass::Large, 0), MeshLayerKind::Colour);
    assert_eq!(reg.mesh_layer_kind_class(MeshTexClass::Large, 1), MeshLayerKind::Normal);

    let hd = reg
        .add_huge_texture_layer_of_kind(solid_layer(HUGE_MESH_TEX_SIZE, [255, 128, 0, 255]), MeshLayerKind::Data)
        .unwrap();
    assert_eq!(hd, MeshTexClass::Huge.word(0));
    assert_eq!(reg.mesh_layer_kind_class(MeshTexClass::Huge, 0), MeshLayerKind::Data);
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
}

#[test]
fn the_kind_names_of_the_issue_map_onto_the_three_filters() {
    assert_eq!(MeshLayerKind::BASE_COLOUR, MeshLayerKind::Colour);
    assert_eq!(MeshLayerKind::EMISSIVE, MeshLayerKind::Colour);
    assert_eq!(MeshLayerKind::ORM, MeshLayerKind::Data);
}

#[test]
fn a_large_normal_or_orm_layer_that_does_not_fit_is_reduced_as_its_kind() {
    let mut reg = AssetRegistry::empty();
    reg.set_large_texture_capacity(0);

    // Alternating +x and +y columns: the mean of each 4x4 block is (0.5, 0.5, 0), length ~0.707.
    let normal = striped_layer(LARGE_MESH_TEX_SIZE, [255, 128, 128, 255], [128, 255, 128, 255]);
    let n = reg.add_large_texture_layer_of_kind(normal, MeshLayerKind::Normal).unwrap();
    assert_eq!(mesh_tex_class(n), Some(MeshTexClass::Standard), "demoted to the 256 array");
    assert_eq!(reg.mesh_layer_kind(false, n as usize), MeshLayerKind::Normal);
    for &p in reg.mesh_textures[n as usize].as_chunks::<4>().0 {
        let v = [0, 1, 2].map(|i| 2.0 * (p[i] as f32 / 255.0) - 1.0);
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((len - 1.0).abs() <= 2.0 / 127.0, "reduced normal {p:?} is not a unit vector");
        assert!(p[3].abs_diff(180) <= 2, "expected the mean length (~180) in alpha, got {}", p[3]);
    }

    // Occlusion/roughness/metal bytes average as stored: g = 128, where a colour filter gives 188.
    let orm = striped_layer(LARGE_MESH_TEX_SIZE, [255, 0, 255, 255], [255, 255, 255, 255]);
    let d = reg.add_large_texture_layer_of_kind(orm.clone(), MeshLayerKind::Data).unwrap();
    assert_eq!(reg.mesh_layer_kind(false, d as usize), MeshLayerKind::Data);
    assert!(reg.mesh_textures[d as usize].as_chunks::<4>().0.iter().all(|&p| p == [255, 128, 255, 255]));

    // The old function still reduces as colour.
    let c = reg.add_large_texture_layer(orm).unwrap();
    assert_eq!(reg.mesh_layer_kind(false, c as usize), MeshLayerKind::Colour);
    assert!(reg.mesh_textures[c as usize].as_chunks::<4>().0.iter().all(|&p| p == [255, 188, 255, 255]));
    assert_eq!(reg.warnings.len(), 3, "{:?}", reg.warnings);
}

#[test]
fn a_huge_data_layer_that_does_not_fit_is_reduced_as_data() {
    let mut reg = AssetRegistry::empty();
    reg.set_huge_texture_capacity(0);
    let orm = striped_layer(HUGE_MESH_TEX_SIZE, [255, 0, 255, 255], [255, 255, 255, 255]);
    let w = reg.add_huge_texture_layer_of_kind(orm, MeshLayerKind::Data).unwrap();
    assert_eq!(w, MeshTexClass::Large.word(0));
    assert_eq!(reg.mesh_layer_kind_class(MeshTexClass::Large, 0), MeshLayerKind::Data);
    assert!(reg.large_mesh_textures[0].as_chunks::<4>().0.iter().all(|&p| p == [255, 128, 255, 255]));
}

#[test]
fn set_mesh_layer_kind_retags_a_layer_and_bumps_its_revision() {
    let mut reg = AssetRegistry::empty();
    let small = reg.add_texture_layer(vec![128u8; MESH_TEX_BYTES]).unwrap();
    // A layer a game pushed itself has no kind entry yet.
    reg.mesh_textures.push(vec![128u8; MESH_TEX_BYTES].into());
    let large = reg.add_large_texture_layer(solid_layer(LARGE_MESH_TEX_SIZE, [128, 128, 255, 255])).unwrap();

    let (rev_s, rev_l) = (reg.mesh_textures_revision(), reg.large_mesh_textures_revision());
    reg.set_mesh_layer_kind(1, MeshLayerKind::Data).unwrap();
    reg.set_mesh_layer_kind(large, MeshLayerKind::Normal).unwrap();
    assert_eq!(reg.mesh_layer_kind(false, small as usize), MeshLayerKind::Colour);
    assert_eq!(reg.mesh_layer_kind(false, 1), MeshLayerKind::Data);
    assert_eq!(reg.mesh_layer_kind(true, 0), MeshLayerKind::Normal);
    assert!(reg.mesh_textures_revision() > rev_s);
    assert!(reg.large_mesh_textures_revision() > rev_l);

    // Setting the same kind again changes nothing.
    let rev_l = reg.large_mesh_textures_revision();
    reg.set_mesh_layer_kind(large, MeshLayerKind::Normal).unwrap();
    assert_eq!(reg.large_mesh_textures_revision(), rev_l);

    assert!(reg.set_mesh_layer_kind(2, MeshLayerKind::Data).is_err(), "layer 2 does not exist");
    assert!(reg.set_mesh_layer_kind(MeshTexClass::Huge.word(0), MeshLayerKind::Data).is_err());
    assert!(reg.set_mesh_layer_kind(manifold_assets::NO_MESH_TEX, MeshLayerKind::Data).is_err());
}

#[test]
fn a_layer_of_any_kind_follows_the_overflow_policy() {
    // Issue #135's `TextureOverflow::Error` covers the `_of_kind` forms too: a layer that does
    // not fit is an error and nothing is stored, instead of being reduced as its kind.
    let mut reg = AssetRegistry::empty();
    reg.set_large_texture_capacity(0);
    reg.set_huge_texture_capacity(0);
    reg.set_texture_overflow(manifold_assets::TextureOverflow::Error);
    let normal = solid_layer(LARGE_MESH_TEX_SIZE, [128, 128, 255, 255]);
    let err = reg.add_large_texture_layer_of_kind(normal, MeshLayerKind::Normal).unwrap_err();
    assert!(err.contains("1024 array is full"), "{err}");
    let orm = solid_layer(HUGE_MESH_TEX_SIZE, [255, 128, 0, 255]);
    let err = reg.add_huge_texture_layer_of_kind(orm.clone(), MeshLayerKind::Data).unwrap_err();
    assert!(err.contains("2048 array is full"), "{err}");
    assert!(reg.mesh_textures.is_empty() && reg.large_mesh_textures.is_empty() && reg.huge_mesh_textures.is_empty());
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
    // With the default policy the same call reduces the layer and keeps its kind.
    reg.set_texture_overflow(manifold_assets::TextureOverflow::Demote);
    let w = reg.add_huge_texture_layer_of_kind(orm, MeshLayerKind::Data).unwrap();
    assert_eq!(mesh_tex_class(w), Some(MeshTexClass::Standard));
    assert_eq!(reg.mesh_layer_kind(false, w as usize), MeshLayerKind::Data);
}
