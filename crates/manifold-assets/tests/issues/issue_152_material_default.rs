//! Issue #152: `MeshMaterial::default()` is a matte dielectric, not a metal.

use manifold_assets::{MeshMaterial, NO_MESH_TEX};

#[test]
fn the_default_material_is_a_matte_dielectric() {
    let m = MeshMaterial::default();
    assert_eq!(m.metallic, 0.0, "a code-built material must not be metal unless it says so");
    assert_eq!(m.roughness, 1.0);
    let gpu = m.to_gpu(|w| w);
    assert_eq!(gpu.params[0], 1.0);
    assert_eq!(gpu.params[1], 0.0, "the uploaded metallic factor is 0");
}

#[test]
fn a_material_given_only_a_normal_map_stays_dielectric() {
    // The report's case: only a normal map is set, everything else is the default.
    let m = MeshMaterial { name: "bark".into(), normal_layer: 0, ..MeshMaterial::default() };
    assert!(m.needs_table_entry(), "a normal map puts the material in the table");
    assert_eq!(m.to_gpu(|w| w).params[1], 0.0);
}

#[test]
fn the_gltf_specification_defaults_are_still_available() {
    let g = MeshMaterial::gltf_default();
    assert_eq!((g.roughness, g.metallic), (1.0, 1.0));
    assert_eq!(MeshMaterial { metallic: 0.0, ..g }, MeshMaterial::default(), "only metallic differs");
    assert_eq!(g.base_layer, NO_MESH_TEX);
}

#[test]
fn with_surface_sets_and_clamps_both_factors() {
    let m = MeshMaterial::default().with_surface(0.3, 0.9);
    assert_eq!((m.roughness, m.metallic), (0.3, 0.9));
    let c = MeshMaterial::default().with_surface(7.0, -1.0);
    assert_eq!((c.roughness, c.metallic), (1.0, 0.0));
    let n = MeshMaterial::default().with_surface(f32::NAN, f32::INFINITY);
    assert_eq!((n.roughness, n.metallic), (1.0, 0.0), "non-finite values change nothing");
}
