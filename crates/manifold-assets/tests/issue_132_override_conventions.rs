//! Issue #132: material overrides share the `1024` / `2048` arrays and the byte budget with mesh
//! textures, and their default conventions (DirectX normals, legacy layout) differ from what the
//! realism kit writes. The pools are now visible (`texture_pool_usage`,
//! `material_override_side`) and the kit's conventions are one call
//! (`MaterialOverride::gl_upright`, `KitSurfaceEntry::material_override`).

use manifold_assets::atlas::AtlasImage;
use manifold_assets::realism_kit::{KitGroup, KitOptions, KitProfile, MemorySink, generate_into};
use manifold_assets::{
    AssetRegistry, GAME_MATERIAL_FIRST, LARGE_MESH_TEX_BYTES, MaterialOverride, MeshTexClass, NormalConvention,
    SurfaceLayout,
};

fn image(side: u32, v: u8) -> AtlasImage {
    AtlasImage { width: side, height: side, rgba: vec![v; (side * side * 4) as usize] }
}

#[test]
fn new_keeps_the_engine_defaults_and_gl_upright_is_the_kit_convention() {
    let plain = MaterialOverride::new(image(8, 1));
    assert_eq!((plain.normal_convention, plain.image_upright), (NormalConvention::DirectX, false));
    assert_eq!(NormalConvention::default(), NormalConvention::DirectX);
    assert_eq!(SurfaceLayout::default().normal_convention, NormalConvention::DirectX);

    let gl = MaterialOverride::gl_upright(image(8, 1));
    assert_eq!((gl.normal_convention, gl.image_upright), (NormalConvention::OpenGl, true));
    // Everything else is as `new`.
    let mut expect = MaterialOverride::new(image(8, 1));
    expect.normal_convention = NormalConvention::OpenGl;
    expect.image_upright = true;
    assert_eq!(gl, expect);

    let chained = MaterialOverride::gl_upright(image(8, 1))
        .with_normal(image(8, 2))
        .with_orm(image(8, 3))
        .with_emissive([1.0, 0.5, 0.0], 2.0)
        .with_world_uv(4.0)
        .with_macro_strength(0.5);
    assert_eq!(chained.normal.as_ref().unwrap().rgba[0], 2);
    assert_eq!(chained.orm.as_ref().unwrap().rgba[0], 3);
    assert_eq!((chained.emissive, chained.emissive_strength), ([1.0, 0.5, 0.0], 2.0));
    assert!(chained.world_uv);
    assert_eq!((chained.scale, chained.macro_strength), (4.0, 0.5));
    let dx = chained.clone().with_conventions(NormalConvention::DirectX, false).with_scale(0.5);
    assert_eq!((dx.normal_convention, dx.image_upright, dx.scale), (NormalConvention::DirectX, false, 0.5));

    // The layout reaches the registry.
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(GAME_MATERIAL_FIRST, chained).unwrap();
    let lay = reg.custom_pbr_layout[GAME_MATERIAL_FIRST as usize];
    assert_eq!((lay.normal_convention, lay.image_upright, lay.world_uv), (NormalConvention::OpenGl, true, true));
}

#[test]
fn a_kit_surface_entry_builds_an_override_with_its_own_conventions() {
    let opts = KitOptions { seed: 7, profile: KitProfile::Quick, groups: vec![KitGroup::Surfaces] };
    let mut sink = MemorySink::default();
    let manifest = generate_into(&opts, &mut sink).expect("kit surfaces");
    let entry = manifest.surfaces.first().expect("a kit surface");
    assert_eq!(entry.normal_convention, "opengl");
    assert!(entry.upright);
    assert_eq!(entry.override_convention(), NormalConvention::OpenGl);

    let ov = entry.material_override(image(8, 1), image(8, 2), image(8, 3));
    let gl = MaterialOverride::gl_upright(image(8, 1));
    assert_eq!((ov.normal_convention, ov.image_upright), (gl.normal_convention, gl.image_upright));
    assert!(ov.world_uv && ov.normal.is_some() && ov.orm.is_some());
    assert_eq!(ov.scale, entry.facts["world_uv_scale_cells"] as f32);
    let mut reg = AssetRegistry::empty();
    reg.set_material_override(GAME_MATERIAL_FIRST, ov).expect("a kit override is valid as built");

    let mut dx = entry.clone();
    dx.normal_convention = "DirectX".into();
    dx.upright = false;
    let ov = dx.material_override(image(8, 1), image(8, 2), image(8, 3));
    assert_eq!((ov.normal_convention, ov.image_upright), (NormalConvention::DirectX, false));
}

#[test]
fn overrides_and_mesh_layers_count_against_the_same_class_and_budget() {
    let mut reg = AssetRegistry::empty();
    reg.set_large_texture_capacity(5);
    // A mesh layer registered first takes one of the five 1024 layers.
    reg.add_large_texture_layer(vec![9; LARGE_MESH_TEX_BYTES]).unwrap();
    reg.set_material_override(10, MaterialOverride::new(image(1024, 1))).unwrap();
    assert_eq!(reg.material_override_side(10), Some(1024));
    assert_eq!(reg.material_override_side(11), None);
    let u = reg.texture_pool_usage();
    assert_eq!((u.large.mesh_layers, u.large.override_layers, u.large.capacity), (1, 3, 5));
    assert_eq!((u.large.used(), u.large.free()), (4, 1));
    assert_eq!(u.bytes, 4 * MeshTexClass::Large.bytes_with_mips());
    assert_eq!((u.bytes, u.budget), (reg.texture_bytes(), reg.texture_budget()));

    // One layer is left, an override needs three: the later override is the one demoted.
    reg.set_material_override(11, MaterialOverride::new(image(1024, 2))).unwrap();
    assert_eq!(reg.material_override_side(11), Some(256));
    assert_eq!(reg.material_override_side(10), Some(1024), "the earlier one keeps its detail");
    let w = reg.warnings.last().expect("a demotion warning");
    assert!(w.contains("slot 11") && w.contains("1024 array is full (5 layers"), "{w}");
    let u = reg.texture_pool_usage();
    assert_eq!((u.standard.override_layers, u.large.override_layers), (3, 3));

    // A native 256 override never touches the large pool, and a small image stays in its class.
    reg.set_material_override(12, MaterialOverride::new(image(64, 3))).unwrap();
    assert_eq!(reg.material_override_side(12), Some(256));
    assert_eq!(reg.texture_pool_usage().large.used(), 4);
}
