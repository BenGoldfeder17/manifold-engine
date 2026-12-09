//! # Manifold Assets (`manifold-assets`)
//!
//! Unreal-style code-and-data asset pipeline and 206-file Starter Content Pack for **Manifold Engine**:
//! - glTF 2.0 / `.glb` 3D mesh & animation importer and binary `.glb` exporter (`gltf_mesh`).
//! - 40 built-in multi-genre 3D `.glb` models across Sci-Fi, Architectural, Industrial, Office/Liminal,
//!   Fantasy/Dungeon, and Nature/Characters (`mesh_catalog`).
//! - Stackless skip-pointer SAH BVH builder, portal-boundary duplicator, and CPU ray-BVH twin (`bvh`).
//! - 32-Material band-limited procedural PBR WGSL shader library & seamless `256x256` Albedo / Normal / ORM
//!   multi-channel `.png` texture baker (`materials`).
//! - Procedural RGBA8 wall decor (`4x4`), floor decal (`4x3`), billboard sprite (`6x3x4`) atlases,
//!   bitmap font, and HUD renderer (`atlas`).
//! - `AssetRegistry` & `bake_starter_content` 206-file Starter Content Pack generator (`starter`).

#![forbid(unsafe_code)]

pub mod atlas;
pub mod bvh;
pub mod gltf_mesh;
pub mod materials;
pub mod math;
pub mod mesh_catalog;
pub mod starter;

pub use atlas::{
    AtlasImage, AtlasRect, SPRITE_COLS, SPRITE_ROWS, SPRITE_TILE_H, SPRITE_TILE_W, decal_atlas,
    decor_atlas, draw_hud_rgba, draw_text, sprite_atlas,
};
pub use bvh::{
    BVH_SENTINEL, BuiltBvh, CpuMeshHit, GpuBvhNode, GpuMeshInst, GpuMeshTri,
    INST_FLAG_HIGHLIGHTED, INST_FLAG_MIRRORED, INST_FLAG_PORTAL_DUP, MESH_TEX_SIZE, MeshGpuFrame,
    NO_MESH_TEX, append_bvh_to_frame, build_bvh, cpu_ray_mesh_in_cell, place_bvh_instance_in_world,
};
pub use gltf_mesh::{
    CoordSpace, MeshAsset, builtin_cargo_crate, builtin_column_pillar, builtin_mesh_catalog,
    builtin_obelisk_core, builtin_sentinel_construct, builtin_survey_drone, load_gltf_from_bytes,
    load_gltf_from_path,
};
pub use materials::{
    MaterialAssetDef, PbrTextureMaps, bake_material_swatch_rgba, bake_pbr_texture_maps,
    builtin_material_defs, materials_wgsl,
};
pub use starter::{
    AssetManifest, AssetRegistry, BakedAssetSummary, EnvironmentPreset, MeshPlacement,
    bake_starter_content, builtin_environment_presets, starter_euclidean_blueprint,
    starter_industrial_warehouse_blueprint, starter_level_catalog, starter_marble_museum_blueprint,
    starter_medieval_sanctum_blueprint, starter_non_euclidean_blueprint,
    starter_scifi_reactor_blueprint,
};

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::validate::validate;

    #[test]
    fn pbr_32_materials_wgsl_validates_in_naga() {
        let defs = builtin_material_defs();
        assert_eq!(defs.len(), 32);

        let mut src = manifold_core::wgsl::prelude();
        src.push_str(materials_wgsl());
        src.push_str(
            r#"
@compute @workgroup_size(1)
fn main() {
    for (var id: u32 = 0u; id < 32u; id = id + 1u) {
        var m: MatIn;
        m.mat = id;
        m.surf = 0u;
        m.uv = vec2<f32>(0.35, 0.65);
        m.cell_hash = 42u;
        m.zone = 0u;
        m.footprint = 0.01;
        m.light_level = 1.0;
        m.light_kind = 1u;
        m.time = 0.5;
        let s = evaluate_material(m);
        if (s.rough < 0.0) {}
    }
}
"#,
        );
        naga::front::wgsl::parse_str(&src).expect("32-material PBR WGSL library must parse cleanly");
    }

    #[test]
    fn pbr_texture_baker_produces_albedo_normal_and_orm_maps() {
        let defs = builtin_material_defs();
        let maps = bake_pbr_texture_maps(&defs[7], 64); // brick
        assert_eq!(maps.albedo_rgba.len(), 64 * 64 * 4);
        assert_eq!(maps.normal_rgba.len(), 64 * 64 * 4);
        assert_eq!(maps.orm_rgba.len(), 64 * 64 * 4);
    }

    #[test]
    fn all_40_starter_glb_models_build_bvh_and_roundtrip_gltf() {
        let catalog = builtin_mesh_catalog();
        assert_eq!(catalog.len(), 40);
        for mesh in &catalog {
            assert!(
                !mesh.rest_bvh.tris.is_empty(),
                "mesh '{}' must have non-empty BVH triangles",
                mesh.id
            );
            let glb_bytes = mesh.export_glb_bytes();
            assert_eq!(&glb_bytes[0..4], b"glTF");
            let mut tex = Vec::new();
            let reimported =
                load_gltf_from_bytes(&mesh.id, &glb_bytes, mesh.target_height, &mut tex)
                    .unwrap_or_else(|e| panic!("GLB roundtrip failed for '{}': {e}", mesh.id));
            assert_eq!(reimported.rest_bvh.tris.len(), mesh.rest_bvh.tris.len());
        }
    }

    #[test]
    fn all_6_starter_level_blueprints_compile_and_validate() {
        let levels = starter_level_catalog();
        assert_eq!(levels.len(), 6);
        let reg = AssetRegistry::builtin_starter();
        for (slug, _, bp) in levels {
            let world = bp
                .compile()
                .unwrap_or_else(|e| panic!("blueprint '{slug}' failed to compile: {e}"));
            let rep = validate(&world);
            assert!(
                rep.ok(),
                "blueprint '{slug}' validation errors: {:?}",
                rep.errors
            );
            for actor in &world.meta.actors {
                if let Some(mesh_id) = &actor.mesh_asset {
                    assert!(
                        reg.mesh(mesh_id).is_some(),
                        "blueprint '{slug}' references unknown mesh '{mesh_id}'"
                    );
                }
            }
        }
    }
}
