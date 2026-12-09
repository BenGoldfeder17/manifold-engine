//! # Manifold Assets (`manifold-assets`)
//!
//! Unreal-style code-and-data asset pipeline and 440+ file Starter Content Pack for **Manifold Engine**:
//! - glTF 2.0 / `.glb` 3D mesh & animation importer and binary `.glb` exporter (`gltf_mesh`).
//! - 100 built-in multi-genre 3D `.glb` models across Sci-Fi, Architectural, Industrial, Office/Liminal,
//!   Fantasy/Dungeon, Nature, and 12 Articulated Animated NPC Rigs (`mesh_catalog` + `mesh_catalog_ext`).
//! - Stackless skip-pointer SAH BVH builder, portal-boundary duplicator, and CPU ray-BVH twin (`bvh`).
//! - 64-Material band-limited procedural PBR WGSL shader library & seamless `256x256` Albedo / Normal / ORM
//!   multi-channel `.png` texture baker (`materials`).
//! - Procedural RGBA8 wall decor (`4x6` / 24 tiles), floor decal (`4x5` / 20 tiles), billboard sprite
//!   (14 kinds) atlases, bitmap font, and HUD renderer (`atlas`).
//! - `AssetRegistry`, 12 reusable NPC templates, 14 sky presets, 8 multi-genre playable levels, and
//!   `bake_starter_content` Starter Content Pack generator (`starter` + `starter_ext`).

#![forbid(unsafe_code)]

pub mod atlas;
pub mod bvh;
pub mod gltf_mesh;
pub mod materials;
pub mod materials_ext;
pub mod math;
pub mod mesh_catalog;
pub mod mesh_catalog_ext;
pub mod mesh_catalog_mega;
pub mod starter;
pub mod starter_ext;
pub mod starter_mega;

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
pub use starter_ext::{
    NpcTemplateAsset, NpcTemplateManifestEntry, builtin_npc_templates,
    starter_arctic_observatory_blueprint, starter_nexus_citadel_blueprint,
};
pub use starter_mega::{
    mega_environment_presets, mega_npc_templates, starter_physics_proving_grounds_blueprint,
    starter_zen_garden_blueprint,
};

#[cfg(test)]
mod tests {
    use super::*;
    use manifold_core::validate::validate;

    #[test]
    fn pbr_128_materials_wgsl_validates_in_naga() {
        let defs = builtin_material_defs();
        assert_eq!(defs.len(), 128);

        let mut src = manifold_core::wgsl::prelude();
        src.push_str(materials_wgsl());
        src.push_str(
            r#"
@compute @workgroup_size(1)
fn main() {
    for (var id: u32 = 0u; id < 128u; id = id + 1u) {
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
        naga::front::wgsl::parse_str(&src).expect("128-material PBR WGSL library must parse cleanly");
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
    fn all_200_starter_glb_models_build_bvh_and_roundtrip_gltf() {
        let catalog = builtin_mesh_catalog();
        assert_eq!(catalog.len(), 200);
        let mut seen = std::collections::HashSet::new();
        for mesh in &catalog {
            assert!(
                seen.insert(mesh.id.clone()),
                "duplicate mesh id '{}'",
                mesh.id
            );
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
    fn all_10_starter_level_blueprints_compile_and_validate() {
        let levels = starter_level_catalog();
        assert_eq!(levels.len(), 10);
        assert_eq!(builtin_environment_presets().len(), 20);
        assert_eq!(builtin_npc_templates().len() + mega_npc_templates().len(), 20);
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
            for npc in &world.meta.npcs {
                assert!(
                    reg.mesh(&npc.mesh_asset).is_some(),
                    "blueprint '{slug}' NPC '{}' references unknown mesh '{}'",
                    npc.id,
                    npc.mesh_asset
                );
            }
        }
    }
}
