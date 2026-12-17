//! # Manifold Assets (`manifold-assets`)
//!
//! Unreal-style code-and-data asset pipeline and 837-file Starter Content Pack for **Manifold Engine**:
//! - glTF 2.0 / `.glb` 3D mesh & animation importer (`gltf_import`: every clip, LINEAR / STEP /
//!   CUBICSPLINE, hardened against malformed files) and a binary `.glb` exporter that round-trips
//!   nodes, materials, textures and animation (`gltf_export`), around the mesh model in `gltf_mesh`.
//! - 200 built-in multi-genre 3D `.glb` models across 9 categories, including 24 articulated
//!   animated NPCs & creatures (`mesh_catalog` + `mesh_catalog_ext` + `mesh_catalog_mega`).
//! - Stackless skip-pointer binned-SAH BVH builder, portal-boundary duplicator, and CPU ray-BVH twin (`bvh`).
//! - 128-material band-limited procedural PBR WGSL shader library & seamless `256x256` Albedo /
//!   Normal / ORM multi-channel `.png` texture baker (`materials` + `materials_ext`).
//! - Procedural RGBA8 wall decor (`4x8` / 32 tiles), floor decal (`4x7` / 28 tiles) and billboard
//!   sprite (18 kinds) atlases, bitmap font, and HUD renderer (`atlas`); each tile count includes
//!   the empty `NONE` id 0.
//! - `AssetRegistry` (with runtime `add_mesh` / `add_texture_layer`), 20 reusable NPC templates,
//!   20 sky presets, 10 multi-genre playable levels, and the `bake_starter_content` Starter Content
//!   Pack generator (`starter` + `starter_ext` + `starter_mega`).
//! - The Universal Asset Forge (`forge`) and the shared catalog readers/writers (`catalog_io`).
//! - Public PNG / JPEG decoders and `PbrSet`, the shared albedo / normal / ORM / height set type (`pbr_set`).
//! - The generated realism calibration kit (`realism_kit`: glTF writer, calibration meshes, reference maps, `kit.toml`).

#![forbid(unsafe_code)]

pub mod atlas;
pub mod bvh;
pub mod bvh_clip;
pub mod bvh_ordered;
pub mod catalog_io;
pub mod forge;
mod frame_cache;
pub mod gltf_export;
pub mod gltf_import;
pub mod gltf_mesh;
pub mod inst_tint;
pub mod line;
pub mod materials;
pub mod materials_ext;
pub mod math;
pub mod mesh_catalog;
pub mod mesh_catalog_ext;
pub mod mesh_catalog_mega;
pub mod mesh_handle;
pub mod mesh_lod;
pub mod mesh_material;
mod mesh_material_slots;
pub mod mesh_texture;
pub mod opacity_micromap;
pub mod override_cache;
pub mod pbr_set;
mod pose_eval;
mod pose_pool;
pub mod realism_kit;
mod recipe_anim;
mod recipe_check;
pub mod starter;
pub mod starter_ext;
pub mod starter_mega;
pub mod tangents;
pub mod texture_pools;
pub mod tri_material_bits;
pub mod vertex_color;
mod vertex_colour_bake;

pub use atlas::{
    AtlasImage, AtlasRect, DECAL_TILE, SPRITE_COLS, SPRITE_ROWS, SPRITE_TILE_H, SPRITE_TILE_W, decal_atlas,
    decor_atlas, draw_hud_rgba, draw_text, sprite_atlas,
};
pub use atlas::{
    CustomDecal, CustomSpriteKind, DecalAtlas, DecalLook, SPRITE_KINDS_PER_BLOCK, SpriteAtlas, builtin_decal_look,
    decal_atlas_with, decal_tile_from_image, sprite_atlas_with, sprite_sheet_from_image,
};
pub use bvh::{
    BVH_SENTINEL, BuiltBvh, CpuMeshHit, DeformBvhMeta, GpuBvhNode, GpuMeshInst, GpuMeshTri, INST_FLAG_HIGHLIGHTED,
    INST_FLAG_MIRRORED, INST_FLAG_PORTAL_DUP, MAX_FRAME_INSTANCES, MAX_FRAME_TRIS, MAX_LEAF_TRIS, MAX_MESH_TRIS,
    MESH_TEX_SIZE, MeshGpuFrame, MeshPool, NO_MESH_TEX, POOL_COMPACT_MIN_DEAD_TRIS, PoolEntry, PoolKey,
    REFIT_MAX_AREA_GROWTH, append_bvh_to_frame, build_bvh, cpu_ray_mesh_in_cell, cpu_ray_mesh_in_cell_textured,
    place_bvh_instance_in_world, refit_bvh, refit_bvh_from, tri_alpha,
};
pub use bvh::{
    EMISSIVE_MESH_THRESHOLD_NITS, EmissiveLightShape, EmissiveMeshLight, INST_CUTOUT_LEVEL_MASK,
    INST_CUTOUT_LEVEL_SHIFT, INST_FLAG_CLIPPED_BVH, INST_FLAG_NO_PRIMARY, INST_FLAG_NO_SECONDARY, INST_FLAG_NO_SHADOW,
    INST_FLAG_ORDERED_BVH, INST_FLAG_SAMPLED_EMITTER, INST_FLAG_SHADOW_ONLY, INST_FLAG_VIEWMODEL, MESH_TILT_EPSILON,
    MeshTilt, TRI_FLAG_DOUBLE_SIDED, TRI_FLAG_HASHED_ALPHA, TRI_FLAG_NO_SECONDARY, TRI_FLAG_NO_SHADOW,
    TRI_FLAG_TRANSMISSIVE, TRI_FLAG_VERTEX_COLOR, TRI_MATERIAL_MASK, TRI_MATERIAL_SHIFT, VIEW_MODEL_REACH,
    cpu_ray_view_model, extract_emissive_lights_for_frame, footprint_radius_tilted, invert_c2l,
    make_gpu_mesh_inst_tilted, mesh_axes, place_bvh_instance_in_world_tilted, place_view_model_instance,
};
pub use bvh::{MAX_INSTANCE_COPY_STEPS, instance_unfold_limits, tri_passes_filter};
pub use bvh::{cpu_ray_mesh_in_cell_layers, cpu_ray_view_model_layers, tri_alpha_layers, tri_alpha_layers_stored};
pub use forge::{
    BuiltinKind, ForgeBuildSummary, ForgedPbrOutput, MaterialRecipe, MeshNodeRecipe, MeshPartRecipe, MeshRecipe,
    MusicRecipe, NpcCreateParams, SfxRecipe, UNBOUND_MATERIAL_ID, asset_schema_example, build_material_recipe,
    build_mesh_recipe, build_music_recipe, build_recipes, build_sfx_recipe, builtin_ids, check_builtin_collision,
    choose, create_level_asset, create_npc_asset, create_sky_asset, encode_music_recipe_wav, encode_sfx_recipe_wav,
    import_audio_file, import_image_as_pbr, import_mesh_file, is_builtin_id, is_windows_reserved_name, load_rgba_256,
    mesh_recipe_from_template, music_recipe_from_mood, parse_color, resolve_override_slot, sanitize_slug,
    sfx_recipe_from_preset, sobel_normal_from_heights, studio_preview_blueprint,
};
pub use forge::{MESH_INTERPOLATIONS, MeshClipRecipe, MeshTrackRecipe};
pub use forge::{MeshImportResult, import_mesh_file_with_options, import_mesh_file_with_report};
pub use frame_cache::{
    CACHE_KEEP_BUILDS, DEFAULT_MESH_POOL_BUDGET_TRIS, FrameBuildStats, FrameBuildTimings, MAX_POSE_THREADS,
    POSE_PARALLEL_MIN_TRIS, TOPOLOGY_MAX_AGE_BUILDS,
};
pub use gltf_mesh::{
    AnimChannel, AnimationClip, ChannelValues, CoordSpace, ImportLimits, Interpolation, MESH_TEX_BYTES, MeshAsset,
    MeshNode, MeshPart, PartBuilder, builtin_cargo_crate, builtin_column_pillar, builtin_mesh_catalog,
    builtin_obelisk_core, builtin_sentinel_construct, builtin_survey_drone, export_glb, load_gltf_bytes,
    load_gltf_bytes_with_limits, load_gltf_from_bytes, load_gltf_from_path, load_gltf_path,
};
pub use gltf_mesh::{
    FALLBACK_TARGET_HEIGHT, ImportReport, MAX_SPLIT_EXTENT_CELLS, MeshImportOptions, MeshOrigin, MeshSizing,
    SplitLimits, TextureSize, TextureSizeKey, load_gltf_bytes_split_with_limits, load_gltf_bytes_split_with_report,
    load_gltf_bytes_with_options, load_gltf_bytes_with_options_and_limits, load_gltf_bytes_with_report,
    load_gltf_path_split_with_limits, load_gltf_path_split_with_report, load_gltf_path_with_options,
    load_gltf_path_with_report, split_mesh_asset,
};
pub use gltf_mesh::{MAX_SKIN_INFLUENCES, MeshSkin, PartSkin, PartSurface, Skin};
pub use gltf_mesh::{MeshBounds, MeshBuilder};
pub use inst_tint::{pack_inst_tint, unpack_inst_tint};
pub use line::{LINE_DEFAULT_MAX_WIDTH, LINE_PROXY_FIT, LineBuilder, LineSegment, TRI_FLAG_LINE, line_segment};
pub use materials::{
    MaterialAssetDef, PbrTextureMaps, bake_material_swatch_rgba, bake_pbr_texture_maps, builtin_material_defs,
    cell_proc_metallic_wgsl, materials_wgsl,
};
pub use mesh_handle::MeshHandle;
pub use mesh_lod::{MAX_MESH_LODS, MeshLod};
pub use mesh_material::{
    GpuMeshMaterial, MESH_MAT_ALPHA_CUTOFF_SHIFT, MESH_MAT_AUTHORED, MESH_MAT_DOUBLE_SIDED, MESH_MAT_GRAIN_OFF,
    MESH_MAT_GRAIN_ON, MESH_MAT_NO_LIGHT, MESH_MAT_NORMAL_GREEN_DOWN, MESH_MAT_SAMPLED_EMITTER,
    MESH_MAT_SUBSURFACE_SHIFT, MESH_MAT_THIN, MESH_MAT_TRANSLUCENCY_SHIFT, MESH_MAT_TRANSLUCENT_FOLIAGE,
    MESH_MAT_TRANSMISSION_SHIFT, MESH_MAT_TRANSMISSIVE, MESH_MATERIAL_COUNT, MeshMaterial, NO_MESH_MATERIAL,
};
pub use mesh_material::{GrainMode, MeshNormalConvention, SubsurfaceClass};
pub use mesh_material::{SUBSURFACE_WRAP_MARBLE, SUBSURFACE_WRAP_SKIN, SUBSURFACE_WRAP_WAX};
pub use mesh_texture::{
    COVERAGE_REFERENCE_CUTOFF, LARGE_MESH_TEX_BYTES, LARGE_MESH_TEX_SIZE, MESH_TEX_CLASS_MASK, MESH_TEX_HUGE_BITS,
    MESH_TEX_INDEX_MASK, MESH_TEX_LARGE_BIT, MeshLayerKind, is_large_layer, layer_mip_chain, mip_chain,
    mip_level_count, resample_rgba_box,
};
pub use mesh_texture::{
    HUGE_MESH_TEX_BYTES, HUGE_MESH_TEX_SIZE, MeshTexClass, is_huge_layer, mesh_tex_class, mesh_tex_index,
    reduce_layer_of_kind,
};
pub use mesh_texture::{MESH_TEX_SHARED_BIT, is_shared_layer, shared_layer, shared_layer_index};
pub use opacity_micromap::pack_opacity_micromap;
pub use override_cache::OverrideCache;
pub use pbr_set::{HeightMap, PbrSet, decode_image_rgba8, decode_png_gray16, load_image_rgba8};
pub use pose_pool::{POSE_KEEP_BUILDS, POSE_MIN_TRIS_PER_THREAD};
pub use starter::LARGE_MESH_TEXTURE_LAYERS;
pub use starter::{
    AssetManifest, AssetRegistry, BASELINE_TEXTURE_LAYERS, BakedAssetSummary, CustomSlotMeta, EnvironmentPreset,
    GAME_MATERIAL_FIRST, MAX_CUSTOM_PBR_LAYERS, MAX_MESH_TEXTURE_LAYERS, MAX_TEXTURE_LAYERS, MaterialOverride,
    MeshPlacement, bake_starter_content, builtin_environment_presets, starter_euclidean_blueprint,
    starter_industrial_warehouse_blueprint, starter_level_catalog, starter_marble_museum_blueprint,
    starter_medieval_sanctum_blueprint, starter_non_euclidean_blueprint, starter_scifi_reactor_blueprint,
};
pub use starter::{DEFAULT_TEXTURE_BUDGET, HUGE_MESH_TEXTURE_LAYERS, MAX_CLASS_ARRAY_BYTES};
pub use starter::{MAX_OVERRIDE_SCROLL, checked_anti_tiling, checked_macro_hue, checked_scroll};
pub use starter::{MeshMaterialKeys, apply_material_keys};
pub use starter::{NormalConvention, SurfaceLayout, checked_macro_strength, checked_slot_scale, scale_seam_warning};
pub use starter_ext::{
    NpcTemplateAsset, NpcTemplateManifestEntry, builtin_npc_templates, starter_arctic_observatory_blueprint,
    starter_nexus_citadel_blueprint,
};
pub use starter_mega::{
    mega_environment_presets, mega_npc_templates, starter_physics_proving_grounds_blueprint,
    starter_zen_garden_blueprint,
};
pub use tangents::{
    TANGENT_ANGLE_BITS, TANGENT_ANGLE_MASK, TANGENT_PRESENT_BIT, TANGENT_SIGN_BIT, decode_tangent_angle,
    encode_tangent_angle, generate_part_tangents, generate_tangents, pack_tri_tangents, tangent_basis,
    unpack_tri_tangents,
};
pub use texture_pools::{TextureClassUsage, TextureOverflow, TexturePoolUsage};
pub use tri_material_bits::pack_material_bits;
pub use vertex_color::{
    VERTEX_COLOR_BITS, VERTEX_COLOR_MAX, pack_vertex_colors, unpack_vertex_colors, vertex_color_eligible,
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
            assert!(seen.insert(mesh.id.clone()), "duplicate mesh id '{}'", mesh.id);
            assert!(!mesh.rest_bvh.tris.is_empty(), "mesh '{}' must have non-empty BVH triangles", mesh.id);
            let glb_bytes = mesh.export_glb_bytes();
            assert_eq!(&glb_bytes[0..4], b"glTF");
            let mut tex = Vec::new();
            let reimported = load_gltf_from_bytes(&mesh.id, &glb_bytes, mesh.target_height, &mut tex)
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
            let world = bp.compile().unwrap_or_else(|e| panic!("blueprint '{slug}' failed to compile: {e}"));
            let rep = validate(&world);
            assert!(rep.ok(), "blueprint '{slug}' validation errors: {:?}", rep.errors);
            for actor in &world.meta.actors {
                if let Some(mesh_id) = &actor.mesh_asset {
                    assert!(reg.mesh(mesh_id).is_some(), "blueprint '{slug}' references unknown mesh '{mesh_id}'");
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

    #[test]
    fn rebake_keeps_forged_registrations() {
        let tmp = std::env::temp_dir().join(format!("manifold_rebake_merge_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        bake_starter_content(&tmp).expect("first bake");
        let sfx = sfx_recipe_from_preset("rebake_ping", "laser", None, None).unwrap();
        build_sfx_recipe(&tmp, &sfx).unwrap();
        create_level_asset(&tmp, "rebake_arena", "hybrid", "physics", false).unwrap();

        bake_starter_content(&tmp).expect("second bake");
        let audio = catalog_io::read_audio_center(&tmp).unwrap().unwrap();
        assert!(audio.entries.iter().any(|e| e.id == "rebake_ping"));
        let playlist = catalog_io::read_playlist(&tmp).unwrap().unwrap();
        assert!(playlist.levels.iter().any(|l| l.id == "rebake_arena"));
        assert_eq!(playlist.levels.len(), 11);
        let manifest = catalog_io::read_manifest(&tmp).unwrap().unwrap();
        assert!(manifest.audio.iter().any(|e| e.id == "rebake_ping"));
        assert!(manifest.levels.iter().any(|e| e.id == "rebake_arena"));
        assert_eq!(manifest.total_files, catalog_io::manifest_total_files(&manifest));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn asset_forge_creates_builds_and_imports_every_asset_kind() {
        let tmp = std::env::temp_dir().join(format!("manifold_forge_unit_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. All 8 mesh templates compile, serialize TOML, export GLB, and roundtrip glTF!
        for tpl in ["prop", "npc", "vehicle", "weapon", "tree", "crystal", "pillar", "creature"] {
            let slug = format!("forged_{tpl}");
            let recipe = mesh_recipe_from_template(&slug, tpl, "#38ccf8", "gold", None, None).expect("template recipe");
            let (_, glb_path, asset) = build_mesh_recipe(&tmp, &recipe).expect("build mesh");
            assert!(glb_path.is_file());
            assert!(!asset.rest_bvh.tris.is_empty());
            let mut tex = Vec::new();
            let loaded = load_gltf_from_path(&slug, &glb_path, asset.target_height, &mut tex).expect("roundtrip glb");
            assert_eq!(loaded.rest_bvh.tris.len(), asset.rest_bvh.tris.len());
        }

        // 2. PBR material recipe bakes Albedo/Normal/ORM + GPU custom slot override!
        let mat_recipe = MaterialRecipe {
            slug: "aether_gold_hex".into(),
            display_name: "Aether Gold Hex".into(),
            category: "scifi".into(),
            pattern: "hex".into(),
            base_color: "#122038".into(),
            secondary_color: "gold".into(),
            roughness: 0.22,
            metallic: 0.80,
            normal_strength: 1.8,
            emissive: Some("cyan".into()),
            tile_scale: 6.0,
            seed: 42,
            override_slot: Some("concrete".into()),
            replace_builtin: false,
        };
        let pbr = build_material_recipe(&tmp, &mat_recipe).expect("build material");
        assert!(pbr.albedo_path.is_file() && pbr.normal_path.is_file() && pbr.orm_path.is_file());
        assert!(tmp.join("textures/custom/concrete_albedo.png").is_file());

        // 3. Single-image auto-PBR importer derives Sobel normal + ORM from any PNG!
        let imp = import_image_as_pbr(&pbr.albedo_path, &tmp, "photo_stone", Some("brick"), 0.65, 0.05, 2.0, false)
            .expect("import image as pbr");
        assert!(imp.normal_path.is_file() && imp.orm_path.is_file());
        assert!(tmp.join("textures/custom/brick_normal.png").is_file());

        // 4. SFX & Music recipes encode valid RIFF/WAVE files & register in audio_center.toml!
        let sfx = sfx_recipe_from_preset("plasma_ping", "laser", Some(900.0), Some(0.35)).unwrap();
        let (_, sfx_wav) = build_sfx_recipe(&tmp, &sfx).expect("build sfx");
        assert_eq!(&std::fs::read(&sfx_wav).unwrap()[0..4], b"RIFF");

        let music = music_recipe_from_mood("starlight_suite", "synthwave", Some(122.0), Some(4.0)).unwrap();
        let (_, music_wav) = build_music_recipe(&tmp, &music).expect("build music");
        assert_eq!(&std::fs::read(&music_wav).unwrap()[0..4], b"RIFF");

        // 5. NPC (with auto-generated animated rig!), Sky preset & Validated Playable Level!
        let (npc_path, npc_glb) = create_npc_asset(
            &tmp,
            &NpcCreateParams {
                slug: "dr_nova".into(),
                display_name: Some("Dr. Nova".into()),
                title: None,
                faction: None,
                role: "quest_giver".into(),
                behavior: "idle".into(),
                mesh_asset: None,
                primary_color: "#1b3a66".into(),
                accent_color: "cyan".into(),
                greeting: None,
                force: false,
            },
        )
        .expect("create npc");
        assert!(npc_path.is_file() && npc_glb.expect("auto glb").is_file());

        let sky_path =
            create_sky_asset(&tmp, "aurora_dusk", "sunset", None, None, Some(2.1), false).expect("create sky");
        assert!(sky_path.is_file());

        let (lvl_path, cells, reachable) =
            create_level_asset(&tmp, "forge_test_arena", "hybrid", "physics", false).expect("create level");
        assert!(lvl_path.is_file() && cells >= 50 && reachable >= 50);

        // 6. Batch recipe rebuild + live AssetRegistry auto-discovery of custom meshes & PBR overrides!
        let built = build_recipes(&tmp, None).expect("batch rebuild");
        assert!(built.meshes_built.len() >= 9); // 8 templates + auto npc_dr_nova
        assert_eq!(built.materials_built.len(), 1);
        assert_eq!(built.sfx_built.len(), 1);
        assert_eq!(built.music_built.len(), 1);

        let reg = AssetRegistry::load_from_dir(&tmp);
        assert!(reg.mesh("forged_vehicle").is_some());
        assert!(reg.mesh("npc_dr_nova").is_some());
        assert_ne!(reg.custom_pbr_slots[0], u32::MAX); // concrete overridden!
        assert_ne!(reg.custom_pbr_slots[7], u32::MAX); // brick overridden!

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
