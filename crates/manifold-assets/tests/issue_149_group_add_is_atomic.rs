//! Issue #149 follow-up: `add_mesh_group` registers chunk 0 before the chunks that share its layers
//! are checked, so a later chunk that failed a layer check left the group half added (chunk 0 and
//! its layers and material entries in the registry, no group). Like `add_mesh`, an error now
//! leaves the registry as it was, whichever chunk fails and whether or not it shares chunk 0's
//! layers; and a sharing chunk whose clips were pushed by hand is warned about as `add_mesh` warns.

mod meshfin_support;

use std::sync::Arc;

use manifold_assets::{
    AssetRegistry, CoordSpace, GpuMeshMaterial, MESH_TEX_BYTES, MeshAsset, MeshImportOptions, MeshMaterial, MeshNode,
    MeshTexClass, PartBuilder,
};
use meshfin_support::lift_clip;

fn glow() -> MeshMaterial {
    MeshMaterial { name: "glow".into(), emissive: [1.0, 0.5, 0.2], ..MeshMaterial::default() }
}

/// A chunk with one quad on its own layer 0 (`textures`) and, when `bad_shared` is set, one more
/// on a shared registry layer that does not exist.
fn chunk(id: &str, textures: &[Arc<[u8]>], bad_shared: bool) -> MeshAsset {
    let quad = |pb: &mut PartBuilder, x: f32| {
        pb.add_quad(
            [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x + 1.0, 0.0, 1.0], [x, 0.0, 1.0]],
            [0.0, -1.0, 0.0],
            [1.0; 4],
            0.5,
            0.0,
        );
    };
    let mut pb = PartBuilder::new(0);
    pb.set_texture(MeshTexClass::Standard.word(0));
    quad(&mut pb, 0.0);
    if bad_shared {
        pb.set_shared_texture(MeshTexClass::Standard.word(40));
        quad(&mut pb, 1.0);
    }
    let mut part = pb.finish();
    part.surface.material = 1;
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let mut mesh = MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![part],
        vec![],
        vec![],
        MeshImportOptions::target_height(1.0),
    )
    .with_materials(vec![glow()]);
    mesh.textures = textures.to_vec();
    mesh
}

fn layer(v: u8) -> Arc<[u8]> {
    Arc::from(vec![v; MESH_TEX_BYTES])
}

/// What a failed group add must not change in one registered mesh.
#[derive(Debug, PartialEq)]
struct MeshState {
    id: String,
    material_ids: Vec<u16>,
    rest_tris: Vec<u8>,
    bases: [u32; 3],
}

/// Everything a failed group add must not change.
#[derive(Debug, PartialEq)]
struct Snapshot {
    meshes: Vec<MeshState>,
    lookup: Vec<Option<u16>>,
    groups: Vec<Vec<String>>,
    layers: usize,
    layer_kinds: usize,
    textures_revision: u64,
    materials: Vec<GpuMeshMaterial>,
    materials_revision: u64,
    slots_used: usize,
    warnings: Vec<String>,
}

fn snapshot(reg: &AssetRegistry) -> Snapshot {
    let ids = ["prop", "g", "g__0", "g__1", "g__2"];
    Snapshot {
        meshes: reg
            .meshes()
            .iter()
            .map(|m| MeshState {
                id: m.id.clone(),
                material_ids: m.material_ids.clone(),
                rest_tris: bytemuck::cast_slice(&m.rest_bvh.tris).to_vec(),
                bases: [m.tex_base, m.large_tex_base, m.huge_tex_base],
            })
            .collect(),
        lookup: ids.iter().map(|id| reg.mesh_index(id)).collect(),
        groups: ids.iter().map(|id| reg.mesh_group(id).to_vec()).collect(),
        layers: reg.mesh_textures.len(),
        layer_kinds: reg.mesh_texture_kinds.len(),
        textures_revision: reg.mesh_textures_revision(),
        materials: reg.mesh_materials.clone(),
        materials_revision: reg.mesh_materials_revision(),
        slots_used: reg.mesh_material_slots_used(),
        warnings: reg.warnings.clone(),
    }
}

/// A registry that already holds a textured mesh with a material.
fn registry() -> AssetRegistry {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(chunk("prop", &[layer(10)], false), false).unwrap();
    reg
}

#[test]
fn a_later_chunk_sharing_chunk_0s_layers_that_fails_its_check_adds_nothing() {
    let mut reg = registry();
    let before = snapshot(&reg);
    let atlas = [layer(90)];
    // g__1 shares chunk 0's layer (same `Arc`) and material, so it takes the shared path.
    let chunks = vec![chunk("g__0", &atlas, false), chunk("g__1", &atlas, true)];
    let err = reg.add_mesh_group("g", chunks, false).unwrap_err();
    assert!(err.contains("g__1") && err.contains("shared texture layer 40"), "{err}");
    assert_eq!(snapshot(&reg), before, "the registry is as it was");

    // The same group without the bad quad goes in, sharing chunk 0's layer and entry.
    let chunks = vec![chunk("g__0", &atlas, false), chunk("g__1", &atlas, false)];
    let idx = reg.add_mesh_group("g", chunks, false).unwrap();
    assert_eq!(idx.len(), 2);
    assert_eq!(reg.mesh_textures.len(), before.layers + 1, "one layer for both chunks");
    assert_eq!(reg.mesh("g__1").unwrap().tex_base, reg.mesh("g__0").unwrap().tex_base);
    assert_eq!(reg.mesh_group("g"), ["g__0".to_string(), "g__1".to_string()]);
}

#[test]
fn a_later_chunk_with_layers_of_its_own_that_fails_adds_nothing() {
    let mut reg = registry();
    let before = snapshot(&reg);
    // g__1 owns another layer, so `add_mesh` registers it, after g__0 and g__1's layer went in.
    let chunks = vec![
        chunk("g__0", &[layer(90)], false),
        chunk("g__1", &[layer(91)], false),
        chunk("g__2", &[layer(92)], true),
    ];
    let err = reg.add_mesh_group("g", chunks, false).unwrap_err();
    assert!(err.contains("g__2"), "{err}");
    assert_eq!(snapshot(&reg), before, "the registry is as it was");
}

#[test]
fn replacing_a_group_with_one_that_fails_keeps_the_old_group() {
    let mut reg = registry();
    let atlas = [layer(90)];
    reg.add_mesh_group("g", vec![chunk("g__0", &atlas, false), chunk("g__1", &atlas, false)], false).unwrap();
    let before = snapshot(&reg);

    // The new chunks have another material, so the replace takes and gives back table entries.
    let mut new0 = chunk("g__0", &[layer(70)], false);
    let mut new1 = chunk("g__1", &[layer(70)], true);
    for m in [&mut new0, &mut new1] {
        m.materials[0].emissive = [0.0, 3.0, 0.0];
    }
    new1.textures = new0.textures.clone();
    let err = reg.add_mesh_group("g", vec![new0, new1], true).unwrap_err();
    assert!(err.contains("g__1"), "{err}");
    assert_eq!(snapshot(&reg), before, "the old chunks, layers and table entries are back");

    // The kept group still builds a frame from its own data.
    for id in ["g__0", "g__1"] {
        let m = reg.mesh(id).unwrap();
        assert_eq!(reg.mesh_materials[usize::from(m.material_ids[0])].emissive[0], 1.0, "{id}");
    }
}

#[test]
fn a_sharing_chunk_with_clips_pushed_by_hand_is_warned_about() {
    let mut reg = AssetRegistry::empty();
    let atlas = [layer(90)];
    let mut stale = chunk("g__1", &atlas, false);
    stale.animations.push(lift_clip("lift", 0, 0.5, 1.0));
    assert!(stale.needs_refresh());
    reg.add_mesh_group("g", vec![chunk("g__0", &atlas, false), stale], false).unwrap();
    assert_eq!(reg.mesh("g__1").unwrap().tex_base, reg.mesh("g__0").unwrap().tex_base, "it shared chunk 0's layer");
    assert_eq!(reg.warnings.len(), 1, "{:?}", reg.warnings);
    assert!(reg.warnings[0].contains("mesh 'g__1'") && reg.warnings[0].contains("refresh"), "{:?}", reg.warnings);
}
