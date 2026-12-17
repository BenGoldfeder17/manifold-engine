//! Issue 155: `AssetRegistry::add_mesh` refuses meshes with NaN or infinite geometry, naming the
//! mesh, and leaves the registry as it was.

mod meshfin_support;

use manifold_assets::{AssetRegistry, CoordSpace, MESH_TEX_BYTES, MeshAsset, MeshImportOptions};
use meshfin_support::{bend_clip, bone_nodes, box_part, lift_clip, strip_part, strip_skin};

fn boxy(id: &str) -> MeshAsset {
    MeshAsset::finish_full_with_options(
        id,
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        bone_nodes(),
        vec![box_part(), box_part()],
        vec![lift_clip("lift", 1, 0.5, 1.0)],
        vec![vec![200u8; MESH_TEX_BYTES]],
        MeshImportOptions::target_height(1.0),
    )
}

/// What an `Err` from `add_mesh` must not change.
fn snapshot(reg: &AssetRegistry) -> (usize, usize, usize, u64, usize, Option<u16>) {
    (
        reg.mesh_textures.len(),
        reg.large_mesh_textures.len(),
        reg.mesh_materials.len(),
        reg.mesh_textures_revision(),
        reg.warnings.len(),
        reg.mesh_index("probe"),
    )
}

fn refused(mesh: MeshAsset, needles: &[&str]) {
    let mut reg = AssetRegistry::empty();
    let before = snapshot(&reg);
    let id = mesh.id.clone();
    let err = reg.add_mesh(mesh, false).expect_err("a non-finite mesh must be refused");
    assert!(err.contains(&format!("mesh '{id}'")), "the error names the mesh: {err}");
    for n in needles {
        assert!(err.contains(n), "expected '{n}' in: {err}");
    }
    assert_eq!(snapshot(&reg), before, "the registry is unchanged after: {err}");
    assert!(reg.mesh(&id).is_none());
}

#[test]
fn a_finite_mesh_is_still_added() {
    let mut reg = AssetRegistry::empty();
    assert!(boxy("fine").validate().is_ok());
    reg.add_mesh(boxy("fine"), false).unwrap();
    assert!(reg.mesh("fine").is_some());
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);
}

#[test]
fn nan_and_infinite_vertex_positions_are_refused_with_part_and_vertex() {
    let mut m = boxy("nan_vertex");
    m.parts[1].vertices[17].pos[0] = f32::NAN;
    refused(m, &["part 1 vertex 17", "non-finite position", "NaN"]);

    let mut m = boxy("inf_vertex");
    m.parts[0].vertices[3].pos[2] = f32::INFINITY;
    refused(m, &["part 0 vertex 3", "non-finite position", "inf"]);

    let mut m = boxy("neg_inf_vertex");
    m.parts[0].vertices[0].pos[1] = f32::NEG_INFINITY;
    refused(m, &["part 0 vertex 0", "-inf"]);
}

#[test]
fn non_finite_nodes_clips_and_normalisation_are_refused() {
    let mut m = boxy("nan_node");
    m.nodes[2].translation[1] = f32::NAN;
    refused(m, &["node 2 ('upper')", "translation"]);

    let mut m = boxy("nan_scale");
    m.nodes[1].scale[0] = f32::INFINITY;
    refused(m, &["node 1 ('lower')", "scale"]);

    let mut m = boxy("nan_base");
    let mut base = manifold_assets::math::MAT4_IDENTITY;
    base[3][0] = f32::NAN;
    m.nodes[0].base_matrix = Some(base);
    refused(m, &["node 0 ('root')", "base matrix"]);

    let mut m = boxy("nan_key");
    if let manifold_assets::ChannelValues::Translation(v) = &mut m.animations[0].channels[0].values {
        v[1][2] = f32::NAN;
    }
    refused(m, &["clip 0 ('lift')", "channel 0", "keyframe value"]);

    let mut m = boxy("nan_time");
    m.animations[0].channels[0].times[1] = f32::NAN;
    refused(m, &["clip 0 ('lift')", "keyframe time"]);

    let mut m = boxy("nan_duration");
    m.animations[0].duration = f32::NAN;
    refused(m, &["clip 0 ('lift')", "duration"]);

    let mut m = boxy("bad_norm");
    m.norm_scale = f32::NAN;
    refused(m, &["normalisation"]);

    let mut m = boxy("zero_norm");
    m.norm_scale = 0.0;
    refused(m, &["normalisation"]);
}

#[test]
fn a_skin_written_into_the_field_is_checked_too() {
    let part = strip_part(manifold_assets::NO_MESH_TEX);
    let mut skin = strip_skin(&part, 0);
    let mut m = MeshAsset::finish("bad_skin", CoordSpace::ManifoldZUp, bone_nodes(), vec![part], None, 1.0);
    skin.skins[0].inverse_bind[1][3][2] = f32::NAN;
    m.skin = Some(skin);
    refused(m, &["inverse bind matrix 1"]);
}

#[test]
fn a_failed_replace_keeps_the_old_mesh() {
    let mut reg = AssetRegistry::empty();
    reg.add_mesh(boxy("crate"), false).unwrap();
    let before = snapshot(&reg);
    let mut bad = boxy("crate");
    bad.parts[0].vertices[5].pos = [f32::NAN; 3];
    let err = reg.add_mesh(bad, true).unwrap_err();
    assert!(err.contains("mesh 'crate'") && err.contains("part 0 vertex 5"), "{err}");
    assert_eq!(snapshot(&reg), before);
    let kept = reg.mesh("crate").unwrap();
    assert!(kept.parts[0].vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite())));
}

#[test]
fn a_group_with_one_bad_chunk_adds_nothing() {
    let mut reg = AssetRegistry::empty();
    let mut second = boxy("big__1");
    second.parts[0].vertices[2].pos[0] = f32::INFINITY;
    let err = reg.add_mesh_group("big", vec![boxy("big__0"), second], false).unwrap_err();
    assert!(err.contains("mesh 'big__1'") && err.contains("part 0 vertex 2"), "{err}");
    assert!(reg.mesh("big__0").is_none(), "chunk 0 must not be added when chunk 1 is refused");
    assert!(reg.mesh_group("big").is_empty());
    assert!(reg.mesh_textures.is_empty());

    // The same group with finite chunks is accepted.
    reg.add_mesh_group("big", vec![boxy("big__0"), boxy("big__1")], false).unwrap();
    assert_eq!(reg.mesh_group("big").len(), 2);
}

#[test]
fn what_validate_does_not_check_still_loads() {
    // Normals are not part of the check (a NaN normal falls back to the face normal), and a
    // channel that is not well formed is never sampled. Texture coordinates, colours and
    // tangents are checked: see `issue_155_non_finite_attributes.rs`.
    let mut m = boxy("tolerated");
    m.parts[0].vertices[0].normal = [f32::NAN; 3];
    m.animations.push(bend_clip("unused", 99, 1.0, 1.0));
    m.animations[1].channels[0].times.clear();
    m.animations[1].channels[0].times.push(f32::NAN);
    m.refresh();
    assert!(m.validate().is_ok(), "{:?}", m.validate());
    AssetRegistry::empty().add_mesh(m, false).unwrap();
}

#[test]
fn every_built_in_starter_mesh_passes() {
    let reg = AssetRegistry::builtin_starter();
    let mut checked = 0;
    for mesh in reg.meshes() {
        mesh.validate().unwrap_or_else(|e| panic!("{e}"));
        assert!(!mesh.needs_refresh(), "starter mesh '{}' reports stale clips", mesh.id);
        checked += 1;
    }
    assert!(checked >= 200, "only {checked} starter meshes were checked");
    assert!(
        !reg.warnings.iter().any(|w| w.contains("non-finite") || w.contains("after it was finished")),
        "{:?}",
        reg.warnings
    );
}
