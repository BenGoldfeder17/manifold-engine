//! Flat-shaded tangent-test spheres (with baked smooth-sphere normal maps) and smooth reference.

use super::KitProfile;
use super::bake::{BakedMaps, bake_texels, dilate};
use super::geom::{MeshBuilder, generate_tangents};
use super::gltf_writer::{KitImage, KitMaterial, KitMesh, KitNode, KitPrimitive, KitScene};
use crate::math::{cross3, dot3, normalize3, sub3};

pub const DECIMATED_SEGMENTS: u32 = 16;
pub const DECIMATED_RINGS: u32 = 8;
pub const SPHERE_RADIUS_M: f32 = 0.5;

/// Build `kit_decimated_sphere` (or `kit_decimated_sphere_no_tangents`): a flat-shaded 16 x 8 UV
/// sphere whose normal map is baked from the exact smooth sphere normal `normalize(pos - centre)`.
pub fn decimated_sphere(profile: KitProfile, with_tangents: bool) -> Result<(KitScene, BakedMaps), String> {
    let centre = [0.0, 0.0, SPHERE_RADIUS_M];
    let mut smooth = MeshBuilder::new();
    smooth.add_uv_sphere(centre, SPHERE_RADIUS_M, DECIMATED_SEGMENTS, DECIMATED_RINGS);

    // Explode into per-triangle vertices with flat face normals while preserving the sphere's UVs.
    let tri_count = smooth.indices.len() / 3;
    let mut positions = Vec::with_capacity(tri_count * 3);
    let mut normals = Vec::with_capacity(tri_count * 3);
    let mut uvs = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count * 3);

    for tri in smooth.indices.as_chunks::<3>().0 {
        let p0 = smooth.positions[tri[0] as usize];
        let p1 = smooth.positions[tri[1] as usize];
        let p2 = smooth.positions[tri[2] as usize];
        let fn_ = normalize3(cross3(sub3(p1, p0), sub3(p2, p0)));
        let base = positions.len() as u32;
        positions.extend_from_slice(&[p0, p1, p2]);
        normals.extend_from_slice(&[fn_, fn_, fn_]);
        uvs.extend_from_slice(&[
            smooth.uvs[tri[0] as usize],
            smooth.uvs[tri[1] as usize],
            smooth.uvs[tri[2] as usize],
        ]);
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    let tangents = generate_tangents(&positions, &normals, &uvs, &indices);
    let mut prim = KitPrimitive::new(0);
    prim.positions = positions;
    prim.normals = normals;
    prim.tangents = Some(tangents);
    prim.uvs = uvs;
    prim.indices = indices;

    let (map_size, passes) = match profile {
        KitProfile::Full => (1024, 4),
        KitProfile::Quick => (128, 2),
    };

    let mut maps = bake_texels(&prim, map_size, map_size, 1, |sample, out| {
        let n_true = normalize3(sub3(sample.pos, centre));
        let ts = normalize3([dot3(n_true, sample.t), dot3(n_true, sample.b), dot3(n_true, sample.n)]);
        out[0] = [
            ((ts[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((ts[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((ts[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ];
    })?;
    dilate(&mut maps, passes, &[[128, 128, 255, 255]]);

    if !with_tangents {
        prim.tangents = None;
    }

    let name = if with_tangents { "kit_decimated_sphere" } else { "kit_decimated_sphere_no_tangents" };
    let mut mat = KitMaterial::new(&format!("{name}_mat"));
    mat.base_color_factor = [0.5, 0.5, 0.5, 1.0];
    mat.metallic_factor = 0.0;
    mat.roughness_factor = 0.4;
    mat.normal_texture = Some(0);
    mat.normal_scale = 1.0;

    let img = KitImage {
        name: "decimated_sphere_normal".to_string(),
        width: map_size,
        height: map_size,
        rgba: maps.maps[0].clone(),
    };

    let mut scene = KitScene::new(name);
    let mut root = KitNode::new(name);
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);
    scene.meshes.push(KitMesh { name: name.to_string(), primitives: vec![prim] });
    scene.materials.push(mat);
    scene.images.push(img);

    Ok((scene, maps))
}

/// Build `kit_smooth_sphere`: 128 x 64 smooth reference UV sphere (no maps, with tangents).
pub fn smooth_sphere() -> KitScene {
    let mut mat = KitMaterial::new("smooth_sphere_mat");
    mat.base_color_factor = [0.5, 0.5, 0.5, 1.0];
    mat.metallic_factor = 0.0;
    mat.roughness_factor = 0.4;

    let mut mb = MeshBuilder::new();
    mb.add_uv_sphere([0.0, 0.0, SPHERE_RADIUS_M], SPHERE_RADIUS_M, 128, 64);

    let mut scene = KitScene::new("kit_smooth_sphere");
    let mut root = KitNode::new("kit_smooth_sphere");
    root.mesh = Some(0);
    scene.nodes.push(root);
    scene.roots.push(0);
    scene.meshes.push(KitMesh { name: "kit_smooth_sphere".to_string(), primitives: vec![mb.finish(0)] });
    scene.materials.push(mat);
    scene
}
