//! Scale group generator (`kit_rock_large`, `kit_rock_b/c/d`, and `kit_budget` / `kit_density`
//! placement layouts).

use super::layouts::{LayoutSpec, budget_spec, build_layout, density_spec, mesh_triangle_count};
use super::manifest::{KitLayoutEntry, KitMeshEntry};
use super::rock::{RockParams, build_rock, emit_rock};
use super::{KitGroup, KitOptions, KitSink, group_rng};
use manifold_core::Rng;
use std::collections::BTreeMap;

const LARGE_ROCK_NOTES: &str = "above MAX_MESH_TRIS (524,288): R16 splits it at import; until then the importer accepts it (2,000,000-triangle and 4,000,000-element limits) and the renderer shades only its first 524,288 triangles correctly (`MeshGpuFrame::limit_warnings`)";

const LAYOUT_NOTES: &str = "meshes come from the rock, trees, cover and scale groups; R56a may drop placements inside its buildings with retain_outside";

fn emit_layout(
    spec: &LayoutSpec,
    opts: &KitOptions,
    rng: &mut Rng,
    sink: &mut dyn KitSink,
) -> Result<KitLayoutEntry, String> {
    let layout = build_layout(spec, opts.profile, rng)?;
    let toml = layout.to_toml_string()?;
    let file = format!("layouts/{}.toml", spec.name);
    sink.put(&file, toml.as_bytes())?;

    let meshes = layout.distinct_meshes();
    let mut tri_by_mesh: BTreeMap<String, u64> = BTreeMap::new();
    let mut unique_triangles = 0u64;
    for m in &meshes {
        let tris = mesh_triangle_count(m, opts)?;
        tri_by_mesh.insert(m.clone(), tris);
        unique_triangles += tris;
    }
    let instanced_triangles: u64 = layout.placements.iter().map(|p| tri_by_mesh[&p.mesh]).sum();

    Ok(KitLayoutEntry {
        name: spec.name.to_string(),
        group: KitGroup::Scale.name().to_string(),
        file,
        placements: layout.placements.len() as u64,
        trees: spec.trees as u64,
        cover: spec.cover as u64,
        meshes,
        unique_triangles,
        instanced_triangles,
        notes: LAYOUT_NOTES.to_string(),
    })
}

/// Generate the `scale` kit group: four scale rocks and two TOML placement layouts.
pub(crate) fn generate_scale(
    opts: &KitOptions,
    sink: &mut dyn KitSink,
) -> Result<(Vec<KitMeshEntry>, Vec<KitLayoutEntry>), String> {
    let mut rng = group_rng(opts.seed, KitGroup::Scale);
    let seed_large = rng.next_u32();
    let seed_b = rng.next_u32();
    let seed_c = rng.next_u32();
    let seed_d = rng.next_u32();
    let mut budget_rng = rng.fork(1);
    let mut density_rng = rng.fork(2);

    let mut mesh_entries = Vec::with_capacity(4);

    let rock_large = build_rock(&RockParams::rock_large(opts.profile, seed_large))?;
    mesh_entries.push(emit_rock(&rock_large, KitGroup::Scale, &["scan_like", "split_input"], LARGE_ROCK_NOTES, sink)?);
    drop(rock_large);

    for (which, seed) in [('b', seed_b), ('c', seed_c), ('d', seed_d)] {
        let rock = build_rock(&RockParams::rock_variant(opts.profile, which, seed))?;
        mesh_entries.push(emit_rock(
            &rock,
            KitGroup::Scale,
            &["scan_like"],
            "scanned-like rock variant with baked full-detail normal, cavity AO, and albedo maps",
            sink,
        )?);
    }

    let layout_entries = vec![
        emit_layout(&budget_spec(), opts, &mut budget_rng, sink)?,
        emit_layout(&density_spec(), opts, &mut density_rng, sink)?,
    ];

    Ok((mesh_entries, layout_entries))
}
