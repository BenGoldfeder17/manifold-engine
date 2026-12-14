//! glTF import sizing and origin options reach the asset pipeline: `assets/assets.toml` keys
//! (`real_scale`, `scale`, `keep_origin`), the Forge importer (which records them), and a
//! manifest without them keeps the historical import.

use manifold_assets::starter::MeshManifestEntry;
use manifold_assets::{
    AssetRegistry, CoordSpace, MeshAsset, MeshImportOptions, MeshNode, MeshOrigin, MeshSizing, PartBuilder, catalog_io,
    export_glb, import_mesh_file_with_options,
};
use std::fs;
use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("manifold-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("meshes")).unwrap();
    d
}

/// Authored (Z-up, metres) corner of the shell used as a marker.
const MARKER_ZUP: [f32; 3] = [1.0, 0.25, 0.5];

/// A `.glb` of a 2 cm x 1 cm x 1 cm shell whose low corner sits at `MARKER_ZUP` metres, written
/// in its authored coordinates (a mesh finished with non-default options is exported unnormalised).
fn shell_glb() -> Vec<u8> {
    let mut pb = PartBuilder::new(0);
    let lo = MARKER_ZUP;
    pb.add_box(lo, [lo[0] + 0.01, lo[1] + 0.01, lo[2] + 0.02], [0.8, 0.7, 0.2, 1.0], 0.4, 0.0);
    let nodes = vec![MeshNode::from_trs("root", None, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3])];
    let m = MeshAsset::finish_full_with_options(
        "shell",
        "test",
        "test",
        CoordSpace::ManifoldZUp,
        nodes,
        vec![pb.finish()],
        vec![],
        vec![],
        MeshImportOptions::real_scale().keep_origin(),
    );
    export_glb(&m)
}

/// The marker in the exported file's Y-up space.
fn marker_yup() -> [f32; 3] {
    [MARKER_ZUP[1], MARKER_ZUP[2], MARKER_ZUP[0]]
}

fn vertex_bounds(m: &MeshAsset) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for t in &m.rest_bvh.tris {
        for v in [
            t.v0,
            std::array::from_fn(|k| t.v0[k] + t.e1[k]),
            std::array::from_fn(|k| t.v0[k] + t.e2[k]),
        ] {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    (lo, hi)
}

fn near(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

#[test]
fn manifest_keys_select_real_scale_and_the_authored_origin() {
    let d = scratch("import-options-manifest");
    fs::write(d.join("meshes/shell.glb"), shell_glb()).unwrap();
    fs::write(d.join("meshes/shell_default.glb"), shell_glb()).unwrap();
    fs::write(d.join("meshes/shell_scaled.glb"), shell_glb()).unwrap();
    // No target_height needed for real scale; `scale` sizes by a factor.
    fs::write(
        d.join("assets.toml"),
        "[[meshes]]\nid = \"shell\"\nreal_scale = true\nkeep_origin = true\n\n\
         [[meshes]]\nid = \"shell_default\"\ntarget_height = 0.5\n\n\
         [[meshes]]\nid = \"shell_scaled\"\nscale = 10.0\n",
    )
    .unwrap();

    let reg = AssetRegistry::load_from_dir(&d);
    assert!(reg.warnings.is_empty(), "{:?}", reg.warnings);

    let m = reg.mesh("shell").expect("shell loaded");
    assert_eq!(m.import, MeshImportOptions::real_scale().keep_origin());
    let (lo, hi) = vertex_bounds(m);
    // 2 cm tall is 0.01 cells, and the shell stays where it was authored (metres / 2).
    assert!((hi[2] - lo[2] - 0.01).abs() < 1e-6, "height {}", hi[2] - lo[2]);
    let want = [0.5, 0.125, 0.25];
    assert!(near(lo, want, 1e-6), "{lo:?}");
    assert!(near(m.authored_to_local(marker_yup()), want, 1e-6));

    // Without the keys: scaled to the height and grounded, as before.
    let m = reg.mesh("shell_default").unwrap();
    assert_eq!(m.import, MeshImportOptions::target_height(0.5));
    let (lo, hi) = vertex_bounds(m);
    assert!((hi[2] - lo[2] - 0.5).abs() < 1e-3 && lo[2].abs() < 1e-3, "{lo:?} {hi:?}");

    let m = reg.mesh("shell_scaled").unwrap();
    assert_eq!(m.import.sizing, MeshSizing::Scale(10.0));
    assert_eq!(m.import.origin, MeshOrigin::Grounded);
    let (lo, hi) = vertex_bounds(m);
    assert!((hi[2] - lo[2] - 0.2).abs() < 1e-5, "{lo:?} {hi:?}");
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn forge_import_records_the_options_and_the_registry_reloads_the_same_mesh() {
    let d = scratch("import-options-forge");
    let src = d.join("source_shell.glb");
    fs::write(&src, shell_glb()).unwrap();
    let options = MeshImportOptions::real_scale().keep_origin();
    let (dest, imported) = import_mesh_file_with_options(&src, &d, "brass_shell", &options, false).unwrap();
    assert!(dest.is_file());

    let manifest = catalog_io::read_manifest(&d).unwrap().unwrap();
    let e = manifest.meshes.iter().find(|e| e.id == "brass_shell").unwrap();
    assert!(e.real_scale && e.keep_origin && e.scale.is_none(), "{e:?}");
    assert!((e.target_height - 0.01).abs() < 1e-4, "recorded height {}", e.target_height);

    let reg = AssetRegistry::load_from_dir(&d);
    let m = reg.mesh("brass_shell").unwrap();
    assert_eq!(m.import, options);
    let (a, b) = (vertex_bounds(&imported), vertex_bounds(m));
    assert!(near(a.0, b.0, 1e-6) && near(a.1, b.1, 1e-6), "{a:?} vs {b:?}");
    // The written file keeps the source's authored coordinates.
    assert!(near(m.authored_to_local(marker_yup()), imported.authored_to_local(marker_yup()), 1e-6));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn default_entries_serialise_without_the_new_keys() {
    let e = MeshManifestEntry {
        id: "crate".into(),
        category: "props".into(),
        path: "meshes/crate.glb".into(),
        target_height: 0.8,
        animated: false,
        description: "A crate".into(),
        real_scale: false,
        scale: None,
        keep_origin: false,
        texture_size: None,
    };
    let s = toml::to_string(&e).unwrap();
    for key in ["real_scale", "scale", "keep_origin", "texture_size"] {
        assert!(!s.contains(key), "{s}");
    }
    assert_eq!(e.import_options(0.3), MeshImportOptions::target_height(0.8));
    let mut zero = e.clone();
    zero.target_height = 0.0;
    assert_eq!(zero.import_options(0.3), MeshImportOptions::target_height(0.3));
}
