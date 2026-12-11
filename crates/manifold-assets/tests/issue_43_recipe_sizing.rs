//! Mesh recipes take the `assets.toml` sizing keys: `keep_origin`, `real_scale` and `scale`.

use manifold_assets::starter::MeshManifestEntry;
use manifold_assets::{MeshAsset, MeshImportOptions, MeshOrigin, MeshRecipe, MeshSizing};

/// A one-part box from `0..1 x 0..0.5 x 0..2` authored units (2 units tall along Z, the authored
/// origin at a corner), with the given extra top-level keys.
fn box_recipe(keys: &str) -> MeshRecipe {
    let src = format!(
        "id = \"sizing_box\"\n{keys}\n[[parts]]\nshape = \"box\"\npos = [0.0, 0.0, 0.0]\npos2 = [1.0, 0.5, 2.0]\n"
    );
    toml::from_str(&src).unwrap_or_else(|e| panic!("recipe does not parse: {e}\n{src}"))
}

fn compile(keys: &str) -> MeshAsset {
    box_recipe(keys).compile().unwrap_or_else(|e| panic!("recipe does not compile: {e}"))
}

/// Local-space (cells) bounds of the rest pose.
fn bounds(m: &MeshAsset) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for t in m.posed_triangles(0, 0.0) {
        for v in [t.v0, add(t.v0, t.e1), add(t.v0, t.e2)] {
            for a in 0..3 {
                lo[a] = lo[a].min(v[a]);
                hi[a] = hi[a].max(v[a]);
            }
        }
    }
    (lo, hi)
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn near(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
    (0..3).all(|i| (a[i] - b[i]).abs() <= eps)
}

#[test]
fn default_is_unchanged() {
    let m = compile("target_height = 0.9");
    assert_eq!(m.import, MeshImportOptions::target_height(0.9));
    let (lo, hi) = bounds(&m);
    // 2 units tall scaled to 0.9 cells (factor 0.45), centred on X/Y and grounded.
    assert!(near(lo, [-0.225, -0.1125, 0.0], 1e-5), "lo {lo:?}");
    assert!(near(hi, [0.225, 0.1125, 0.9], 1e-5), "hi {hi:?}");
    assert!((m.target_height - 0.9).abs() < 1e-6);
    assert!(near(m.authored_to_local([0.0; 3]), [-0.225, -0.1125, 0.0], 1e-5));

    // No key at all: the default height, grounded.
    let d = compile("");
    assert_eq!(d.import, MeshImportOptions::target_height(MeshRecipe::default().target_height));
}

/// `target_height` is clamped to 4 cells; a value that is not a positive number gives 0.9.
#[test]
fn target_height_is_clamped_to_4_cells() {
    let m = compile("target_height = 6.0");
    assert_eq!(m.import, MeshImportOptions::target_height(4.0));
    let (lo, hi) = bounds(&m);
    assert!((hi[2] - lo[2] - 4.0).abs() < 1e-4, "height {}", hi[2] - lo[2]);
    for bad in ["0.0", "-1.0", "nan", "inf"] {
        let m = compile(&format!("target_height = {bad}"));
        assert_eq!(m.import, MeshImportOptions::target_height(0.9), "target_height = {bad}");
    }
}

#[test]
fn keep_origin_keeps_the_pivot() {
    let m = compile("target_height = 0.9\nkeep_origin = true");
    assert_eq!(m.import.origin, MeshOrigin::Authored);
    assert_eq!(m.import.sizing, MeshSizing::TargetHeight(0.9));
    assert_eq!(m.authored_to_local([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    let (lo, hi) = bounds(&m);
    // Same size as before, but the corner stays at the origin: not re-centred.
    assert!(near(lo, [0.0, 0.0, 0.0], 1e-5), "lo {lo:?}");
    assert!(near(hi, [0.45, 0.225, 0.9], 1e-5), "hi {hi:?}");
}

#[test]
fn real_scale_metres_to_cells() {
    let m = compile("real_scale = true");
    assert_eq!(m.import.sizing, MeshSizing::RealScale);
    assert_eq!(m.import.origin, MeshOrigin::Grounded);
    let (lo, hi) = bounds(&m);
    // 2 authored metres = 1 cell; 1 x 0.5 m = 0.5 x 0.25 cells.
    assert!((hi[2] - lo[2] - 1.0).abs() < 1e-5, "height {}", hi[2] - lo[2]);
    assert!(near(lo, [-0.25, -0.125, 0.0], 1e-5), "lo {lo:?}");
    assert!((m.target_height - 1.0).abs() < 1e-4,"target_height {}", m.target_height);

    // A target_height next to real_scale does not change the size.
    let both = compile("real_scale = true\ntarget_height = 3.0");
    assert_eq!(bounds(&both), bounds(&m));
}

#[test]
fn scale_wins() {
    let m = compile("scale = 0.25\nreal_scale = true\ntarget_height = 3.0\nkeep_origin = true");
    assert_eq!(m.import.sizing, MeshSizing::Scale(0.25));
    assert_eq!(m.import.origin, MeshOrigin::Authored);
    let (lo, hi) = bounds(&m);
    assert!(near(lo, [0.0; 3], 1e-5), "lo {lo:?}");
    assert!(near(hi, [0.25, 0.125, 0.5], 1e-5), "hi {hi:?}");

    for bad in ["0.0", "-1.0", "nan"] {
        let r = box_recipe(&format!("scale = {bad}"));
        let err = r.compile().expect_err(&format!("scale = {bad} must be an error"));
        assert!(err.contains("scale"), "error for scale = {bad} does not name the key: {err}");
    }
    let r = box_recipe("scale = inf");
    assert!(r.compile().is_err(), "scale = inf must be an error");
}

#[test]
fn same_meaning_as_assets_toml() {
    let fallback = 0.6;
    for scale in [None, Some(0.25f32), Some(3.0)] {
        for real_scale in [false, true] {
            for keep_origin in [false, true] {
                for height in [0.5f32, 1.7] {
                    let mut keys = format!("target_height = {height}\nreal_scale = {real_scale}\nkeep_origin = {keep_origin}\n");
                    if let Some(k) = scale {
                        keys.push_str(&format!("scale = {k}\n"));
                    }
                    let asset = compile(&keys);
                    let entry: MeshManifestEntry =
                        toml::from_str(&format!("id = \"sizing_box\"\npath = \"meshes/sizing_box.glb\"\n{keys}")).unwrap();
                    assert_eq!(
                        asset.import,
                        entry.import_options(fallback),
                        "keys:\n{keys}"
                    );
                }
            }
        }
    }
}

#[test]
fn toml_round_trip() {
    let r = box_recipe("keep_origin = true\nreal_scale = true\nscale = 0.5");
    assert!(r.keep_origin && r.real_scale);
    assert_eq!(r.scale, Some(0.5));
    let again: MeshRecipe = toml::from_str(&toml::to_string(&r).unwrap()).unwrap();
    assert!(again.keep_origin && again.real_scale);
    assert_eq!(again.scale, Some(0.5));

    let d = MeshRecipe::default();
    assert_eq!(d.id, "");
    assert_eq!(d.category, "custom");
    assert_eq!(d.description, "");
    assert!((d.target_height - 0.9).abs() < 1e-6);
    assert!(!d.keep_origin && !d.real_scale && d.scale.is_none());
    assert!(!d.replace_builtin && d.texture_size.is_none() && d.nodes.is_empty() && d.parts.is_empty());
    let s = toml::to_string(&d).unwrap();
    for key in ["keep_origin", "real_scale", "scale"] {
        assert!(
            !s.lines().any(|l| l.split('=').next().is_some_and(|k| k.trim() == key)),
            "default recipe writes `{key}`:\n{s}"
        );
    }

    // `manifold asset schema mesh` names the keys and still parses.
    let schema = manifold_assets::asset_schema_example("mesh");
    for key in ["keep_origin", "real_scale", "scale"] {
        assert!(schema.contains(&format!("{key} = ")), "schema does not mention `{key}`");
    }
    toml::from_str::<MeshRecipe>(schema).expect("schema example parses as a recipe");

    // A code-built recipe from the default plus field updates compiles.
    let mut code = box_recipe("");
    let parts = std::mem::take(&mut code.parts);
    let built = MeshRecipe { id: "code_built".into(), parts, keep_origin: true, ..MeshRecipe::default() };
    let m = built.compile().unwrap();
    assert_eq!(m.authored_to_local([0.0; 3]), [0.0; 3]);
}
