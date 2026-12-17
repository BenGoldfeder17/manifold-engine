//! Triplanar override slots on rays that take a single sample (issue #129): reflections, glass
//! and the physical GI mean path (including its emission mask) read an override image on the
//! projection `slot_dominant_at` picks, the heaviest one of a triplanar floor or ceiling, never
//! on the from-above projection alone (which stretches the image down a steep slope). Only the
//! primary-hit evaluation, which blends every projection, and `slot_dominant_at` itself call
//! `slot_uv_at` directly. Checked on the parsed light modules, so no GPU is needed.

use manifold_render::{ShadingModel, light_shader_source_for};
use std::collections::BTreeSet;

fn parse(name: &str, src: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{e}"));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation error in {name}:\n{e:?}"));
    module
}

fn calls(block: &naga::Block, out: &mut Vec<naga::Handle<naga::Function>>) {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Block(inner) => calls(inner, out),
            naga::Statement::If { accept, reject, .. } => {
                calls(accept, out);
                calls(reject, out);
            }
            naga::Statement::Switch { cases, .. } => cases.iter().for_each(|c| calls(&c.body, out)),
            naga::Statement::Loop { body, continuing, .. } => {
                calls(body, out);
                calls(continuing, out);
            }
            naga::Statement::Call { function, .. } => out.push(*function),
            _ => {}
        }
    }
}

/// How often each function of `module` calls `callee`.
fn callers(module: &naga::Module, callee: &str) -> Vec<(String, usize)> {
    let target = module
        .functions
        .iter()
        .find_map(|(h, f)| (f.name.as_deref() == Some(callee)).then_some(h))
        .unwrap_or_else(|| panic!("function `{callee}` not found"));
    let mut out = Vec::new();
    for (_, f) in module.functions.iter() {
        let mut v = Vec::new();
        calls(&f.body, &mut v);
        let n = v.iter().filter(|&&h| h == target).count();
        if n > 0 {
            out.push((f.name.clone().unwrap_or_default(), n));
        }
    }
    out
}

#[test]
fn single_sample_paths_read_overrides_on_the_dominant_projection() {
    for shading in [ShadingModel::Stylised, ShadingModel::Physical] {
        let module = parse(&format!("light:{shading:?}"), &light_shader_source_for(shading));
        let direct: BTreeSet<String> = callers(&module, "slot_uv_at").into_iter().map(|(f, _)| f).collect();
        let allowed: BTreeSet<String> = ["eval_cell_surface", "slot_dominant_at"].map(String::from).into();
        assert!(
            direct.is_subset(&allowed),
            "{shading:?}: {:?} read override images on the from-above projection only",
            direct.difference(&allowed).collect::<Vec<_>>()
        );
        if shading == ShadingModel::Physical {
            // The GI mean path's emission mask and the specular path.
            let dominant = callers(&module, "slot_dominant_at");
            let n = dominant.iter().find(|(f, _)| f == "cell_surface_sample").map_or(0, |e| e.1);
            assert_eq!(n, 2, "cell_surface_sample calls slot_dominant_at {n} times: {dominant:?}");
        }
    }
}
