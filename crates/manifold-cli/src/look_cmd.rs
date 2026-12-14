//! `manifold look-hashes` and `manifold compile-times`.

use manifold_render::fixtures::{ALL_FIXTURES, FixtureId, run_look_hashes_for};
use manifold_render::{
    BackendPreference, RenderConfig, Renderer, ShadingModel, create_headless_context, physical_mode_support,
};
use std::fs;
use std::path::PathBuf;

fn valid_fixture_names() -> String {
    ALL_FIXTURES.iter().map(|id| id.name()).collect::<Vec<_>>().join(", ")
}

fn parse_shading(v: &str) -> Result<ShadingModel, String> {
    ShadingModel::from_name(v).ok_or_else(|| format!("unknown --shading '{v}' (expected stylised|physical)"))
}

pub fn cmd_look_hashes(args: &[String]) -> Result<(), String> {
    let mut only: Option<FixtureId> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut backend = BackendPreference::Auto;
    let mut shading = ShadingModel::Stylised;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--fixture" if i + 1 < args.len() => {
                let name = &args[i + 1];
                let id = FixtureId::from_name(name).ok_or_else(|| {
                    format!("unknown --fixture '{name}' (expected one of: {})", valid_fixture_names())
                })?;
                only = Some(id);
                i += 2;
            }
            "--shading" if i + 1 < args.len() => {
                shading = parse_shading(&args[i + 1])?;
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                backend = crate::parse_backend(&args[i + 1])?;
                i += 2;
            }
            other => {
                return Err(format!("unknown or incomplete option '{other}' for look-hashes"));
            }
        }
    }

    let ctx = create_headless_context(backend)?;
    if shading == ShadingModel::Physical {
        physical_mode_support(&ctx.adapter)?;
    }
    let ids: &[FixtureId] = match only {
        Some(ref id) => std::slice::from_ref(id),
        None => &ALL_FIXTURES,
    };
    let mut all_lines = Vec::with_capacity(ids.len() * 13);
    for &id in ids {
        let lines = run_look_hashes_for(&ctx, Some(id), shading);
        for line in &lines {
            println!("{line}");
        }
        all_lines.extend(lines);
    }
    if let Some(path) = &out_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create dir error: {e}"))?;
        }
        let mut body = all_lines.join("\n");
        if !body.is_empty() {
            body.push('\n');
        }
        fs::write(path, body).map_err(|e| format!("write error: {e}"))?;
    }
    eprintln!(
        "look-hashes: {} cases ({}) on {} [{:?}]",
        all_lines.len(),
        shading.name(),
        ctx.info.name,
        ctx.info.backend
    );
    Ok(())
}

pub fn cmd_compile_times(args: &[String]) -> Result<(), String> {
    let mut shading = ShadingModel::Stylised;
    let mut backend = BackendPreference::Auto;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--shading" if i + 1 < args.len() => {
                shading = parse_shading(&args[i + 1])?;
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                backend = crate::parse_backend(&args[i + 1])?;
                i += 2;
            }
            other => {
                return Err(format!("unknown or incomplete option '{other}' for compile-times"));
            }
        }
    }

    let ctx = create_headless_context(backend)?;
    let cfg = RenderConfig { output_size: (256, 144), shading, ..RenderConfig::default() };
    let mut renderer = Renderer::new(&ctx.device, &ctx.queue, &ctx.info, wgpu::TextureFormat::Rgba8Unorm, cfg);
    if shading == ShadingModel::Physical {
        renderer.prepare_physical(&ctx.device, ctx.adapter.get_downlevel_capabilities().flags)?;
    }
    let ct = renderer.compile_times();
    let phys_naga = ct.physical_naga_ms.map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
    let phys_pipe = ct.physical_pipeline_ms.map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
    println!(
        "stylised_naga_ms={:.3} stylised_pipeline_ms={:.3} physical_naga_ms={phys_naga} physical_pipeline_ms={phys_pipe} total_ms={:.3}",
        ct.stylised_naga_ms, ct.stylised_pipeline_ms, renderer.shader_compile_ms,
    );
    eprintln!("compile-times: {} [{:?}]", ctx.info.name, ctx.info.backend);
    Ok(())
}
