//! CLI handler for `manifold make realism-kit`.

use manifold_assets::realism_kit::{DirSink, KitGroup, KitOptions, KitProfile, generate_into};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

fn group_names_csv() -> String {
    KitGroup::ALL.iter().map(|g| g.name()).collect::<Vec<_>>().join(", ")
}

/// Usage text for `manifold make realism-kit --help`.
pub fn realism_kit_usage() -> &'static str {
    static USAGE: OnceLock<String> = OnceLock::new();
    USAGE.get_or_init(|| {
        format!(
            "\
manifold make realism-kit --out <DIR> [--seed <u64>] [--quick] [--only <group,group,..>]
  Write the generated realism test kit (glTF meshes with PBR maps, reference images, kit.toml) into DIR.
  Deterministic: the same seed on the same machine writes the same bytes.
  --seed   seed of the generated (non-calibration) assets, default 1
  --quick  small maps and meshes (same code paths), for tests and CI
  --only   groups to write, comma-separated: {} (default: all)",
            group_names_csv()
        )
    })
}

/// Run `manifold make realism-kit` with the arguments after `realism-kit`.
pub fn cmd_realism_kit(args: &[String]) -> Result<(), String> {
    let mut out_dir: Option<PathBuf> = None;
    let mut seed: u64 = 1;
    let mut profile = KitProfile::Full;
    let mut groups: Vec<KitGroup> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                let val = args.get(i + 1).ok_or("`make realism-kit` needs a directory path after --out")?;
                out_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--seed" => {
                let val = args.get(i + 1).ok_or("missing value after --seed")?;
                let parsed: u64 =
                    val.parse().map_err(|_| format!("invalid --seed '{val}' (expected integer 0..={})", i64::MAX))?;
                if parsed > i64::MAX as u64 {
                    return Err(format!("--seed '{val}' exceeds TOML i64::MAX ({})", i64::MAX));
                }
                seed = parsed;
                i += 2;
            }
            "--quick" => {
                profile = KitProfile::Quick;
                i += 1;
            }
            "--only" => {
                let val = args.get(i + 1).ok_or("missing group list after --only")?;
                if val.trim().is_empty() {
                    return Err(format!("empty --only list (expected comma-separated: {})", group_names_csv()));
                }
                for part in val.split(',') {
                    let g = KitGroup::from_name(part).ok_or_else(|| {
                        format!("unknown realism-kit group '{part}' (expected: {})", group_names_csv())
                    })?;
                    groups.push(g);
                }
                i += 2;
            }
            other => {
                return Err(format!("unknown argument '{other}' for `make realism-kit`"));
            }
        }
    }

    let out_dir = out_dir.ok_or("`make realism-kit` needs --out <DIR>")?;
    let opts = KitOptions { seed, profile, groups };
    let t0 = Instant::now();
    let mut sink = DirSink::new(&out_dir)?;
    let manifest = generate_into(&opts, &mut sink)?;
    let elapsed = t0.elapsed().as_secs_f64();

    for m in &manifest.meshes {
        println!("  {:<32} {:>8} tris  {}", m.name, m.triangles, m.file);
    }
    for l in &manifest.layouts {
        println!("  {:<32} {:>8} inst  {} ({} unique tris)", l.name, l.placements, l.file, l.unique_triangles);
    }
    for r in &manifest.references {
        println!("  {:<32} {:>13}  {}", r.name, "reference", r.file);
    }
    let variants: Vec<_> = manifest.surfaces.iter().filter(|s| s.variant_of.is_some()).collect();
    if !variants.is_empty() {
        let px = variants[0].size_px;
        let gpu_bytes: u64 = variants.iter().map(|s| 3u64 * u64::from(s.size_px) * u64::from(s.size_px) * 4).sum();
        let gib = gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!("  {} variants x 3 maps at {} = {:.1} GiB of RGBA8 on the GPU before mips", variants.len(), px, gib);
    }
    println!(
        "wrote {} files, {:.1} MB, in {:.2} s into {}",
        sink.files_written,
        sink.bytes_written as f64 / 1_048_576.0,
        elapsed,
        out_dir.display()
    );
    Ok(())
}
