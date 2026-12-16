//! `manifold realism-reference` — CPU path-traced reference crop renderer and optional GPU comparison harness.

use manifold_assets::AssetRegistry;
use manifold_core::gpu::{GpuCell, pack_cells};
use manifold_core::view::Camera;
use manifold_core::world::World;
use manifold_light::{BakeConfig, bake};
use manifold_render::fixtures::{ALL_FIXTURES, Fixture, FixtureId, fixture};
use manifold_render::reference::{
    CAPTURE_FACE_SIZE, CompareInput, CompareReport, EngineUnits, GPU_PRIMARY_RANGE, GpuCompareConfig, PixelFilter,
    RefCamera, RefConfig, RefCrop, RefEnvironment, RefPose, RefStats, build_valid_mask, capture_sky_and_sun_gpu,
    compare, pre_exposure, ref_scene_from_pose_with_sun, render_gpu_linear, render_reference, write_diff_png,
    write_pfm, write_pfm_grey, write_png_preview,
};
use manifold_render::{
    BackendPreference, DEFAULT_PHYSICAL_EV100, Denoise, RayQuality, create_headless_context, physical_mode_support,
};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = "\
manifold realism-reference --pose fixture:<name> | world:<file.ron|.json>
    [--camera CELL,X,Y,Z,YAW_DEG,PITCH_DEG[,FOV_DEG]]   (required for world:)
    --crop X,Y,W,H  [--size WxH (1280x720)]  [--spp N (256)]  [--seed N (1)]  [--threads N (0)]
    [--max-bounces N (32)]  [--pixel box|centre (box)]  [--out DIR (out/reference)]
    [--sky capture|black|constant:R,G,B (capture)]  [--capture-face N (128)]
    [--gpu] [--backend auto|vulkan|dx12|metal] [--quality off|low|high|ultra (high)]
    [--denoise filtered|raw (filtered)] [--ev EV100 (9)] [--frames N (64)]
    [--region NAME=X,Y,W,H]...  [--contact UNDER,OPEN]  [--clamp X]
    [--max-mare F] [--min-ssim F] [--min-hf F] [--max-contact F]

OPTIONS:
  --pose SPEC            Pose source: fixture:<name> or world:<file.ron|.json> (required)
  --camera SPEC          Camera override: CELL,X,Y,Z,YAW_DEG,PITCH_DEG[,FOV_DEG] (required for world:)
  --crop X,Y,W,H         Crop rectangle inside --size (required)
  --size WxH             Full image dimensions in pixels (default 1280x720)
  --spp N                Path samples per pixel, >= 1 (default 256)
  --seed N               Deterministic RNG seed (default 1)
  --threads N            Worker thread count, 0 = all CPUs (default 0)
  --max-bounces N        Maximum scattering bounces (default 32)
  --pixel box|centre     Sub-pixel filter (default box)
  --out DIR              Output directory for PFM/PNG/JSON files (default out/reference)
  --sky SOURCE           Sky environment: capture, black, or constant:R,G,B (default capture)
  --capture-face N       Cube face resolution for --sky capture (default 128)
  --gpu                  Also render the pose on the GPU in physical Bilinear mode and compute metrics
  --backend NAME         GPU backend: auto|vulkan|dx12|metal (default auto)
  --quality LEVEL        GPU ray quality: off|low|high|ultra (default high)
  --denoise MODE         GPU denoiser mode: filtered|raw (default filtered)
  --ev EV100             Manual physical EV100 for GPU capture/render and PNG previews (default 9)
  --frames N             GPU warm-up frame count, >= 1 (default 64)
  --region NAME=X,Y,W,H  Named crop-relative sub-region for mean luminance reporting (repeatable)
  --contact UNDER,OPEN   Pair of named regions for contact-shadow ratio error
  --clamp X              Optional diagnostic luminance clamp on paths after bounce 1
  --max-mare F           Fail if MARE exceeds F
  --min-ssim F           Fail if tone-mapped SSIM is below F
  --min-hf F             Fail if noise-corrected Laplacian HF ratio is below F
  --max-contact F        Fail if contact-shadow ratio error exceeds F";

#[derive(Clone, Debug, PartialEq)]
enum SkySource {
    Capture,
    Black,
    Constant([f32; 3]),
}

impl SkySource {
    fn label(&self) -> String {
        match self {
            Self::Capture => "capture".to_string(),
            Self::Black => "black".to_string(),
            Self::Constant([r, g, b]) => format!("constant:{r},{g},{b}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ParsedArgs {
    pose: String,
    camera: Option<Camera>,
    crop: RefCrop,
    size: (u32, u32),
    spp: u32,
    seed: u64,
    threads: usize,
    max_bounces: u32,
    pixel_filter: PixelFilter,
    out_dir: PathBuf,
    sky: SkySource,
    capture_face: u32,
    gpu: bool,
    backend: BackendPreference,
    quality: RayQuality,
    denoise: Denoise,
    ev100: f32,
    frames: u32,
    regions: Vec<(String, RefCrop)>,
    contact: Option<(String, String)>,
    clamp: Option<f32>,
    max_mare: Option<f64>,
    min_ssim: Option<f64>,
    min_hf: Option<f64>,
    max_contact: Option<f64>,
}

enum PoseData {
    Fixture { fixture: Box<Fixture>, camera: Camera },
    World { world: Box<World>, cells: Vec<GpuCell>, registry: Box<AssetRegistry>, camera: Camera },
}

impl PoseData {
    fn as_ref_pose(&self) -> RefPose<'_> {
        match self {
            Self::Fixture { fixture, camera } => {
                let mut pose = RefPose::from_fixture(fixture);
                pose.camera = *camera;
                pose
            }
            Self::World { world, cells, registry, camera } => RefPose::from_world(world, cells, registry, *camera),
        }
    }
}

fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let (a, b) =
        s.split_once('x').or_else(|| s.split_once('X')).ok_or_else(|| format!("bad --size '{s}' (expected WxH)"))?;
    let w: u32 = a.parse().map_err(|_| format!("bad --size width '{a}'"))?;
    let h: u32 = b.parse().map_err(|_| format!("bad --size height '{b}'"))?;
    if w == 0 || h == 0 {
        return Err(format!("--size dimensions must be > 0, got {w}x{h}"));
    }
    Ok((w, h))
}

fn parse_crop(s: &str) -> Result<RefCrop, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 4 {
        return Err(format!("bad crop '{s}' (expected X,Y,W,H)"));
    }
    let x: u32 = parts[0].parse().map_err(|_| format!("bad crop x '{}'", parts[0]))?;
    let y: u32 = parts[1].parse().map_err(|_| format!("bad crop y '{}'", parts[1]))?;
    let w: u32 = parts[2].parse().map_err(|_| format!("bad crop w '{}'", parts[2]))?;
    let h: u32 = parts[3].parse().map_err(|_| format!("bad crop h '{}'", parts[3]))?;
    if w == 0 || h == 0 {
        return Err(format!("crop width and height must be > 0, got {w}x{h}"));
    }
    Ok(RefCrop { x, y, w, h })
}

fn parse_camera(s: &str) -> Result<Camera, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 6 && parts.len() != 7 {
        return Err(format!("bad --camera '{s}' (expected CELL,X,Y,Z,YAW_DEG,PITCH_DEG[,FOV_DEG])"));
    }
    let cell: u32 = parts[0].parse().map_err(|_| format!("bad --camera cell '{}'", parts[0]))?;
    let x: f32 = parts[1].parse().map_err(|_| format!("bad --camera x '{}'", parts[1]))?;
    let y: f32 = parts[2].parse().map_err(|_| format!("bad --camera y '{}'", parts[2]))?;
    let z: f32 = parts[3].parse().map_err(|_| format!("bad --camera z '{}'", parts[3]))?;
    let yaw_deg: f32 = parts[4].parse().map_err(|_| format!("bad --camera yaw '{}'", parts[4]))?;
    let pitch_deg: f32 = parts[5].parse().map_err(|_| format!("bad --camera pitch '{}'", parts[5]))?;
    let fov_deg: f32 = if parts.len() == 7 {
        parts[6].parse().map_err(|_| format!("bad --camera fov '{}'", parts[6]))?
    } else {
        Camera::default().fov_y.to_degrees()
    };
    if ![x, y, z, yaw_deg, pitch_deg, fov_deg].iter().all(|v| v.is_finite()) {
        return Err("all --camera coordinates and angles must be finite".to_string());
    }
    if fov_deg <= 0.0 || fov_deg >= 179.0 {
        return Err(format!("--camera fov_deg must be in (0, 179), got {fov_deg}"));
    }
    Ok(Camera {
        cell,
        pos: [x, y, z],
        yaw: yaw_deg.to_radians(),
        pitch: pitch_deg.to_radians(),
        roll: 0.0,
        mirror: false,
        fov_y: fov_deg.to_radians(),
    })
}

fn parse_sky(s: &str) -> Result<SkySource, String> {
    if s == "capture" {
        return Ok(SkySource::Capture);
    }
    if s == "black" {
        return Ok(SkySource::Black);
    }
    if let Some(rest) = s.strip_prefix("constant:") {
        let parts: Vec<&str> = rest.split(',').collect();
        if parts.len() != 3 {
            return Err(format!("bad --sky '{s}' (expected constant:R,G,B)"));
        }
        let r: f32 = parts[0].parse().map_err(|_| format!("bad --sky R '{}'", parts[0]))?;
        let g: f32 = parts[1].parse().map_err(|_| format!("bad --sky G '{}'", parts[1]))?;
        let b: f32 = parts[2].parse().map_err(|_| format!("bad --sky B '{}'", parts[2]))?;
        if ![r, g, b].iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(format!("--sky constant channels must be finite and >= 0, got {r},{g},{b}"));
        }
        return Ok(SkySource::Constant([r, g, b]));
    }
    Err(format!("unknown --sky '{s}' (expected capture|black|constant:R,G,B)"))
}

fn parse_region(s: &str) -> Result<(String, RefCrop), String> {
    let (name, coords) = s.split_once('=').ok_or_else(|| format!("bad --region '{s}' (expected NAME=X,Y,W,H)"))?;
    if name.is_empty() {
        return Err("region name cannot be empty".to_string());
    }
    let crop = parse_crop(coords)?;
    Ok((name.to_string(), crop))
}

fn parse_backend_opt(s: &str) -> Result<BackendPreference, String> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(BackendPreference::Auto),
        "vulkan" | "vk" => Ok(BackendPreference::Vulkan),
        "dx12" | "d3d12" => Ok(BackendPreference::Dx12),
        "metal" | "mtl" => Ok(BackendPreference::Metal),
        other => Err(format!("unknown --backend '{other}' (expected auto|vulkan|dx12|metal)")),
    }
}

fn parse_quality_opt(s: &str) -> Result<RayQuality, String> {
    match s.to_ascii_lowercase().as_str() {
        "off" => Ok(RayQuality::Off),
        "low" => Ok(RayQuality::Low),
        "high" => Ok(RayQuality::High),
        "ultra" => Ok(RayQuality::Ultra),
        other => Err(format!("unknown --quality '{other}' (expected off|low|high|ultra)")),
    }
}

fn parse_denoise_opt(s: &str) -> Result<Denoise, String> {
    match s.to_ascii_lowercase().as_str() {
        "filtered" => Ok(Denoise::Filtered),
        "raw" => Ok(Denoise::Raw),
        other => Err(format!("unknown --denoise '{other}' (expected filtered|raw)")),
    }
}

fn parse_args(args: &[String]) -> Result<ParsedArgs, String> {
    let mut pose: Option<String> = None;
    let mut camera: Option<Camera> = None;
    let mut crop: Option<RefCrop> = None;
    let mut size = (1280u32, 720u32);
    let mut spp = 256u32;
    let mut seed = 1u64;
    let mut threads = 0usize;
    let mut max_bounces = 32u32;
    let mut pixel_filter = PixelFilter::Box;
    let mut out_dir = PathBuf::from("out/reference");
    let mut sky = SkySource::Capture;
    let mut capture_face = CAPTURE_FACE_SIZE;
    let mut gpu = false;
    let mut backend = BackendPreference::Auto;
    let mut quality = RayQuality::High;
    let mut denoise = Denoise::Filtered;
    let mut ev100 = DEFAULT_PHYSICAL_EV100;
    let mut frames = 64u32;
    let mut regions: Vec<(String, RefCrop)> = Vec::new();
    let mut contact: Option<(String, String)> = None;
    let mut clamp: Option<f32> = None;
    let mut max_mare: Option<f64> = None;
    let mut min_ssim: Option<f64> = None;
    let mut min_hf: Option<f64> = None;
    let mut max_contact: Option<f64> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<&str, String> {
            if *idx + 1 >= args.len() {
                return Err(format!("{name} requires a value"));
            }
            *idx += 1;
            Ok(args[*idx].as_str())
        };
        match flag {
            "--pose" => pose = Some(next_val(&mut i, "--pose")?.to_string()),
            "--camera" => camera = Some(parse_camera(next_val(&mut i, "--camera")?)?),
            "--crop" => crop = Some(parse_crop(next_val(&mut i, "--crop")?)?),
            "--size" => size = parse_size(next_val(&mut i, "--size")?)?,
            "--spp" => {
                let v = next_val(&mut i, "--spp")?;
                spp = v.parse().map_err(|_| format!("bad --spp '{v}'"))?;
            }
            "--seed" => {
                let v = next_val(&mut i, "--seed")?;
                seed = v.parse().map_err(|_| format!("bad --seed '{v}'"))?;
            }
            "--threads" => {
                let v = next_val(&mut i, "--threads")?;
                threads = v.parse().map_err(|_| format!("bad --threads '{v}'"))?;
            }
            "--max-bounces" => {
                let v = next_val(&mut i, "--max-bounces")?;
                max_bounces = v.parse().map_err(|_| format!("bad --max-bounces '{v}'"))?;
            }
            "--pixel" => {
                let v = next_val(&mut i, "--pixel")?;
                pixel_filter = match v {
                    "box" => PixelFilter::Box,
                    "centre" => PixelFilter::Centre,
                    other => return Err(format!("unknown --pixel '{other}' (expected box|centre)")),
                };
            }
            "--out" => out_dir = PathBuf::from(next_val(&mut i, "--out")?),
            "--sky" => sky = parse_sky(next_val(&mut i, "--sky")?)?,
            "--capture-face" => {
                let v = next_val(&mut i, "--capture-face")?;
                capture_face = v.parse().map_err(|_| format!("bad --capture-face '{v}'"))?;
                if capture_face == 0 {
                    return Err("--capture-face must be >= 1".to_string());
                }
            }
            "--gpu" => gpu = true,
            "--backend" => backend = parse_backend_opt(next_val(&mut i, "--backend")?)?,
            "--quality" => quality = parse_quality_opt(next_val(&mut i, "--quality")?)?,
            "--denoise" => denoise = parse_denoise_opt(next_val(&mut i, "--denoise")?)?,
            "--ev" => {
                let v = next_val(&mut i, "--ev")?;
                ev100 = v.parse().map_err(|_| format!("bad --ev '{v}'"))?;
                if !ev100.is_finite() {
                    return Err(format!("--ev must be finite, got {ev100}"));
                }
            }
            "--frames" => {
                let v = next_val(&mut i, "--frames")?;
                frames = v.parse().map_err(|_| format!("bad --frames '{v}'"))?;
                if frames == 0 {
                    return Err("--frames must be >= 1".to_string());
                }
            }
            "--region" => regions.push(parse_region(next_val(&mut i, "--region")?)?),
            "--contact" => {
                let v = next_val(&mut i, "--contact")?;
                let (u, o) = v.split_once(',').ok_or_else(|| format!("bad --contact '{v}' (expected UNDER,OPEN)"))?;
                contact = Some((u.to_string(), o.to_string()));
            }
            "--clamp" => {
                let v = next_val(&mut i, "--clamp")?;
                let c: f32 = v.parse().map_err(|_| format!("bad --clamp '{v}'"))?;
                if !c.is_finite() || c <= 0.0 {
                    return Err(format!("--clamp must be finite and > 0, got {c}"));
                }
                clamp = Some(c);
            }
            "--max-mare" => {
                let v = next_val(&mut i, "--max-mare")?;
                let f: f64 = v.parse().map_err(|_| format!("bad --max-mare '{v}'"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("--max-mare must be finite and >= 0, got {f}"));
                }
                max_mare = Some(f);
            }
            "--min-ssim" => {
                let v = next_val(&mut i, "--min-ssim")?;
                let f: f64 = v.parse().map_err(|_| format!("bad --min-ssim '{v}'"))?;
                if !f.is_finite() {
                    return Err(format!("--min-ssim must be finite, got {f}"));
                }
                min_ssim = Some(f);
            }
            "--min-hf" => {
                let v = next_val(&mut i, "--min-hf")?;
                let f: f64 = v.parse().map_err(|_| format!("bad --min-hf '{v}'"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("--min-hf must be finite and >= 0, got {f}"));
                }
                min_hf = Some(f);
            }
            "--max-contact" => {
                let v = next_val(&mut i, "--max-contact")?;
                let f: f64 = v.parse().map_err(|_| format!("bad --max-contact '{v}'"))?;
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("--max-contact must be finite and >= 0, got {f}"));
                }
                max_contact = Some(f);
            }
            other => return Err(format!("unknown flag '{other}' for `manifold realism-reference`")),
        }
        i += 1;
    }

    let pose = pose.ok_or("missing required --pose <fixture:NAME|world:FILE>")?;
    let crop = crop.ok_or("missing required --crop X,Y,W,H")?;
    if spp == 0 {
        return Err("--spp must be >= 1, got 0".to_string());
    }
    crop.check(size.0, size.1)?;

    // Validate regions lie inside the crop and check contact names.
    for (name, r) in &regions {
        r.check(crop.w, crop.h).map_err(|e| format!("region '{name}' outside crop {}x{}: {e}", crop.w, crop.h))?;
    }
    if let Some((under, open)) = &contact {
        if !regions.iter().any(|(n, _)| n == under) {
            return Err(format!("--contact names unknown region '{under}'"));
        }
        if !regions.iter().any(|(n, _)| n == open) {
            return Err(format!("--contact names unknown region '{open}'"));
        }
    }

    Ok(ParsedArgs {
        pose,
        camera,
        crop,
        size,
        spp,
        seed,
        threads,
        max_bounces,
        pixel_filter,
        out_dir,
        sky,
        capture_face,
        gpu,
        backend,
        quality,
        denoise,
        ev100,
        frames,
        regions,
        contact,
        clamp,
        max_mare,
        min_ssim,
        min_hf,
        max_contact,
    })
}

fn resolve_pose(spec: &str, camera_override: Option<Camera>) -> Result<PoseData, String> {
    if let Some(name) = spec.strip_prefix("fixture:") {
        let Some(id) = FixtureId::from_name(name) else {
            let names: Vec<&str> = ALL_FIXTURES.iter().map(|f| f.name()).collect();
            return Err(format!("unknown fixture '{name}' (available: {})", names.join(", ")));
        };
        let f = fixture(id);
        let cam = camera_override.unwrap_or(f.camera);
        if (cam.cell as usize) >= f.world.len() {
            return Err(format!(
                "--camera cell {} is out of range for fixture '{name}' ({} cells)",
                cam.cell,
                f.world.len()
            ));
        }
        return Ok(PoseData::Fixture { fixture: Box::new(f), camera: cam });
    }

    if let Some(path_str) = spec.strip_prefix("world:") {
        let cam = camera_override.ok_or("world: pose requires --camera CELL,X,Y,Z,YAW_DEG,PITCH_DEG[,FOV_DEG]")?;
        let path = Path::new(path_str);
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext != "ron" && ext != "json" {
            return Err(format!("world file '{}' must end in .ron or .json", path.display()));
        }
        let raw = fs::read_to_string(path).map_err(|e| format!("cannot read '{}': {e}", path.display()))?;
        let world = if ext == "ron" { World::from_ron_str(&raw)? } else { World::from_json_str(&raw)? };
        if world.is_empty() {
            return Err(format!("world '{}' has no cells", path.display()));
        }
        if (cam.cell as usize) >= world.len() {
            return Err(format!(
                "--camera cell {} is out of range for world '{}' ({} cells)",
                cam.cell,
                path.display(),
                world.len()
            ));
        }
        let light_bake = bake(&world, &BakeConfig::default());
        let cells = pack_cells(&world, &light_bake);
        let registry = AssetRegistry::empty();
        return Ok(PoseData::World { world: Box::new(world), cells, registry: Box::new(registry), camera: cam });
    }

    Err(format!("unknown --pose prefix in '{spec}' (expected fixture:<name> or world:<file.ron|.json>)"))
}

#[derive(Serialize)]
struct ReferenceJson<'a> {
    pose: &'a str,
    camera: Camera,
    size: [u32; 2],
    crop: [u32; 4],
    spp: u32,
    seed: u64,
    threads: usize,
    max_bounces: u32,
    pixel_filter: &'a str,
    sky_source: String,
    capture_millis: Option<f64>,
    stats: StatsJson,
    rays_per_second: f64,
    luminaires_ignored: usize,
    dynamic_lights_skipped: usize,
    warnings: &'a [String],
}

#[derive(Serialize)]
struct StatsJson {
    paths: u64,
    rays: u64,
    shadow_rays: u64,
    nonfinite_samples: u64,
    out_of_range: u64,
    unsupported_hits: u64,
    material_fallbacks: u64,
    missing_layers: u64,
    light_images: u64,
    light_images_dropped: u64,
    light_hits: u64,
    glass_events: u64,
    glass_cut: u64,
    inside_light: u64,
    millis: f64,
}

impl From<RefStats> for StatsJson {
    fn from(s: RefStats) -> Self {
        Self {
            paths: s.paths,
            rays: s.rays,
            shadow_rays: s.shadow_rays,
            nonfinite_samples: s.nonfinite_samples,
            out_of_range: s.out_of_range,
            unsupported_hits: s.unsupported_hits,
            material_fallbacks: s.material_fallbacks,
            missing_layers: s.missing_layers,
            light_images: s.light_images,
            light_images_dropped: s.light_images_dropped,
            light_hits: s.light_hits,
            glass_events: s.glass_events,
            glass_cut: s.glass_cut,
            inside_light: s.inside_light,
            millis: s.millis,
        }
    }
}

#[derive(Serialize)]
struct MetricsJson<'a> {
    pose: &'a str,
    size: [u32; 2],
    crop: [u32; 4],
    ev100: f32,
    pre_exposure: f32,
    gpu_frames: u32,
    denoise: &'a str,
    gpu_millis: f64,
    dropped_dynamic_lights: usize,
    report: &'a CompareReport,
    warnings: &'a [String],
}

pub fn cmd_realism_reference(args: &[String]) -> Result<(), String> {
    let parsed = parse_args(args)?;
    let pose_data = resolve_pose(&parsed.pose, parsed.camera)?;
    let pose = pose_data.as_ref_pose();

    let need_gpu_ctx = parsed.gpu || matches!(parsed.sky, SkySource::Capture);
    let gpu_ctx = if need_gpu_ctx {
        match create_headless_context(parsed.backend) {
            Ok(ctx) => {
                if let Err(err) = physical_mode_support(&ctx.adapter) {
                    return Err(format!("GPU does not support physical mode: {err}"));
                }
                Some(ctx)
            }
            Err(err) => {
                if matches!(parsed.sky, SkySource::Capture) && !parsed.gpu {
                    return Err(format!("no GPU for the sky capture: use --sky black or --sky constant:R,G,B ({err})"));
                }
                return Err(format!(
                    "no GPU for the sky capture / --gpu comparison: use --sky black or --sky constant:R,G,B without --gpu ({err})"
                ));
            }
        }
    } else {
        None
    };

    let mut capture_millis = None;
    let mut captured_sun = None;
    let env = match parsed.sky {
        SkySource::Black => RefEnvironment::Black,
        SkySource::Constant(c) => RefEnvironment::Constant(c),
        SkySource::Capture => {
            let ctx = gpu_ctx.as_ref().expect("gpu context required for capture");
            let t0 = Instant::now();
            let (eq, sun) = capture_sky_and_sun_gpu(ctx, &pose.sky, pose.time_secs, None)?;
            capture_millis = Some(t0.elapsed().as_secs_f64() * 1000.0);
            captured_sun = sun;
            RefEnvironment::Equirect(eq)
        }
    };

    let units = EngineUnits::default();
    let translated = ref_scene_from_pose_with_sun(&pose, env, captured_sun, &units)?;
    let mut warnings = translated.warnings;

    let ref_cam = RefCamera::new(pose.camera, parsed.size.0, parsed.size.1);
    let ref_cfg = RefConfig {
        spp: parsed.spp,
        seed: parsed.seed,
        threads: parsed.threads,
        max_bounces: parsed.max_bounces,
        primary_range: GPU_PRIMARY_RANGE,
        pixel_filter: parsed.pixel_filter,
        clamp: parsed.clamp,
        ..RefConfig::default()
    };

    let ref_img = render_reference(&translated.scene, &ref_cam, parsed.crop, &ref_cfg)?;

    fs::create_dir_all(&parsed.out_dir).map_err(|e| format!("create dir '{}': {e}", parsed.out_dir.display()))?;
    let p = pre_exposure(parsed.ev100);
    write_pfm(&parsed.out_dir.join("reference.pfm"), parsed.crop.w, parsed.crop.h, &ref_img.radiance)?;
    write_pfm_grey(&parsed.out_dir.join("reference_var.pfm"), parsed.crop.w, parsed.crop.h, &ref_img.variance)?;
    write_png_preview(&parsed.out_dir.join("reference.png"), parsed.crop.w, parsed.crop.h, &ref_img.radiance, p, None)?;

    let rays_per_second =
        if ref_img.stats.millis > 0.0 { ref_img.stats.rays as f64 / (ref_img.stats.millis * 1.0e-3) } else { 0.0 };
    let ref_meta = ReferenceJson {
        pose: &parsed.pose,
        camera: pose.camera,
        size: [parsed.size.0, parsed.size.1],
        crop: [parsed.crop.x, parsed.crop.y, parsed.crop.w, parsed.crop.h],
        spp: parsed.spp,
        seed: parsed.seed,
        threads: parsed.threads,
        max_bounces: parsed.max_bounces,
        pixel_filter: match parsed.pixel_filter {
            PixelFilter::Box => "box",
            PixelFilter::Centre => "centre",
        },
        sky_source: parsed.sky.label(),
        capture_millis,
        stats: ref_img.stats.into(),
        rays_per_second,
        luminaires_ignored: translated.luminaires_ignored,
        dynamic_lights_skipped: translated.dynamic_lights_skipped,
        warnings: &warnings,
    };
    let ref_json_str = serde_json::to_string_pretty(&ref_meta).map_err(|e| format!("serialize reference.json: {e}"))?;
    fs::write(parsed.out_dir.join("reference.json"), ref_json_str).map_err(|e| format!("write reference.json: {e}"))?;

    println!(
        "Reference: {} crop={}x{} @ {} spp -> {:.1} ms ({:.2} M rays/s) -> {}",
        parsed.pose,
        parsed.crop.w,
        parsed.crop.h,
        parsed.spp,
        ref_img.stats.millis,
        rays_per_second * 1.0e-6,
        parsed.out_dir.display()
    );
    if let Some(cm) = capture_millis {
        println!("Sky capture ({}x6): {:.1} ms", parsed.capture_face, cm);
    }
    for w in &warnings {
        eprintln!("warning: {w}");
    }

    if !parsed.gpu {
        return Ok(());
    }

    let ctx = gpu_ctx.as_ref().expect("gpu context required for --gpu");
    let gpu_cfg = GpuCompareConfig {
        size: parsed.size,
        quality: parsed.quality,
        ev100: parsed.ev100,
        frames: parsed.frames,
        denoise: parsed.denoise,
    };
    let t_gpu = Instant::now();
    let gpu_lin = render_gpu_linear(ctx, &pose, &gpu_cfg)?;
    let gpu_millis = t_gpu.elapsed().as_secs_f64() * 1000.0;
    if gpu_lin.dropped_dynamic_lights > 0 {
        let msg = format!(
            "GPU dropped {} dynamic light(s); GPU lit fewer lights than the reference",
            gpu_lin.dropped_dynamic_lights
        );
        eprintln!("warning: {msg}");
        warnings.push(msg);
    }

    // Crop GPU radiance to match `parsed.crop`.
    let gw = gpu_lin.width as usize;
    let cw = parsed.crop.w as usize;
    let ch = parsed.crop.h as usize;
    let mut gpu_crop = Vec::with_capacity(cw * ch);
    for row in 0..parsed.crop.h {
        let gy = (parsed.crop.y + row) as usize;
        let off = gy * gw + parsed.crop.x as usize;
        gpu_crop.extend_from_slice(&gpu_lin.radiance[off..off + cw]);
    }

    let (valid, misaligned) = build_valid_mask(&ref_img, &gpu_lin.radiance, &gpu_lin.saturated, &gpu_lin.gbuffer);
    let contact_idx = parsed.contact.as_ref().map(|(u, o)| {
        let ui = parsed.regions.iter().position(|(n, _)| n == u).unwrap();
        let oi = parsed.regions.iter().position(|(n, _)| n == o).unwrap();
        (ui, oi)
    });

    let cmp_in = CompareInput {
        width: parsed.crop.w,
        height: parsed.crop.h,
        test: &gpu_crop,
        reference: &ref_img.radiance,
        ref_variance: Some(&ref_img.variance),
        valid: &valid,
    };
    let mut report = compare(&cmp_in, gpu_lin.pre_exposure, &parsed.regions, contact_idx);
    report.misaligned_pixels = misaligned;

    write_pfm(&parsed.out_dir.join("gpu.pfm"), parsed.crop.w, parsed.crop.h, &gpu_crop)?;
    write_png_preview(
        &parsed.out_dir.join("gpu.png"),
        parsed.crop.w,
        parsed.crop.h,
        &gpu_crop,
        gpu_lin.pre_exposure,
        None,
    )?;
    write_diff_png(
        &parsed.out_dir.join("diff.png"),
        parsed.crop.w,
        parsed.crop.h,
        &gpu_crop,
        &ref_img.radiance,
        &valid,
    )?;

    let metrics_meta = MetricsJson {
        pose: &parsed.pose,
        size: [parsed.size.0, parsed.size.1],
        crop: [parsed.crop.x, parsed.crop.y, parsed.crop.w, parsed.crop.h],
        ev100: parsed.ev100,
        pre_exposure: gpu_lin.pre_exposure,
        gpu_frames: parsed.frames,
        denoise: match parsed.denoise {
            Denoise::Filtered => "filtered",
            Denoise::Raw => "raw",
        },
        gpu_millis,
        dropped_dynamic_lights: gpu_lin.dropped_dynamic_lights,
        report: &report,
        warnings: &warnings,
    };
    let metrics_str =
        serde_json::to_string_pretty(&metrics_meta).map_err(|e| format!("serialize metrics.json: {e}"))?;
    fs::write(parsed.out_dir.join("metrics.json"), metrics_str).map_err(|e| format!("write metrics.json: {e}"))?;

    println!("GPU ({}x{}, {} frames): {:.1} ms", parsed.size.0, parsed.size.1, parsed.frames, gpu_millis);
    println!(
        "  valid_pixels      : {} (masked={}, misaligned={})",
        report.valid_pixels, report.masked_pixels, report.misaligned_pixels
    );
    println!(
        "  MARE (3x3 box)    : {:.4} (R={:.4} G={:.4} B={:.4})",
        report.mare, report.mare_rgb[0], report.mare_rgb[1], report.mare_rgb[2]
    );
    println!(
        "  HF energy ratio   : {:.4} (test={:.4e}, ref={:.4e})",
        report.hf_ratio, report.hf_energy_test, report.hf_energy_reference
    );
    println!("  SSIM (tone-mapped): {:.4}", report.ssim);
    for reg in &report.regions {
        println!(
            "  region {:<14}: test={:.3} ref={:.3} ratio={:.4}",
            reg.name, reg.test_mean, reg.reference_mean, reg.ratio
        );
    }
    if let Some(ce) = report.contact_error {
        println!("  contact_error     : {:.4}", ce);
    }

    // Evaluate thresholds after all files are written.
    let mut failures = Vec::new();
    if report.valid_pixels == 0 {
        failures.push("valid_pixels == 0 (empty counted pixel set)".to_string());
    }
    if let Some(lim) = parsed.max_mare
        && (!report.mare.is_finite() || report.mare > lim)
    {
        failures.push(format!("mare {:.4} exceeds --max-mare {:.4}", report.mare, lim));
    }
    if let Some(lim) = parsed.min_ssim
        && (!report.ssim.is_finite() || report.ssim < lim)
    {
        failures.push(format!("ssim {:.4} below --min-ssim {:.4}", report.ssim, lim));
    }
    if let Some(lim) = parsed.min_hf
        && (!report.hf_ratio.is_finite() || report.hf_ratio < lim)
    {
        failures.push(format!("hf_ratio {:.4} below --min-hf {:.4}", report.hf_ratio, lim));
    }
    if let Some(lim) = parsed.max_contact {
        match report.contact_error {
            Some(ce) if ce.is_finite() && ce <= lim => {}
            Some(ce) => failures.push(format!("contact_error {ce:.4} exceeds --max-contact {lim:.4}")),
            None => failures.push("--max-contact requires --contact UNDER,OPEN".to_string()),
        }
    }
    if !failures.is_empty() {
        return Err(format!("reference thresholds failed: {}", failures.join("; ")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(list: &[&str]) -> Vec<String> {
        list.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parse_crop_and_camera() {
        let parsed = parse_args(&s(&[
            "--pose",
            "fixture:portals",
            "--crop",
            "16,8,96,56",
            "--size",
            "128x72",
            "--camera",
            "2,0.5,0.25,0.6,90,-15,50",
            "--spp",
            "32",
            "--pixel",
            "centre",
        ]))
        .expect("valid args");
        assert_eq!(parsed.crop, RefCrop { x: 16, y: 8, w: 96, h: 56 });
        assert_eq!(parsed.size, (128, 72));
        assert_eq!(parsed.spp, 32);
        assert_eq!(parsed.pixel_filter, PixelFilter::Centre);
        let cam = parsed.camera.expect("camera");
        assert_eq!(cam.cell, 2);
        assert_eq!(cam.pos, [0.5, 0.25, 0.6]);
        assert!((cam.yaw - 90.0_f32.to_radians()).abs() < 1.0e-6);
        assert!((cam.pitch - (-15.0_f32).to_radians()).abs() < 1.0e-6);
        assert!((cam.fov_y - 50.0_f32.to_radians()).abs() < 1.0e-6);

        // Crop outside size is rejected.
        let err = parse_args(&s(&["--pose", "fixture:portals", "--size", "64x64", "--crop", "32,0,40,16"]))
            .expect_err("crop overflow");
        assert!(err.contains("crop"), "{err}");

        // --spp 0 is rejected.
        let err =
            parse_args(&s(&["--pose", "fixture:portals", "--crop", "0,0,16,16", "--spp", "0"])).expect_err("spp 0");
        assert!(err.contains("spp"), "{err}");
    }

    #[test]
    fn pose_names_and_errors() {
        let err = resolve_pose("fixture:nonexistent", None).err().expect("unknown fixture");
        for id in ALL_FIXTURES {
            assert!(err.contains(id.name()), "error `{err}` missing fixture `{}`", id.name());
        }

        let err = resolve_pose("world:some_level.ron", None).err().expect("world without camera");
        assert!(err.contains("--camera"), "{err}");

        assert!(resolve_pose("fixture:courtyard_sun", None).is_ok());
    }

    #[test]
    fn sky_and_threshold_flags() {
        let parsed = parse_args(&s(&[
            "--pose",
            "fixture:room_lights",
            "--crop",
            "0,0,64,36",
            "--sky",
            "constant:10,20,30",
            "--region",
            "under=4,4,16,16",
            "--region",
            "open=32,4,16,16",
            "--contact",
            "under,open",
            "--max-mare",
            "0.12",
            "--min-ssim",
            "0.90",
            "--min-hf",
            "0.75",
            "--max-contact",
            "0.15",
            "--clamp",
            "1000",
        ]))
        .expect("valid flags");
        assert_eq!(parsed.sky, SkySource::Constant([10.0, 20.0, 30.0]));
        assert_eq!(parsed.regions.len(), 2);
        assert_eq!(parsed.contact, Some(("under".to_string(), "open".to_string())));
        assert_eq!(parsed.max_mare, Some(0.12));
        assert_eq!(parsed.min_ssim, Some(0.90));
        assert_eq!(parsed.min_hf, Some(0.75));
        assert_eq!(parsed.max_contact, Some(0.15));
        assert_eq!(parsed.clamp, Some(1000.0));

        // Unknown region in --contact is rejected.
        let err = parse_args(&s(&[
            "--pose",
            "fixture:room_lights",
            "--crop",
            "0,0,64,36",
            "--region",
            "under=0,0,16,16",
            "--contact",
            "under,missing",
        ]))
        .expect_err("unknown contact region");
        assert!(err.contains("missing"), "{err}");

        // Region outside crop is rejected.
        let err = parse_args(&s(&[
            "--pose",
            "fixture:room_lights",
            "--crop",
            "0,0,32,32",
            "--region",
            "bad=24,0,16,16",
        ]))
        .expect_err("region outside crop");
        assert!(err.contains("bad"), "{err}");
    }

    #[test]
    fn denoise_flag_parses_filtered_and_raw() {
        let def = parse_args(&s(&["--pose", "fixture:portals", "--crop", "0,0,16,16"])).expect("default denoise");
        assert_eq!(def.denoise, Denoise::Filtered);

        let raw =
            parse_args(&s(&["--pose", "fixture:portals", "--crop", "0,0,16,16", "--denoise", "raw"])).expect("raw");
        assert_eq!(raw.denoise, Denoise::Raw);

        let filt = parse_args(&s(&["--pose", "fixture:portals", "--crop", "0,0,16,16", "--denoise", "filtered"]))
            .expect("filtered");
        assert_eq!(filt.denoise, Denoise::Filtered);

        let err = parse_args(&s(&["--pose", "fixture:portals", "--crop", "0,0,16,16", "--denoise", "bogus"]))
            .expect_err("invalid denoise");
        assert!(err.contains("--denoise"), "{err}");
    }

    #[test]
    fn unknown_flag_is_an_error() {
        let err = parse_args(&s(&["--pose", "fixture:portals", "--crop", "0,0,16,16", "--bogus-flag"]))
            .expect_err("unknown flag");
        assert!(err.contains("--bogus-flag"), "{err}");
    }
}
