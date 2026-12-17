//! Public image decoders and [`PbrSet`], one albedo / normal / ORM (/ height) texture set.
//!
//! The engine has several shapes for "the maps of one material": [`PbrTextureMaps`] (the built-in
//! baker), [`SurfaceSet`] (the realism kit) and the three PNG files of a drop-in override. A
//! [`PbrSet`] is the common one: build it from any of those, or from encoded bytes or a folder,
//! and turn it into a [`MaterialOverride`] for [`crate::AssetRegistry::set_material_override`].
//!
//! ```no_run
//! use manifold_assets::{AssetRegistry, GAME_MATERIAL_FIRST, PbrSet};
//! # fn main() -> Result<(), String> {
//! # let mut assets = AssetRegistry::builtin_starter();
//! // A surface written by `manifold make realism-kit --out kit`.
//! let set = PbrSet::load_dir("kit/surfaces/kit_brick".as_ref())?;
//! let mut brick = set.into_override();
//! brick.world_uv = true;
//! brick.scale = 0.5; // tile size in cells: 1.0 m / CELL_METERS
//! assets.set_material_override(GAME_MATERIAL_FIRST, brick)?;
//! # Ok(()) }
//! ```

use crate::atlas::AtlasImage;
use crate::gltf_import::ImportLimits;
use crate::materials::PbrTextureMaps;
use crate::realism_kit::manifest::KitSurfaceEntry;
use crate::realism_kit::maps::{encode_png_gray16, encode_png_rgba8};
use crate::realism_kit::surfaces::SurfaceSet;
use crate::starter::{MaterialOverride, NormalConvention};
use std::path::Path;

fn open_reader(bytes: &[u8]) -> Result<image::ImageReader<std::io::Cursor<&[u8]>>, String> {
    if bytes.is_empty() {
        return Err("image is empty (0 bytes)".to_string());
    }
    let limits = ImportLimits::default();
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("image format: {e}"))?;
    if reader.format().is_none() {
        return Err("image format not recognised (expected PNG or JPEG)".to_string());
    }
    let mut lim = image::Limits::default();
    lim.max_image_width = Some(limits.max_image_dimension);
    lim.max_image_height = Some(limits.max_image_dimension);
    lim.max_alloc = Some(limits.max_image_alloc);
    reader.limits(lim);
    Ok(reader)
}

fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    let max = ImportLimits::default().max_image_alloc;
    let meta = std::fs::metadata(path).map_err(|e| format!("image '{}': {e}", path.display()))?;
    if meta.len() > max {
        return Err(format!("image '{}' is larger than {max} bytes", path.display()));
    }
    std::fs::read(path).map_err(|e| format!("image '{}': {e}", path.display()))
}

/// Decode a PNG or JPEG held in memory to RGBA8 at its own size.
///
/// Any channel layout and bit depth is accepted: greyscale becomes grey RGB, a missing alpha
/// becomes 255, palettes are expanded and 16-bit samples are reduced to 8 bits. No colour-space
/// conversion is done: the bytes are the file's stored values (sRGB for a colour image). Images
/// wider or taller than 8192 pixels, or needing more than 256 MiB to decode (the defaults of
/// [`ImportLimits`]), are refused. Empty, truncated or malformed input is an error, never a panic.
pub fn decode_image_rgba8(bytes: &[u8]) -> Result<AtlasImage, String> {
    let img = open_reader(bytes)?.decode().map_err(|e| format!("image decode: {e}"))?.to_rgba8();
    let (width, height) = (img.width(), img.height());
    if width == 0 || height == 0 {
        return Err(format!("image has no pixels ({width}x{height})"));
    }
    Ok(AtlasImage { width, height, rgba: img.into_raw() })
}

/// [`decode_image_rgba8`] of a file; the error names the path.
pub fn load_image_rgba8(path: &Path) -> Result<AtlasImage, String> {
    let bytes = read_file(path)?;
    decode_image_rgba8(&bytes).map_err(|e| format!("image '{}': {e}", path.display()))
}

/// Decode a greyscale PNG to `(width, height, samples)` with 16-bit samples, row 0 at the top: the
/// inverse of [`encode_png_gray16`], for height maps.
///
/// An 8-bit (or smaller) greyscale file is widened so that 255 becomes 65535. A grey file with an
/// alpha channel or a transparent grey (`tRNS`) is accepted and its alpha is dropped, since many
/// painting tools add one on export. A colour image is an error: a height map packed in a colour
/// file should be decoded with [`decode_image_rgba8`] and its channel picked by the caller. Same
/// size limits as [`decode_image_rgba8`].
pub fn decode_png_gray16(bytes: &[u8]) -> Result<(u32, u32, Vec<u16>), String> {
    let reader = open_reader(bytes)?;
    if reader.format() != Some(image::ImageFormat::Png) {
        return Err("height map is not a PNG".to_string());
    }
    let (width, height, samples) = match reader.decode().map_err(|e| format!("image decode: {e}"))? {
        image::DynamicImage::ImageLuma16(img) => (img.width(), img.height(), img.into_raw()),
        image::DynamicImage::ImageLuma8(img) => {
            (img.width(), img.height(), img.into_raw().into_iter().map(|v| u16::from(v) * 257).collect())
        }
        image::DynamicImage::ImageLumaA16(img) => {
            (img.width(), img.height(), img.into_raw().into_iter().step_by(2).collect())
        }
        image::DynamicImage::ImageLumaA8(img) => {
            (img.width(), img.height(), img.into_raw().into_iter().step_by(2).map(|v| u16::from(v) * 257).collect())
        }
        other => return Err(format!("height map must be greyscale, found {:?}", other.color())),
    };
    if width == 0 || height == 0 {
        return Err(format!("image has no pixels ({width}x{height})"));
    }
    Ok((width, height, samples))
}

impl AtlasImage {
    /// [`decode_image_rgba8`]: a PNG or JPEG in memory to RGBA8 at its own size.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        decode_image_rgba8(bytes)
    }

    /// [`load_image_rgba8`]: a PNG or JPEG file to RGBA8 at its own size.
    pub fn load(path: &Path) -> Result<Self, String> {
        load_image_rgba8(path)
    }
}

/// A height field that belongs to a [`PbrSet`]: `values` are `0..=1`, row-major, row 0 at the top.
/// What one unit means in metres is up to the source (the kit records it as `height_range_m`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeightMap {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
}

impl HeightMap {
    /// From 16-bit samples (`65535` = 1.0), as [`decode_png_gray16`] returns them.
    pub fn from_u16(width: u32, height: u32, samples: &[u16]) -> Self {
        Self { width, height, values: samples.iter().map(|&s| f32::from(s) / 65535.0).collect() }
    }

    /// 16-bit samples (values clamped to `0..=1`), ready for
    /// [`encode_png_gray16`].
    pub fn to_u16(&self) -> Vec<u16> {
        self.values.iter().map(|&h| (h.clamp(0.0, 1.0) * 65535.0).round() as u16).collect()
    }
}

/// The maps of one image-based material.
///
/// Conventions, the same as everywhere in the engine: `albedo` is sRGB; `normal`, `orm` and
/// `height` are linear. ORM packs occlusion in R, roughness in G, metallic in B, and its alpha
/// masks emission. Occlusion belongs in ORM only, never multiplied into the albedo (the renderer
/// applies it). Images are row 0 at the top. The maps may differ in size: each is fitted to the
/// texture pool on its own when the set becomes a [`MaterialOverride`].
///
/// `#[non_exhaustive]`: build one with [`PbrSet::new`] or a loader and set fields, so that later
/// maps do not break games.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PbrSet {
    /// Base colour, sRGB.
    pub albedo: AtlasImage,
    /// Tangent-space normal map (`None` = flat), in `normal_convention`.
    pub normal: Option<AtlasImage>,
    /// Occlusion (R), roughness (G), metallic (B), emission mask (A). `None` = uniform.
    pub orm: Option<AtlasImage>,
    /// Height field the normal map was made from, when the source has one. The renderer does not
    /// use it; it is carried for games that derive something from it (blending, placement).
    pub height: Option<HeightMap>,
    /// Which way the normal map's green channel points (default [`NormalConvention::DirectX`], the
    /// engine's own bakes; kit surfaces are [`NormalConvention::OpenGl`]).
    pub normal_convention: NormalConvention,
    /// `true` when the images are meant to be laid upright on cell surfaces
    /// ([`MaterialOverride::image_upright`]; default `false`, kit surfaces `true`).
    pub upright: bool,
}

/// File [`PbrSet::save_dir`] writes next to the maps to record what the pixels cannot: the normal
/// convention and the upright flag.
const SET_FILE: &str = "pbr_set.toml";

#[derive(serde::Serialize, serde::Deserialize)]
struct SetFile {
    #[serde(default)]
    normal_convention: Option<NormalConvention>,
    #[serde(default)]
    upright: Option<bool>,
}

impl PbrSet {
    /// `albedo` alone: no normal, ORM or height map, DirectX convention, not upright (the defaults
    /// of [`MaterialOverride::new`]).
    pub fn new(albedo: AtlasImage) -> Self {
        Self {
            albedo,
            normal: None,
            orm: None,
            height: None,
            normal_convention: NormalConvention::DirectX,
            upright: false,
        }
    }

    /// From encoded PNG or JPEG bytes (see [`decode_image_rgba8`]). Convention and layout keep the
    /// defaults of [`PbrSet::new`]; set them afterwards if the files say otherwise.
    pub fn from_encoded(albedo: &[u8], normal: Option<&[u8]>, orm: Option<&[u8]>) -> Result<Self, String> {
        let mut set = Self::new(decode_image_rgba8(albedo).map_err(|e| format!("albedo: {e}"))?);
        if let Some(bytes) = normal {
            set.normal = Some(decode_image_rgba8(bytes).map_err(|e| format!("normal: {e}"))?);
        }
        if let Some(bytes) = orm {
            set.orm = Some(decode_image_rgba8(bytes).map_err(|e| format!("orm: {e}"))?);
        }
        Ok(set)
    }

    /// Load a realism-kit surface folder: `albedo.png` (required) and `normal.png`, `orm.png`,
    /// `height.png` (each optional), as `manifold make realism-kit` writes under
    /// `surfaces/<name>/` and [`PbrSet::save_dir`] writes anywhere.
    ///
    /// A folder written by `save_dir` also holds `pbr_set.toml`, and the set gets the normal
    /// convention and upright flag recorded there, so a saved set reloads as it was. Without that
    /// file (a kit folder) the set is marked the way the kit writes its maps:
    /// [`NormalConvention::OpenGl`] and upright. A `pbr_set.toml` that does not parse is an error.
    pub fn load_dir(dir: &Path) -> Result<Self, String> {
        let mut set = Self::load_files(
            &dir.join("albedo.png"),
            Some(&dir.join("normal.png")),
            Some(&dir.join("orm.png")),
            Some(&dir.join("height.png")),
            false,
        )?;
        set.normal_convention = NormalConvention::OpenGl;
        set.upright = true;
        let side = dir.join(SET_FILE);
        if side.is_file() {
            let text = std::fs::read_to_string(&side).map_err(|e| format!("'{}': {e}", side.display()))?;
            let file: SetFile = toml::from_str(&text).map_err(|e| format!("'{}': {e}", side.display()))?;
            set.normal_convention = file.normal_convention.unwrap_or(set.normal_convention);
            set.upright = file.upright.unwrap_or(set.upright);
        }
        Ok(set)
    }

    /// Load the surface a `kit.toml` entry describes from the kit folder `kit_root`, taking the
    /// file paths, the normal convention and the upright flag from the entry. Every map the entry
    /// names must exist.
    pub fn load_kit_surface(kit_root: &Path, entry: &KitSurfaceEntry) -> Result<Self, String> {
        let height = entry.height.as_ref().map(|h| kit_root.join(h));
        let mut set = Self::load_files(
            &kit_root.join(&entry.albedo),
            Some(&kit_root.join(&entry.normal)),
            Some(&kit_root.join(&entry.orm)),
            height.as_deref(),
            true,
        )
        .map_err(|e| format!("kit surface '{}': {e}", entry.name))?;
        set.normal_convention = match entry.normal_convention.to_ascii_lowercase().as_str() {
            "opengl" | "gl" => NormalConvention::OpenGl,
            "directx" | "dx" => NormalConvention::DirectX,
            other => {
                return Err(format!("kit surface '{}': unknown normal_convention '{other}'", entry.name));
            }
        };
        set.upright = entry.upright;
        Ok(set)
    }

    /// Load `<slug>_albedo.png` (required) and `<slug>_normal.png` / `<slug>_orm.png` (each
    /// optional) from `dir`: the layout of `assets/textures/` and `assets/textures/custom/`.
    /// Convention and layout keep the defaults of [`PbrSet::new`] (DirectX, as the engine bakes).
    pub fn load_prefixed(dir: &Path, slug: &str) -> Result<Self, String> {
        Self::load_files(
            &dir.join(format!("{slug}_albedo.png")),
            Some(&dir.join(format!("{slug}_normal.png"))),
            Some(&dir.join(format!("{slug}_orm.png"))),
            None,
            false,
        )
    }

    fn load_files(
        albedo: &Path,
        normal: Option<&Path>,
        orm: Option<&Path>,
        height: Option<&Path>,
        all_required: bool,
    ) -> Result<Self, String> {
        fn pick(p: Option<&Path>, required: bool) -> Option<&Path> {
            p.filter(|p| required || p.is_file())
        }
        let wanted = |p| pick(p, all_required);
        let mut set = Self::new(load_image_rgba8(albedo)?);
        if let Some(p) = wanted(normal) {
            set.normal = Some(load_image_rgba8(p)?);
        }
        if let Some(p) = wanted(orm) {
            set.orm = Some(load_image_rgba8(p)?);
        }
        if let Some(p) = wanted(height) {
            let bytes = read_file(p)?;
            let (w, h, samples) = decode_png_gray16(&bytes).map_err(|e| format!("image '{}': {e}", p.display()))?;
            set.height = Some(HeightMap::from_u16(w, h, &samples));
        }
        Ok(set)
    }

    /// Check that every map has pixels and a buffer of the right length, and that height values
    /// are finite. A set from a loader always passes; use it on sets assembled by hand.
    pub fn check(&self) -> Result<(), String> {
        let image = |name: &str, img: &AtlasImage| -> Result<(), String> {
            let want = (img.width as usize).checked_mul(img.height as usize).and_then(|n| n.checked_mul(4));
            if img.width == 0 || img.height == 0 || want != Some(img.rgba.len()) {
                return Err(format!(
                    "{name} map is {}x{} but holds {} bytes (expected width * height * 4)",
                    img.width,
                    img.height,
                    img.rgba.len()
                ));
            }
            Ok(())
        };
        image("albedo", &self.albedo)?;
        if let Some(n) = &self.normal {
            image("normal", n)?;
        }
        if let Some(o) = &self.orm {
            image("orm", o)?;
        }
        if let Some(h) = &self.height {
            let want = (h.width as usize).checked_mul(h.height as usize);
            if h.width == 0 || h.height == 0 || want != Some(h.values.len()) {
                return Err(format!(
                    "height map is {}x{} but holds {} values (expected width * height)",
                    h.width,
                    h.height,
                    h.values.len()
                ));
            }
            if h.values.iter().any(|v| !v.is_finite()) {
                return Err("height map holds a non-finite value".to_string());
            }
        }
        Ok(())
    }

    /// Encode the set as PNG files named as [`PbrSet::load_dir`] reads them: `albedo.png`, then
    /// `normal.png`, `orm.png` and `height.png` (16-bit grey) for the maps that are present.
    pub fn encode_png(&self) -> Result<Vec<(&'static str, Vec<u8>)>, String> {
        self.check()?;
        let rgba = |img: &AtlasImage| encode_png_rgba8(img.width, img.height, &img.rgba);
        let mut files = vec![("albedo.png", rgba(&self.albedo)?)];
        if let Some(n) = &self.normal {
            files.push(("normal.png", rgba(n)?));
        }
        if let Some(o) = &self.orm {
            files.push(("orm.png", rgba(o)?));
        }
        if let Some(h) = &self.height {
            files.push(("height.png", encode_png_gray16(h.width, h.height, &h.to_u16())?));
        }
        Ok(files)
    }

    /// Write [`PbrSet::encode_png`]'s files into `dir` (created if missing), plus `pbr_set.toml`
    /// holding the normal convention (`"gl"` or `"dx"`) and the upright flag, which the pixels
    /// cannot record. [`PbrSet::load_dir`] reads all of it back, so a saved set reloads equal
    /// (height values rounded to 16 bits, as `height.png` stores them). Maps the set does not have
    /// are not written, and a stale `normal.png`, `orm.png` or `height.png` from an earlier save
    /// into the same folder is removed so that it is not loaded in their place.
    pub fn save_dir(&self, dir: &Path) -> Result<(), String> {
        let files = self.encode_png()?;
        let side =
            toml::to_string(&SetFile { normal_convention: Some(self.normal_convention), upright: Some(self.upright) })
                .map_err(|e| format!("{SET_FILE}: {e}"))?;
        std::fs::create_dir_all(dir).map_err(|e| format!("failed to create '{}': {e}", dir.display()))?;
        for (name, bytes) in files {
            let path = dir.join(name);
            std::fs::write(&path, bytes).map_err(|e| format!("failed to write '{}': {e}", path.display()))?;
        }
        for (name, present) in [
            ("normal.png", self.normal.is_some()),
            ("orm.png", self.orm.is_some()),
            ("height.png", self.height.is_some()),
        ] {
            let path = dir.join(name);
            if !present && path.is_file() {
                std::fs::remove_file(&path).map_err(|e| format!("failed to remove '{}': {e}", path.display()))?;
            }
        }
        let path = dir.join(SET_FILE);
        std::fs::write(&path, side).map_err(|e| format!("failed to write '{}': {e}", path.display()))?;
        Ok(())
    }

    /// A [`MaterialOverride`] with this set's albedo, normal and ORM maps, normal convention and
    /// upright flag. The height map is dropped (the renderer has no use for it). The remaining
    /// fields (`scale`, `world_uv`, `macro_strength`, emission) keep the defaults of
    /// [`MaterialOverride::new`] for the caller to set.
    pub fn into_override(self) -> MaterialOverride {
        let mut o = MaterialOverride::new(self.albedo);
        o.normal = self.normal;
        o.orm = self.orm;
        o.normal_convention = self.normal_convention;
        o.image_upright = self.upright;
        o
    }
}

impl From<PbrSet> for MaterialOverride {
    fn from(set: PbrSet) -> Self {
        set.into_override()
    }
}

/// The built-in baker's maps: DirectX normals, not upright, no height.
impl From<&PbrTextureMaps> for PbrSet {
    fn from(maps: &PbrTextureMaps) -> Self {
        let image = |rgba: &[u8]| AtlasImage { width: maps.size, height: maps.size, rgba: rgba.to_vec() };
        let mut set = Self::new(image(&maps.albedo_rgba));
        set.normal = Some(image(&maps.normal_rgba));
        set.orm = Some(image(&maps.orm_rgba));
        set
    }
}

/// A realism-kit surface: OpenGL normals, upright, height kept.
impl From<&SurfaceSet> for PbrSet {
    fn from(s: &SurfaceSet) -> Self {
        let image = |rgba: &[u8]| AtlasImage { width: s.size, height: s.size, rgba: rgba.to_vec() };
        let mut set = Self::new(image(&s.albedo));
        set.normal = Some(image(&s.normal));
        set.orm = Some(image(&s.orm));
        set.height = Some(HeightMap { width: s.size, height: s.size, values: s.height.clone() });
        set.normal_convention = NormalConvention::OpenGl;
        set.upright = true;
        set
    }
}
