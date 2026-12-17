//! On-disk cache of generated material overrides ([`OverrideCache`]).
//!
//! A game that paints its own ground, wall or water textures in code pays for the generator at
//! every start. With a cache the images are generated once, stored as raw RGBA8 under a key the
//! game derives from whatever determines them (generator name, parameters, seed, a version it
//! bumps when the generator changes), and read back on later starts:
//!
//! ```no_run
//! # use manifold_assets::{AssetRegistry, MaterialOverride, OverrideCache, AtlasImage};
//! # fn paint_moss(seed: u64, side: u32) -> AtlasImage { unimplemented!() }
//! # let mut assets = AssetRegistry::builtin_starter();
//! let cache = OverrideCache::new("cache/overrides");
//! let (seed, side) = (7u64, 1024u32);
//! let key = OverrideCache::key(&[b"moss v3", &seed.to_le_bytes(), &side.to_le_bytes()]);
//! let hit = assets
//!     .set_material_override_cached(130, &cache, key, || {
//!         MaterialOverride::new(paint_moss(seed, side)).with_world_uv(4.0)
//!     })
//!     .unwrap();
//! # let _ = hit;
//! ```
//!
//! The cache never decides what is stale: an entry is used whenever its key matches, so the key
//! must change when the output would. A file that is missing, truncated, corrupt or written by
//! another format version is ignored and rewritten. A folder that cannot be written (a read-only
//! install) only costs the bake. Files are raw, not PNG: three `1024x1024` maps are 12 MiB on
//! disk (48 MiB at `2048x2048`) and load in a few milliseconds, where decoding PNGs would cost
//! about as much as the generator the cache is there to skip. Keep the folder out of version
//! control.

use crate::atlas::AtlasImage;
use crate::starter::{AssetRegistry, MaterialOverride, NormalConvention};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"MFOC";
/// Bumped whenever the file layout or the set of stored [`MaterialOverride`] fields changes;
/// files of another version are ignored.
const FORMAT_VERSION: u32 = 2;
/// Largest side of a stored map (texels). The registry keeps at most `2048x2048` anyway; a larger
/// map is not stored (the bake still is used, and `set_material_override_cached` warns).
const MAX_SIDE: u32 = 4096;
/// Room for everything in a cache file but the texels (the header is under 100 bytes).
const MAX_HEADER_BYTES: u64 = 4096;
/// Largest cache file read: three maps of the largest side that `store` writes, and the header,
/// so every file `store` writes can be read back.
const MAX_FILE_BYTES: u64 = 3 * (MAX_SIDE as u64) * (MAX_SIDE as u64) * 4 + MAX_HEADER_BYTES;
const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// A folder of cached material overrides, one file per key (`<key as 16 hex digits>.mfo`).
/// Cheap to create and to clone; nothing is read or written until a method is called. Safe to use
/// from several threads at once (each write goes to its own temporary file and is renamed into
/// place).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverrideCache {
    dir: PathBuf,
}

impl OverrideCache {
    /// A cache in `dir` (created on the first write).
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// The cache folder of an assets folder: `<assets_dir>/.cache/overrides`.
    pub fn in_assets_dir(assets_dir: &Path) -> Self {
        Self::new(assets_dir.join(".cache").join("overrides"))
    }

    /// The folder the cache files live in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// A deterministic 64-bit key from `parts` (FNV-1a over each part's length and bytes, so
    /// `["ab", "c"]` and `["a", "bc"]` differ): the same on every run, machine and platform.
    /// Put in everything the generated images depend on: the generator's name, its parameters
    /// and seed (`to_le_bytes`), the image size, and a version you bump when its code changes.
    pub fn key(parts: &[&[u8]]) -> u64 {
        let mut h = FNV_OFFSET;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
            }
        };
        for part in parts {
            eat(&(part.len() as u64).to_le_bytes());
            eat(part);
        }
        h
    }

    /// The file an entry with `key` is stored in.
    pub fn path(&self, key: u64) -> PathBuf {
        self.dir.join(format!("{key:016x}.mfo"))
    }

    /// The override stored under `key`, exactly as it was given to [`OverrideCache::store`].
    /// `None` when there is no file, or it is truncated, corrupt, of another format version or
    /// stored under another key; never an error and never a panic.
    pub fn load(&self, key: u64) -> Option<MaterialOverride> {
        let path = self.path(key);
        let len = std::fs::metadata(&path).ok()?.len();
        if len > MAX_FILE_BYTES {
            return None;
        }
        decode(&std::fs::read(&path).ok()?, key)
    }

    /// Store `o` under `key`, replacing an earlier entry. The file appears complete or not at all
    /// (it is written beside its final name and renamed). Errors: the folder cannot be created or
    /// written, or an image whose `rgba` length is not `width * height * 4` or whose side is zero
    /// or above 4096. `o` is stored as it is: [`AssetRegistry::set_material_override_cached`]
    /// stores only overrides the registry accepted.
    pub fn store(&self, key: u64, o: &MaterialOverride) -> Result<(), String> {
        self.write_entry(key, &encode(key, o)?)
    }

    /// Write an encoded entry beside its final name and rename it into place.
    fn write_entry(&self, key: u64, bytes: &[u8]) -> Result<(), String> {
        std::fs::create_dir_all(&self.dir)
            .map_err(|e| format!("override cache: cannot create '{}': {e}", self.dir.display()))?;
        let path = self.path(key);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        let tmp = self.dir.join(format!("{key:016x}.{}.{nanos}.tmp", std::process::id()));
        let written = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, &path));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("override cache: cannot write '{}': {e}", path.display()));
        }
        Ok(())
    }

    /// The override stored under `key`, or else the result of `bake`, stored for next time.
    /// Returns the override and `true` when it came from the cache (`bake` did not run). A store
    /// that fails is reported in the third value and otherwise ignored: the bake is still
    /// returned. The bake is stored without being checked against a registry; to cache only
    /// overrides a registry accepts, use [`AssetRegistry::set_material_override_cached`].
    pub fn get_or_bake(
        &self,
        key: u64,
        bake: impl FnOnce() -> MaterialOverride,
    ) -> (MaterialOverride, bool, Option<String>) {
        if let Some(o) = self.load(key) {
            return (o, true, None);
        }
        let o = bake();
        let problem = self.store(key, &o).err();
        (o, false, problem)
    }

    /// Delete every cache file (`*.mfo` and leftover `*.tmp`) in the folder and return how many
    /// were removed; other files are left alone. A folder that does not exist is `Ok(0)`.
    pub fn clear(&self) -> std::io::Result<usize> {
        let entries = match std::fs::read_dir(&self.dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(e),
        };
        let mut removed = 0;
        for entry in entries {
            let path = entry?.path();
            let ours = path.extension().is_some_and(|x| x == "mfo" || x == "tmp");
            if ours && path.is_file() {
                std::fs::remove_file(&path)?;
                removed += 1;
            }
        }
        Ok(removed)
    }
}

impl AssetRegistry {
    /// [`AssetRegistry::set_material_override`] with the override taken from `cache` under `key`
    /// when it is there, and otherwise from `bake`, whose result is stored for the next run.
    /// `Ok(true)` = cache hit (`bake` did not run), `Ok(false)` = baked. A bake is stored only
    /// after `set_material_override` accepted it, so an override the registry refuses (a bad
    /// scale, a non-finite colour) is never cached and the next start bakes again. A cache folder
    /// that cannot be written, or a map whose side is above 4096 (the registry keeps at most
    /// 2048), adds a warning to [`AssetRegistry::warnings`] and is otherwise ignored. Errors are
    /// those of `set_material_override`.
    pub fn set_material_override_cached(
        &mut self,
        slot: u8,
        cache: &OverrideCache,
        key: u64,
        bake: impl FnOnce() -> MaterialOverride,
    ) -> Result<bool, String> {
        if let Some(o) = cache.load(key) {
            self.set_material_override(slot, o)?;
            return Ok(true);
        }
        let o = bake();
        // Encoded before the registry takes the override, written only once it accepted it.
        let entry = encode(key, &o);
        self.set_material_override(slot, o)?;
        if let Err(msg) = entry.and_then(|bytes| cache.write_entry(key, &bytes)) {
            self.warnings.push(msg);
        }
        Ok(false)
    }
}

/// Checksum of a cache file's body: FNV-1a over 8-byte little-endian words (the tail byte by
/// byte), which is several times faster than the byte-wise form on 12 to 48 MiB of texels.
fn checksum(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    let (words, tail) = bytes.as_chunks::<8>();
    for w in words {
        h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(FNV_PRIME).rotate_left(23);
    }
    for &b in tail {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    h ^ bytes.len() as u64
}

fn image_len(img: &AtlasImage) -> Result<usize, String> {
    if img.width == 0 || img.height == 0 || img.width > MAX_SIDE || img.height > MAX_SIDE {
        return Err(format!(
            "override cache: image size {}x{} is not in 1..={MAX_SIDE} per side, so it is not cached",
            img.width, img.height
        ));
    }
    let want = img.width as usize * img.height as usize * 4;
    if img.rgba.len() != want {
        return Err(format!(
            "override cache: image {}x{} has {} bytes, expected {want}",
            img.width,
            img.height,
            img.rgba.len()
        ));
    }
    Ok(want)
}

fn encode(key: u64, o: &MaterialOverride) -> Result<Vec<u8>, String> {
    // Every field by name: a field added to `MaterialOverride` does not compile until it is
    // stored here (and `FORMAT_VERSION` is bumped).
    let MaterialOverride {
        albedo,
        normal,
        orm,
        emissive,
        emissive_strength,
        scale,
        normal_convention,
        image_upright,
        world_uv,
        macro_strength,
        anti_tiling,
        scroll,
        macro_hue,
        triplanar,
    } = o;
    let maps = [Some(albedo), normal.as_ref(), orm.as_ref()];
    let mut payload = 0usize;
    for img in maps.into_iter().flatten() {
        payload += image_len(img)?;
    }
    let mut out = Vec::with_capacity(payload + 128);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&key.to_le_bytes());
    for v in emissive.iter().chain([
        emissive_strength,
        scale,
        macro_strength,
        anti_tiling,
        &scroll[0],
        &scroll[1],
        macro_hue,
    ]) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.push(u8::from(*normal_convention == NormalConvention::OpenGl));
    out.push(u8::from(*image_upright));
    out.push(u8::from(*world_uv));
    out.push(u8::from(*triplanar));
    for img in maps {
        match img {
            Some(img) => {
                out.push(1);
                out.extend_from_slice(&img.width.to_le_bytes());
                out.extend_from_slice(&img.height.to_le_bytes());
                out.extend_from_slice(&img.rgba);
            }
            None => out.push(0),
        }
    }
    let sum = checksum(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    Ok(out)
}

/// Sequential reader over a cache file's body; every read is bounds-checked.
struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.bytes.len() < n {
            return None;
        }
        let (head, tail) = self.bytes.split_at(n);
        self.bytes = tail;
        Some(head)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Option<u64> {
        self.take(8).map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn f32(&mut self) -> Option<f32> {
        self.u32().map(f32::from_bits)
    }

    fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    /// One optional map: its presence flag, size and texels. The size is checked against the
    /// bytes actually left before anything is copied, so a forged header cannot ask for memory.
    fn image(&mut self) -> Option<Option<AtlasImage>> {
        if !self.flag()? {
            return Some(None);
        }
        let (width, height) = (self.u32()?, self.u32()?);
        if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
            return None;
        }
        let len = u64::from(width) * u64::from(height) * 4;
        if len > self.bytes.len() as u64 {
            return None;
        }
        let rgba = self.take(len as usize)?.to_vec();
        Some(Some(AtlasImage { width, height, rgba }))
    }
}

fn decode(file: &[u8], key: u64) -> Option<MaterialOverride> {
    let body_len = file.len().checked_sub(8)?;
    let (body, sum) = file.split_at(body_len);
    let mut r = Reader { bytes: body };
    if r.take(4)? != MAGIC || r.u32()? != FORMAT_VERSION || r.u64()? != key {
        return None;
    }
    if u64::from_le_bytes([sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], sum[6], sum[7]]) != checksum(body) {
        return None;
    }
    let emissive = [r.f32()?, r.f32()?, r.f32()?];
    let (emissive_strength, scale, macro_strength, anti_tiling) = (r.f32()?, r.f32()?, r.f32()?, r.f32()?);
    let scroll = [r.f32()?, r.f32()?];
    let macro_hue = r.f32()?;
    let normal_convention = if r.flag()? { NormalConvention::OpenGl } else { NormalConvention::DirectX };
    let (image_upright, world_uv, triplanar) = (r.flag()?, r.flag()?, r.flag()?);
    let albedo = r.image()??;
    let (normal, orm) = (r.image()?, r.image()?);
    if !r.bytes.is_empty() {
        return None;
    }
    Some(MaterialOverride {
        albedo,
        normal,
        orm,
        emissive,
        emissive_strength,
        scale,
        normal_convention,
        image_upright,
        world_uv,
        macro_strength,
        anti_tiling,
        scroll,
        macro_hue,
        triplanar,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A well-formed file (valid checksum) of `MaterialOverride::new`'s scalars that ends right
    /// after the albedo's size, which declares `width x height` texels with none behind it.
    fn forged(key: u64, width: u32, height: u32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(MAGIC);
        body.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        body.extend_from_slice(&key.to_le_bytes());
        // emissive rgb, emissive_strength, scale, macro_strength, anti_tiling, scroll, macro_hue
        for v in [0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
            body.extend_from_slice(&v.to_le_bytes());
        }
        // normal_convention, image_upright, world_uv, triplanar, then the albedo's presence flag
        body.extend_from_slice(&[0, 0, 0, 0, 1]);
        body.extend_from_slice(&width.to_le_bytes());
        body.extend_from_slice(&height.to_le_bytes());
        let sum = checksum(&body);
        body.extend_from_slice(&sum.to_le_bytes());
        body
    }

    /// A header whose checksum is right still cannot make `decode` allocate for texels the file
    /// does not hold: sides above the cap and sizes beyond the bytes left are both refused (#133).
    #[test]
    fn a_forged_size_with_a_valid_checksum_is_refused_before_allocating() {
        let key = 0x1234_5678_9ABC_DEF0;
        assert!(decode(&forged(key, 100_000, 100_000), key).is_none(), "side above MAX_SIDE");
        assert!(decode(&forged(key, MAX_SIDE, MAX_SIDE), key).is_none(), "256 MiB declared, none present");
        assert!(decode(&forged(key, 0, 4), key).is_none(), "zero side");

        // The same layout with the texels present is a valid entry, so the refusals above are
        // the size checks and not a malformed header.
        let o = MaterialOverride::new(AtlasImage { width: 2, height: 1, rgba: vec![7; 8] });
        let good = encode(key, &o).unwrap();
        assert_eq!(decode(&good, key), Some(o));
        let header = forged(key, 2, 1);
        assert_eq!(&good[..header.len() - 8], &header[..header.len() - 8]);
    }

    /// Every file `store` can write is small enough for `load` to read: three maps of the largest
    /// side plus the header fit under the read limit, and one texel wider is refused by `store`
    /// instead of being written on every start and never read back (#133).
    #[test]
    fn the_largest_storable_entry_is_readable() {
        let px = |side: u32| AtlasImage { width: side, height: 1, rgba: vec![9; side as usize * 4] };
        let o = MaterialOverride::new(px(1)).with_normal(px(1)).with_orm(px(1));
        let header = encode(1, &o).unwrap().len() as u64 - 3 * 4;
        assert!(header <= MAX_HEADER_BYTES, "header {header} bytes");
        let largest = 3 * u64::from(MAX_SIDE) * u64::from(MAX_SIDE) * 4 + header;
        assert!(largest <= MAX_FILE_BYTES, "a full-size entry of {largest} bytes would never load");

        assert!(encode(1, &MaterialOverride::new(px(MAX_SIDE))).is_ok());
        let err = encode(1, &MaterialOverride::new(px(MAX_SIDE + 1))).unwrap_err();
        assert!(err.contains("not cached"), "{err}");
        let tall = AtlasImage { width: 1, height: MAX_SIDE + 1, rgba: vec![9; (MAX_SIDE as usize + 1) * 4] };
        assert!(encode(1, &MaterialOverride::new(px(4)).with_orm(tall)).is_err());
    }
}
