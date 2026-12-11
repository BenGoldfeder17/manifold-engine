//! Hi-Res Procedural RGBA8 Atlases: 32 Wall Decors (`512x1024`), 28 Floor Decals (`512x896`),
//! 18 Multi-Facing Animated Billboard Sprite kinds, Bitmap Font, and HUD Drawer (tile counts include the empty `NONE` id 0).
//! Sprite kinds and decals added from data ([`CustomSpriteKind`], [`CustomDecal`]) are appended
//! after the built-in ones by [`sprite_atlas_with`] and [`decal_atlas_with`].

use manifold_core::consts::{decal, decor};
use manifold_core::view::{GameStatus, HudState, PostProfile, sprite_kind};
use serde::{Deserialize, Serialize};
use std::io::Write;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtlasImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl AtlasImage {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgba: vec![0u8; (width * height * 4) as usize],
        }
    }

    pub fn set_px(&mut self, x: i32, y: i32, c: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let idx = ((y as u32 * self.width + x as u32) * 4) as usize;
        self.rgba[idx..idx + 4].copy_from_slice(&c);
    }

    pub fn fill_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 4]) {
        for y in y0.max(0)..(y0 + h).min(self.height as i32) {
            for x in x0.max(0)..(x0 + w).min(self.width as i32) {
                self.set_px(x, y, c);
            }
        }
    }

    pub fn encode_png(&self) -> Result<Vec<u8>, String> {
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, self.width, self.height);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc
                .write_header()
                .map_err(|e| format!("PNG header error: {e}"))?;
            writer
                .write_image_data(&self.rgba)
                .map_err(|e| format!("PNG write error: {e}"))?;
            writer.finish().map_err(|e| format!("PNG finish error: {e}"))?;
        }
        buf.flush().ok();
        Ok(buf)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtlasRect {
    pub uv: [f32; 4],
    pub placement: [f32; 4],
}

pub const DECOR_TILE: u32 = 128;
pub const DECOR_COLS: u32 = 4;
pub const DECOR_ROWS: u32 = 8;

/// Build the `512 x 1024` RGBA8 wall signage & architectural decoration atlas (all 32 `decor::*` IDs).
pub fn decor_atlas() -> (AtlasImage, Vec<AtlasRect>) {
    let w = DECOR_COLS * DECOR_TILE;
    let h = DECOR_ROWS * DECOR_TILE;
    let mut img = AtlasImage::new(w, h);
    let mut rects = Vec::with_capacity(decor::COUNT as usize);

    for id in 0..decor::COUNT {
        let col = (id as u32) % DECOR_COLS;
        let row = (id as u32) / DECOR_COLS;
        let ox = (col * DECOR_TILE) as i32;
        let oy = (row * DECOR_TILE) as i32;
        let uv = [
            (col * DECOR_TILE) as f32 / w as f32,
            (row * DECOR_TILE) as f32 / h as f32,
            ((col + 1) * DECOR_TILE) as f32 / w as f32,
            ((row + 1) * DECOR_TILE) as f32 / h as f32,
        ];

        let placement = match id {
            decor::NONE => [0.45, 0.55, 0.5, 0.6],
            decor::EXIT_SIGN => {
                img.fill_rect(ox + 12, oy + 36, 104, 56, [22, 85, 42, 255]);
                img.fill_rect(ox + 18, oy + 42, 92, 44, [35, 215, 95, 255]);
                draw_text(&mut img, ox + 32, oy + 56, "EXIT", 2, [245, 255, 248, 255]);
                [0.34, 0.66, 1.08, 1.24]
            }
            decor::ARROW_LEFT => {
                img.fill_rect(ox + 16, oy + 40, 96, 48, [235, 235, 230, 245]);
                draw_text(&mut img, ox + 32, oy + 56, "<--", 2, [30, 35, 42, 255]);
                [0.35, 0.65, 0.72, 0.90]
            }
            decor::ARROW_RIGHT => {
                img.fill_rect(ox + 16, oy + 40, 96, 48, [235, 235, 230, 245]);
                draw_text(&mut img, ox + 32, oy + 56, "-->", 2, [30, 35, 42, 255]);
                [0.35, 0.65, 0.72, 0.90]
            }
            decor::ROOM_PLAQUE => {
                img.fill_rect(ox + 18, oy + 40, 92, 48, [38, 46, 58, 255]);
                img.fill_rect(ox + 22, oy + 44, 84, 4, [60, 200, 245, 255]);
                draw_text(&mut img, ox + 30, oy + 58, "A-04", 2, [230, 238, 248, 255]);
                [0.38, 0.62, 0.76, 0.90]
            }
            decor::HAZARD_PLACARD => {
                img.fill_rect(ox + 18, oy + 28, 92, 72, [238, 180, 24, 255]);
                img.fill_rect(ox + 24, oy + 34, 80, 60, [24, 24, 28, 255]);
                draw_text(&mut img, ox + 32, oy + 56, "WARN", 2, [245, 190, 30, 255]);
                [0.38, 0.62, 0.68, 0.92]
            }
            decor::SCRAWL => {
                draw_text(&mut img, ox + 12, oy + 44, "TURN", 2, [45, 38, 32, 210]);
                draw_text(&mut img, ox + 18, oy + 68, "BACK", 2, [45, 38, 32, 210]);
                [0.30, 0.70, 0.65, 0.98]
            }
            decor::OUTLET => {
                img.fill_rect(ox + 44, oy + 36, 40, 56, [225, 224, 218, 255]);
                img.fill_rect(ox + 56, oy + 46, 4, 12, [35, 35, 38, 255]);
                img.fill_rect(ox + 68, oy + 46, 4, 12, [35, 35, 38, 255]);
                img.fill_rect(ox + 56, oy + 68, 4, 12, [35, 35, 38, 255]);
                img.fill_rect(ox + 68, oy + 68, 4, 12, [35, 35, 38, 255]);
                [0.44, 0.56, 0.14, 0.28]
            }
            decor::NOTICE => {
                img.fill_rect(ox + 20, oy + 22, 88, 84, [238, 234, 218, 245]);
                img.fill_rect(ox + 28, oy + 34, 72, 6, [50, 65, 95, 255]);
                for ry in (48..92).step_by(10) {
                    img.fill_rect(ox + 28, oy + ry, 68, 4, [90, 92, 98, 220]);
                }
                [0.36, 0.64, 0.66, 0.98]
            }
            decor::VENT_GRILLE => {
                img.fill_rect(ox + 18, oy + 30, 92, 68, [80, 86, 94, 255]);
                for sy in (38..90).step_by(9) {
                    img.fill_rect(ox + 26, oy + sy, 76, 4, [28, 30, 35, 255]);
                }
                [0.35, 0.65, 0.16, 0.36]
            }
            decor::MIRROR_FRAME => {
                img.fill_rect(ox + 12, oy + 12, 104, 104, [185, 155, 78, 255]);
                img.fill_rect(ox + 22, oy + 22, 84, 84, [195, 215, 230, 180]);
                [0.30, 0.70, 0.50, 1.05]
            }
            decor::FIRE_ALARM => {
                img.fill_rect(ox + 36, oy + 28, 56, 72, [215, 28, 24, 255]);
                img.fill_rect(ox + 44, oy + 36, 40, 26, [255, 245, 235, 255]);
                draw_text(&mut img, ox + 46, oy + 72, "FIRE", 1, [255, 255, 255, 255]);
                [0.42, 0.58, 0.78, 0.98]
            }
            decor::SECURITY_POSTER => {
                img.fill_rect(ox + 20, oy + 16, 88, 96, [26, 48, 82, 255]);
                img.fill_rect(ox + 26, oy + 22, 76, 24, [235, 185, 40, 255]);
                draw_text(&mut img, ox + 34, oy + 28, "SAFE", 2, [20, 28, 42, 255]);
                draw_disc(&mut img, ox + 64, oy + 74, 18, [85, 195, 245, 255]);
                [0.34, 0.66, 0.62, 1.02]
            }
            decor::BIOHAZARD_SIGN => {
                img.fill_rect(ox + 18, oy + 18, 92, 92, [245, 145, 20, 255]);
                draw_ring(&mut img, ox + 64, oy + 56, 16, 22, [20, 20, 22, 255]);
                draw_text(&mut img, ox + 40, oy + 88, "BIO", 2, [20, 20, 22, 255]);
                [0.36, 0.64, 0.68, 0.98]
            }
            decor::CONTROL_PANEL => {
                img.fill_rect(ox + 16, oy + 16, 96, 96, [52, 58, 66, 255]);
                img.fill_rect(ox + 24, oy + 24, 80, 32, [18, 38, 48, 255]);
                draw_disc(&mut img, ox + 38, oy + 76, 8, [40, 230, 95, 255]);
                draw_disc(&mut img, ox + 64, oy + 76, 8, [240, 190, 35, 255]);
                draw_disc(&mut img, ox + 90, oy + 76, 8, [235, 45, 40, 255]);
                [0.32, 0.68, 0.60, 0.98]
            }
            decor::PIPE_CONDUIT => {
                img.fill_rect(ox + 52, oy, 24, 128, [130, 136, 145, 255]);
                img.fill_rect(ox + 46, oy + 24, 36, 10, [85, 90, 98, 255]);
                img.fill_rect(ox + 46, oy + 92, 36, 10, [85, 90, 98, 255]);
                [0.40, 0.60, 0.0, 1.38]
            }
            decor::NPC_BULLETIN => {
                img.fill_rect(ox + 10, oy + 18, 108, 92, [96, 62, 36, 255]);
                img.fill_rect(ox + 18, oy + 26, 92, 76, [168, 128, 78, 255]);
                img.fill_rect(ox + 24, oy + 34, 34, 28, [242, 238, 218, 255]);
                img.fill_rect(ox + 66, oy + 32, 36, 32, [225, 240, 250, 255]);
                img.fill_rect(ox + 34, oy + 68, 56, 26, [250, 224, 150, 255]);
                draw_text(&mut img, ox + 30, oy + 76, "QUEST", 1, [35, 28, 22, 255]);
                [0.24, 0.76, 0.58, 1.04]
            }
            decor::SECTOR_MAP => {
                img.fill_rect(ox + 12, oy + 20, 104, 88, [16, 24, 36, 255]);
                img.fill_rect(ox + 18, oy + 26, 92, 76, [22, 46, 68, 255]);
                img.fill_rect(ox + 26, oy + 42, 24, 24, [52, 198, 245, 220]);
                img.fill_rect(ox + 50, oy + 50, 22, 8, [52, 198, 245, 220]);
                img.fill_rect(ox + 72, oy + 38, 28, 32, [92, 235, 165, 220]);
                draw_text(&mut img, ox + 26, oy + 82, "SECTOR", 1, [220, 242, 255, 255]);
                [0.24, 0.76, 0.56, 1.02]
            }
            decor::NEON_SIGN => {
                img.fill_rect(ox + 10, oy + 34, 108, 60, [20, 12, 32, 255]);
                img.fill_rect(ox + 14, oy + 38, 100, 4, [245, 58, 185, 255]);
                img.fill_rect(ox + 14, oy + 86, 100, 4, [45, 225, 255, 255]);
                draw_text(&mut img, ox + 22, oy + 56, "OPEN", 2, [255, 90, 210, 255]);
                [0.26, 0.74, 0.88, 1.18]
            }
            decor::WANTED_POSTER => {
                img.fill_rect(ox + 22, oy + 14, 84, 100, [232, 214, 178, 255]);
                draw_text(&mut img, ox + 28, oy + 24, "ALERT", 1, [160, 32, 24, 255]);
                draw_disc(&mut img, ox + 64, oy + 58, 16, [52, 46, 42, 255]);
                img.fill_rect(ox + 44, oy + 78, 40, 24, [52, 46, 42, 255]);
                [0.34, 0.66, 0.60, 1.04]
            }
            decor::MEDBAY_CROSS => {
                img.fill_rect(ox + 18, oy + 18, 92, 92, [235, 242, 248, 255]);
                img.fill_rect(ox + 52, oy + 28, 24, 72, [225, 36, 42, 255]);
                img.fill_rect(ox + 28, oy + 52, 72, 24, [225, 36, 42, 255]);
                [0.36, 0.64, 0.68, 1.00]
            }
            decor::CLOCK_FACE => {
                draw_disc(&mut img, ox + 64, oy + 64, 46, [44, 48, 56, 255]);
                draw_disc(&mut img, ox + 64, oy + 64, 38, [242, 240, 232, 255]);
                img.fill_rect(ox + 62, oy + 36, 4, 30, [24, 28, 36, 255]);
                img.fill_rect(ox + 62, oy + 62, 24, 4, [195, 42, 36, 255]);
                [0.36, 0.64, 0.88, 1.18]
            }
            decor::ARCANE_BANNER => {
                img.fill_rect(ox + 26, oy + 10, 76, 108, [88, 22, 42, 255]);
                img.fill_rect(ox + 30, oy + 14, 68, 100, [132, 28, 52, 255]);
                draw_ring(&mut img, ox + 64, oy + 56, 16, 22, [240, 196, 68, 255]);
                img.fill_rect(ox + 61, oy + 32, 6, 48, [240, 196, 68, 255]);
                [0.34, 0.66, 0.44, 1.18]
            }
            decor::CAMERA_MOUNT => {
                img.fill_rect(ox + 44, oy + 44, 40, 22, [42, 46, 54, 255]);
                img.fill_rect(ox + 78, oy + 48, 14, 14, [22, 24, 30, 255]);
                draw_disc(&mut img, ox + 85, oy + 55, 4, [235, 40, 35, 255]);
                [0.40, 0.60, 1.06, 1.24]
            }
            decor::RADIATION_SIGN => {
                img.fill_rect(ox + 16, oy + 16, 96, 96, [242, 198, 22, 255]);
                draw_ring(&mut img, ox + 64, oy + 54, 14, 26, [20, 20, 24, 255]);
                draw_disc(&mut img, ox + 64, oy + 54, 8, [242, 198, 22, 255]);
                draw_text(&mut img, ox + 36, oy + 90, "RAD", 2, [20, 20, 24, 255]);
                [0.36, 0.64, 0.66, 0.98]
            }
            decor::LAB_CHART => {
                img.fill_rect(ox + 12, oy + 18, 104, 92, [236, 242, 248, 255]);
                img.fill_rect(ox + 18, oy + 24, 92, 18, [24, 68, 118, 255]);
                img.fill_rect(ox + 26, oy + 76, 14, 22, [40, 168, 232, 255]);
                img.fill_rect(ox + 48, oy + 56, 14, 42, [60, 205, 138, 255]);
                img.fill_rect(ox + 70, oy + 48, 14, 50, [242, 174, 38, 255]);
                img.fill_rect(ox + 92, oy + 64, 14, 34, [224, 72, 86, 255]);
                [0.26, 0.74, 0.60, 1.04]
            }
            decor::GRAFFITI_TAG => {
                draw_text(&mut img, ox + 14, oy + 42, "ZERO", 2, [50, 225, 255, 225]);
                draw_text(&mut img, ox + 22, oy + 68, "GRAV", 2, [248, 72, 196, 225]);
                [0.24, 0.76, 0.56, 0.98]
            }
            decor::ELEVATOR_SIGN => {
                img.fill_rect(ox + 22, oy + 24, 84, 80, [34, 40, 48, 255]);
                draw_text(&mut img, ox + 36, oy + 38, "LIFT", 2, [238, 242, 248, 255]);
                draw_disc(&mut img, ox + 48, oy + 78, 9, [48, 226, 128, 255]);
                draw_disc(&mut img, ox + 80, oy + 78, 9, [242, 182, 42, 255]);
                [0.36, 0.64, 0.72, 1.00]
            }
            decor::TAPESTRY_RED => {
                img.fill_rect(ox + 18, oy + 8, 92, 112, [138, 22, 32, 255]);
                img.fill_rect(ox + 24, oy + 14, 80, 100, [168, 28, 38, 255]);
                draw_ring(&mut img, ox + 64, oy + 58, 18, 24, [242, 198, 74, 255]);
                [0.26, 0.74, 0.36, 1.22]
            }
            decor::STAINED_ROSE => {
                draw_disc(&mut img, ox + 64, oy + 64, 52, [30, 32, 40, 255]);
                draw_disc(&mut img, ox + 64, oy + 64, 46, [44, 102, 225, 245]);
                draw_ring(&mut img, ox + 64, oy + 64, 22, 34, [242, 74, 126, 245]);
                draw_disc(&mut img, ox + 64, oy + 64, 16, [252, 212, 86, 255]);
                [0.24, 0.76, 0.56, 1.22]
            }
            decor::CIRCUIT_PANEL => {
                img.fill_rect(ox + 16, oy + 16, 96, 96, [26, 54, 42, 255]);
                for k in (28..100).step_by(14) {
                    img.fill_rect(ox + 24, oy + k, 80, 4, [224, 186, 62, 255]);
                    img.fill_rect(ox + k, oy + 24, 4, 80, [48, 220, 178, 255]);
                }
                [0.32, 0.68, 0.56, 0.98]
            }
            _ => {
                // AIRLOCK_STATUS
                img.fill_rect(ox + 12, oy + 32, 104, 64, [22, 28, 36, 255]);
                img.fill_rect(ox + 18, oy + 38, 92, 52, [18, 86, 122, 255]);
                draw_text(&mut img, ox + 24, oy + 56, "SEAL", 2, [120, 242, 255, 255]);
                [0.30, 0.70, 0.88, 1.16]
            }
        };
        rects.push(AtlasRect { uv, placement });
    }
    (img, rects)
}

pub const DECAL_TILE: u32 = 128;
pub const DECAL_COLS: u32 = 4;
/// Rows of the built-in decal atlas (custom decals add rows below).
pub const DECAL_ROWS: u32 = 7;

/// How a decal is shaded, per entry of the decal table (built-in or added from data).
/// In a decal's `<name>.toml`: `emissive = 2.0`, `wet = true`, `wet_tint = 0.55`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DecalLook {
    /// Glow strength of the decal's own colour (`0` = none; the built-in glowing decals use 2).
    pub emissive: f32,
    /// Mirror-like wet patch: the surface becomes smooth and glossy where the decal is opaque
    /// (the built-in puddle, oil slick and ice patch).
    pub wet: bool,
    /// For a wet decal, how much of its own colour shows (`0` = clear water, the built-in
    /// puddle; `0.55` = oil or ice).
    pub wet_tint: f32,
}

impl Default for DecalLook {
    fn default() -> Self {
        Self { emissive: 0.0, wet: false, wet_tint: 0.55 }
    }
}

impl DecalLook {
    /// This look as the shaders may use it: an error when `emissive` or `wet_tint` is not a
    /// finite number, otherwise `emissive` raised to at least 0 and `wet_tint` clamped to `0..1`.
    pub fn checked(self) -> Result<DecalLook, String> {
        if !self.emissive.is_finite() || !self.wet_tint.is_finite() {
            return Err(format!("emissive and wet_tint must be finite numbers (emissive = {}, wet_tint = {})", self.emissive, self.wet_tint));
        }
        Ok(DecalLook { emissive: self.emissive.max(0.0), wet_tint: self.wet_tint.clamp(0.0, 1.0), ..self })
    }
}

/// The look of built-in decal `id` (the values the shaders used to hard-code).
pub fn builtin_decal_look(id: u8) -> DecalLook {
    match id {
        decal::PUDDLE => DecalLook { wet: true, wet_tint: 0.0, ..DecalLook::default() },
        decal::OIL_SLICK | decal::ICE_PATCH => DecalLook { wet: true, ..DecalLook::default() },
        decal::RUNE_CIRCLE
        | decal::SUMMON_SIGIL
        | decal::ENERGY_SCORCH
        | decal::ACID_POOL
        | decal::JUMP_CHEVRON
        | decal::MAGIC_ARRAY => DecalLook { emissive: 2.0, ..DecalLook::default() },
        _ => DecalLook::default(),
    }
}

/// A decal added from data: a `DECAL_TILE x DECAL_TILE` RGBA8 image (see
/// [`decal_tile_from_image`]) and its look.
#[derive(Clone, Debug, PartialEq)]
pub struct CustomDecal {
    pub name: String,
    pub image: AtlasImage,
    pub look: DecalLook,
}

/// The decal atlas with its table: entry `id` has `rects[id]` (atlas UV rect and the floor
/// placement used by `Cell::decal`) and `looks[id]`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecalAtlas {
    pub image: AtlasImage,
    pub rects: Vec<AtlasRect>,
    pub looks: Vec<DecalLook>,
}

/// A decal image made ready for the atlas: any square RGBA8 image, resized to
/// `DECAL_TILE x DECAL_TILE`. Anything else is an error naming the problem.
pub fn decal_tile_from_image(img: &AtlasImage) -> Result<AtlasImage, String> {
    check_rgba(img)?;
    if img.width != img.height {
        return Err(format!("a decal image must be square, this one is {}x{}", img.width, img.height));
    }
    Ok(resize_rgba(img, DECAL_TILE, DECAL_TILE))
}

/// Build the `512 x 896` RGBA8 floor decal atlas (all 28 `decal::*` IDs).
pub fn decal_atlas() -> (AtlasImage, Vec<AtlasRect>) {
    let atlas = decal_atlas_with(&[]);
    (atlas.image, atlas.rects)
}

/// Build the decal atlas: the 28 built-in decals exactly as [`decal_atlas`] draws them, then
/// `custom` (ids `decal::COUNT..`) in the following tiles, 4 per row (`512 x 128*rows`; at most
/// `decal::MAX_KINDS` entries in all, which is 64 rows). Extra entries past that are left out.
pub fn decal_atlas_with(custom: &[CustomDecal]) -> DecalAtlas {
    let custom = &custom[..custom.len().min(decal::MAX_KINDS - decal::COUNT as usize)];
    let total = decal::COUNT as u32 + custom.len() as u32;
    let w = DECAL_COLS * DECAL_TILE;
    let h = total.div_ceil(DECAL_COLS).max(DECAL_ROWS) * DECAL_TILE;
    let mut img = AtlasImage::new(w, h);
    let mut rects = Vec::with_capacity(total as usize);

    for id in 0..decal::COUNT {
        let col = (id as u32) % DECAL_COLS;
        let row = (id as u32) / DECAL_COLS;
        let ox = (col * DECAL_TILE) as i32;
        let oy = (row * DECAL_TILE) as i32;
        let uv = [
            (col * DECAL_TILE) as f32 / w as f32,
            (row * DECAL_TILE) as f32 / h as f32,
            ((col + 1) * DECAL_TILE) as f32 / w as f32,
            ((row + 1) * DECAL_TILE) as f32 / h as f32,
        ];

        match id {
            decal::NONE => {}
            decal::MARKER => {
                draw_ring(&mut img, ox + 64, oy + 64, 32, 42, [245, 240, 212, 235]);
                draw_text(&mut img, ox + 54, oy + 52, "X", 3, [250, 245, 218, 245]);
            }
            decal::STAIN => {
                draw_disc(&mut img, ox + 60, oy + 66, 44, [42, 34, 22, 160]);
                draw_disc(&mut img, ox + 78, oy + 52, 26, [34, 28, 18, 135]);
            }
            decal::PUDDLE => {
                draw_disc(&mut img, ox + 64, oy + 64, 48, [150, 180, 205, 225]);
                draw_disc(&mut img, ox + 46, oy + 76, 28, [150, 180, 205, 210]);
            }
            decal::HAZARD_BOX => {
                img.fill_rect(ox + 12, oy + 12, 104, 104, [240, 180, 22, 230]);
                img.fill_rect(ox + 24, oy + 24, 80, 80, [0, 0, 0, 0]);
            }
            decal::FLOOR_ARROW => {
                draw_text(&mut img, ox + 28, oy + 52, ">>>", 2, [55, 218, 250, 235]);
            }
            decal::MANHOLE_COVER => {
                draw_disc(&mut img, ox + 64, oy + 64, 48, [68, 70, 74, 255]);
                draw_ring(&mut img, ox + 64, oy + 64, 38, 44, [44, 46, 50, 255]);
                draw_ring(&mut img, ox + 64, oy + 64, 14, 20, [44, 46, 50, 255]);
            }
            decal::OIL_SLICK => {
                draw_disc(&mut img, ox + 64, oy + 64, 46, [85, 45, 120, 230]);
                draw_disc(&mut img, ox + 58, oy + 60, 30, [35, 125, 135, 235]);
                draw_disc(&mut img, ox + 68, oy + 68, 16, [140, 115, 45, 235]);
            }
            decal::RUNE_CIRCLE => {
                draw_ring(&mut img, ox + 64, oy + 64, 42, 48, [110, 225, 255, 240]);
                draw_ring(&mut img, ox + 64, oy + 64, 22, 27, [180, 120, 255, 235]);
                img.fill_rect(ox + 61, oy + 18, 6, 92, [130, 230, 255, 210]);
                img.fill_rect(ox + 18, oy + 61, 92, 6, [130, 230, 255, 210]);
            }
            decal::CROSSWALK_STRIPE => {
                for sx in (16..112).step_by(24) {
                    img.fill_rect(ox + sx, oy + 12, 14, 104, [238, 240, 242, 235]);
                }
            }
            decal::SCORCH_MARK => {
                draw_disc(&mut img, ox + 64, oy + 64, 46, [22, 20, 20, 210]);
                draw_disc(&mut img, ox + 64, oy + 64, 24, [12, 10, 10, 240]);
            }
            decal::MOSS_PATCH => {
                draw_disc(&mut img, ox + 62, oy + 64, 42, [58, 112, 42, 195]);
                draw_disc(&mut img, ox + 44, oy + 52, 26, [74, 132, 48, 185]);
            }
            decal::FOOTPRINTS => {
                for &(fx, fy) in &[(38, 28), (74, 48), (40, 72), (76, 94)] {
                    img.fill_rect(ox + fx, oy + fy, 14, 20, [48, 42, 36, 175]);
                }
            }
            decal::GRATE_COVER => {
                img.fill_rect(ox + 16, oy + 16, 96, 96, [72, 78, 86, 255]);
                for gy in (24..104).step_by(12) {
                    img.fill_rect(ox + 24, oy + gy, 80, 6, [18, 20, 24, 255]);
                }
            }
            decal::CABLE_BUNDLE => {
                img.fill_rect(ox + 10, oy + 54, 108, 6, [28, 30, 34, 235]);
                img.fill_rect(ox + 10, oy + 64, 108, 6, [185, 132, 24, 235]);
                img.fill_rect(ox + 10, oy + 74, 108, 5, [34, 128, 188, 235]);
            }
            decal::SUMMON_SIGIL => {
                draw_ring(&mut img, ox + 64, oy + 64, 46, 52, [248, 186, 56, 245]);
                draw_ring(&mut img, ox + 64, oy + 64, 28, 33, [196, 96, 255, 240]);
                draw_disc(&mut img, ox + 64, oy + 64, 10, [255, 236, 165, 245]);
            }
            decal::HELIPAD_H => {
                draw_ring(&mut img, ox + 64, oy + 64, 44, 52, [242, 192, 34, 240]);
                img.fill_rect(ox + 38, oy + 32, 12, 64, [242, 192, 34, 240]);
                img.fill_rect(ox + 78, oy + 32, 12, 64, [242, 192, 34, 240]);
                img.fill_rect(ox + 38, oy + 58, 52, 12, [242, 192, 34, 240]);
            }
            decal::CRACKED_TILE => {
                for k in 0..48 {
                    img.fill_rect(ox + 26 + k, oy + 32 + (k / 2), 4, 4, [28, 28, 32, 210]);
                    img.fill_rect(ox + 64 + (k / 2), oy + 52 + k, 4, 4, [28, 28, 32, 210]);
                }
            }
            decal::PETAL_SCATTER => {
                for &(px, py, c) in &[
                    (32, 36, [245, 165, 195, 225]),
                    (66, 44, [252, 196, 216, 225]),
                    (86, 74, [238, 145, 180, 225]),
                    (46, 86, [248, 180, 205, 225]),
                    (62, 66, [255, 210, 228, 225]),
                ] {
                    draw_disc(&mut img, ox + px, oy + py, 9, c);
                }
            }
            decal::ENERGY_SCORCH => {
                draw_disc(&mut img, ox + 64, oy + 64, 42, [22, 54, 78, 215]);
                draw_ring(&mut img, ox + 64, oy + 64, 22, 30, [56, 218, 255, 240]);
                draw_disc(&mut img, ox + 64, oy + 64, 12, [190, 248, 255, 250]);
            }
            decal::ICE_PATCH => {
                draw_disc(&mut img, ox + 64, oy + 64, 48, [178, 232, 252, 220]);
                draw_disc(&mut img, ox + 52, oy + 56, 30, [220, 246, 255, 235]);
            }
            decal::ACID_POOL => {
                draw_disc(&mut img, ox + 64, oy + 64, 46, [68, 212, 42, 225]);
                draw_disc(&mut img, ox + 58, oy + 60, 26, [172, 255, 68, 240]);
            }
            decal::WATER_DRAIN => {
                draw_disc(&mut img, ox + 64, oy + 64, 42, [64, 70, 78, 255]);
                for sy in (34..94).step_by(12) {
                    img.fill_rect(ox + 32, oy + sy, 64, 6, [18, 22, 28, 255]);
                }
            }
            decal::TIRE_TRACKS => {
                for sy in (14..114).step_by(14) {
                    img.fill_rect(ox + 26, oy + sy, 22, 8, [26, 26, 28, 195]);
                    img.fill_rect(ox + 80, oy + sy, 22, 8, [26, 26, 28, 195]);
                }
            }
            decal::SNOW_DRIFT => {
                draw_disc(&mut img, ox + 60, oy + 64, 46, [235, 244, 252, 210]);
                draw_disc(&mut img, ox + 78, oy + 56, 30, [246, 250, 255, 225]);
            }
            decal::ASH_SCATTER => {
                draw_disc(&mut img, ox + 64, oy + 64, 44, [64, 62, 66, 185]);
                draw_disc(&mut img, ox + 52, oy + 72, 26, [44, 42, 46, 200]);
            }
            decal::JUMP_CHEVRON => {
                // Three chevrons pointing up the tile (toward smaller y), nearly white so a
                // decal tint gives the tint's colour.
                for tip_y in [30, 52, 74] {
                    draw_chevron(&mut img, ox + 64, oy + tip_y, 30, 9, [235, 250, 245, 245]);
                }
            }
            _ => {
                // MAGIC_ARRAY
                draw_ring(&mut img, ox + 64, oy + 64, 46, 52, [188, 118, 255, 245]);
                draw_ring(&mut img, ox + 64, oy + 64, 26, 31, [74, 232, 255, 240]);
                draw_disc(&mut img, ox + 64, oy + 64, 12, [252, 228, 128, 250]);
            }
        }

        rects.push(AtlasRect {
            uv,
            placement: [0.18, 0.82, 0.18, 0.82],
        });
    }
    let mut looks: Vec<DecalLook> = (0..decal::COUNT).map(builtin_decal_look).collect();
    for (k, c) in custom.iter().enumerate() {
        let id = decal::COUNT as u32 + k as u32;
        let (col, row) = (id % DECAL_COLS, id / DECAL_COLS);
        blit(&mut img, &c.image, col * DECAL_TILE, row * DECAL_TILE);
        rects.push(AtlasRect {
            uv: [
                (col * DECAL_TILE) as f32 / w as f32,
                (row * DECAL_TILE) as f32 / h as f32,
                ((col + 1) * DECAL_TILE) as f32 / w as f32,
                ((row + 1) * DECAL_TILE) as f32 / h as f32,
            ],
            placement: [0.18, 0.82, 0.18, 0.82],
        });
        looks.push(c.look);
    }
    DecalAtlas { image: img, rects, looks }
}

pub const SPRITE_TILE_W: u32 = manifold_core::view::SPRITE_TILE_W;
pub const SPRITE_TILE_H: u32 = manifold_core::view::SPRITE_TILE_H;
pub const SPRITE_COLS: u32 = 4;
/// Rows of the built-in sprite atlas (18 kinds x 3 facings).
pub const SPRITE_ROWS: u32 = (sprite_kind::COUNT as u32) * 3;
/// Most sprite kinds stacked in one atlas column block (`28 * 3 * 96 = 8064` pixels, within the
/// default 8192 texture size); further kinds go into blocks to the right.
pub const SPRITE_KINDS_PER_BLOCK: u32 = 28;

/// A sprite kind added from data: a `4 x 3` sheet of `SPRITE_TILE_W x SPRITE_TILE_H` frames
/// (`256 x 288`; columns are animation frames, rows the front, side and back facings), as made
/// by [`sprite_sheet_from_image`].
#[derive(Clone, Debug, PartialEq)]
pub struct CustomSpriteKind {
    pub name: String,
    pub sheet: AtlasImage,
}

/// The sprite atlas and its layout. Kind `k` occupies the `256 x 288` block at column
/// `k / kinds_per_block` and row `k % kinds_per_block`; `kinds_per_block` is the atlas height
/// divided by `3 * SPRITE_TILE_H`, which is how the shaders find it.
#[derive(Clone, Debug, PartialEq)]
pub struct SpriteAtlas {
    pub image: AtlasImage,
    pub kinds: u32,
    pub kinds_per_block: u32,
}

impl SpriteAtlas {
    /// Top-left pixel of `frame` (0..4) of `kind` seen from `facing` (0 = front, 1 = side, 2 = back).
    pub fn tile_origin(&self, kind: u8, facing: u32, frame: u32) -> (u32, u32) {
        let k = kind as u32;
        let block = (k / self.kinds_per_block, k % self.kinds_per_block);
        (
            (block.0 * SPRITE_COLS + (frame & 3)) * SPRITE_TILE_W,
            (block.1 * 3 + facing) * SPRITE_TILE_H,
        )
    }
}

/// A sprite sheet made ready for the atlas from an image of 4 frames in a row, either one row
/// (used for all three facings) or three rows (front, side, back). Frames must be 2:3
/// (width:height), any size; they are resized to `SPRITE_TILE_W x SPRITE_TILE_H`. Anything else
/// is an error naming the problem.
pub fn sprite_sheet_from_image(img: &AtlasImage) -> Result<AtlasImage, String> {
    check_rgba(img)?;
    let (w, h) = (img.width, img.height);
    if w == 0 || w % (2 * SPRITE_COLS) != 0 {
        return Err(format!(
            "a sprite sheet is 4 frames in a row, each 2:3 (width:height), so its width must be a multiple of 8; this one is {w}x{h}"
        ));
    }
    let fh = w / SPRITE_COLS * 3 / 2;
    let rows = if h == fh {
        1
    } else if h == 3 * fh {
        3
    } else {
        return Err(format!(
            "a {w}-pixel-wide sprite sheet must be {fh} pixels high (one row) or {} (front, side and back rows); this one is {h}",
            3 * fh
        ));
    };
    let scaled = resize_rgba(img, SPRITE_COLS * SPRITE_TILE_W, rows * SPRITE_TILE_H);
    let mut sheet = AtlasImage::new(SPRITE_COLS * SPRITE_TILE_W, 3 * SPRITE_TILE_H);
    for facing in 0..3 {
        let src_row = if rows == 1 { 0 } else { facing };
        let row_bytes = (sheet.width * SPRITE_TILE_H * 4) as usize;
        sheet.rgba[facing as usize * row_bytes..(facing as usize + 1) * row_bytes]
            .copy_from_slice(&scaled.rgba[src_row as usize * row_bytes..(src_row as usize + 1) * row_bytes]);
    }
    Ok(sheet)
}

/// Build the 18-kind billboard sprite atlas (`256 x 5184`).
pub fn sprite_atlas() -> AtlasImage {
    sprite_atlas_with(&[]).image
}

/// Build the sprite atlas: the 18 built-in kinds exactly as [`sprite_atlas`] draws them, then
/// `custom` (ids `sprite_kind::COUNT..`), stacked [`SPRITE_KINDS_PER_BLOCK`] kinds per column
/// block (at most `sprite_kind::MAX_KINDS` kinds in all; extra entries are left out).
pub fn sprite_atlas_with(custom: &[CustomSpriteKind]) -> SpriteAtlas {
    let custom = &custom[..custom.len().min(sprite_kind::MAX_KINDS - sprite_kind::COUNT as usize)];
    let kinds = sprite_kind::COUNT as u32 + custom.len() as u32;
    let per_block = kinds.min(SPRITE_KINDS_PER_BLOCK);
    let blocks = kinds.div_ceil(per_block);
    let img = AtlasImage::new(blocks * SPRITE_COLS * SPRITE_TILE_W, per_block * 3 * SPRITE_TILE_H);
    let mut atlas = SpriteAtlas { image: draw_builtin_sprites(img), kinds, kinds_per_block: per_block };
    for (k, c) in custom.iter().enumerate() {
        let (x, y) = atlas.tile_origin(sprite_kind::COUNT + k as u8, 0, 0);
        blit(&mut atlas.image, &c.sheet, x, y);
    }
    atlas
}

/// Copy `src` into `dst` with its top-left corner at `(x, y)` (clipped to `dst`).
fn blit(dst: &mut AtlasImage, src: &AtlasImage, x: u32, y: u32) {
    let w = src.width.min(dst.width.saturating_sub(x)) as usize;
    for row in 0..src.height.min(dst.height.saturating_sub(y)) {
        let s = (row * src.width * 4) as usize;
        let d = (((y + row) * dst.width + x) * 4) as usize;
        dst.rgba[d..d + w * 4].copy_from_slice(&src.rgba[s..s + w * 4]);
    }
}

fn check_rgba(img: &AtlasImage) -> Result<(), String> {
    if img.width == 0 || img.height == 0 || img.rgba.len() != (img.width * img.height * 4) as usize {
        return Err(format!(
            "image data is {} bytes, not {}x{} RGBA8",
            img.rgba.len(),
            img.width,
            img.height
        ));
    }
    Ok(())
}

/// `img` scaled to `w x h` (a copy when the size already matches).
fn resize_rgba(img: &AtlasImage, w: u32, h: u32) -> AtlasImage {
    if img.width == w && img.height == h {
        return img.clone();
    }
    let src = image::RgbaImage::from_raw(img.width, img.height, img.rgba.clone()).expect("checked RGBA8 size");
    let filter = if img.width < w { image::imageops::FilterType::Nearest } else { image::imageops::FilterType::Triangle };
    AtlasImage { width: w, height: h, rgba: image::imageops::resize(&src, w, h, filter).into_raw() }
}

/// Draw the built-in kinds into rows `0..54` of the first column block of `img`.
fn draw_builtin_sprites(mut img: AtlasImage) -> AtlasImage {
    for kind in 0..sprite_kind::COUNT {
        for facing in 0..3u32 {
            let row = (kind as u32) * 3 + facing;
            for frame in 0..SPRITE_COLS {
                let ox = (frame * SPRITE_TILE_W) as i32;
                let oy = (row * SPRITE_TILE_H) as i32;
                let bob = ((frame % 2) as i32) * 2;
                match kind {
                    sprite_kind::PLAYER_BODY => {
                        img.fill_rect(ox + 22, oy + 26 + bob, 20, 38, [70, 95, 130, 255]);
                        draw_disc(&mut img, ox + 32, oy + 17 + bob, 9, [215, 195, 175, 255]);
                        img.fill_rect(ox + 23, oy + 64, 7, 26, [40, 48, 62, 255]);
                        img.fill_rect(ox + 34, oy + 64, 7, 26, [40, 48, 62, 255]);
                        if facing == 0 {
                            img.fill_rect(ox + 28, oy + 15 + bob, 9, 5, [40, 220, 255, 255]);
                        }
                    }
                    sprite_kind::STALKER_ENTITY => {
                        img.fill_rect(ox + 24, oy + 18 + bob, 16, 46, [18, 18, 22, 255]);
                        draw_disc(&mut img, ox + 32, oy + 12 + bob, 8, [24, 22, 26, 255]);
                        img.fill_rect(ox + 25, oy + 64, 5, 28, [15, 15, 18, 255]);
                        img.fill_rect(ox + 34, oy + 64, 5, 28, [15, 15, 18, 255]);
                        if facing != 2 {
                            img.fill_rect(ox + 28, oy + 10 + bob, 3, 3, [255, 65, 35, 255]);
                            img.fill_rect(ox + 34, oy + 10 + bob, 3, 3, [255, 65, 35, 255]);
                        }
                    }
                    sprite_kind::HOLOGRAM_BEACON => {
                        draw_disc(&mut img, ox + 32, oy + 44 + bob, 18, [35, 210, 255, 190]);
                        draw_disc(&mut img, ox + 32, oy + 44 + bob, 9, [220, 250, 255, 250]);
                    }
                    sprite_kind::SECURITY_GUARD => {
                        img.fill_rect(ox + 20, oy + 26 + bob, 24, 38, [32, 52, 85, 255]);
                        draw_disc(&mut img, ox + 32, oy + 16 + bob, 9, [42, 46, 54, 255]);
                        img.fill_rect(ox + 26, oy + 14 + bob, 12, 5, [245, 185, 40, 255]);
                        img.fill_rect(ox + 22, oy + 64, 8, 26, [25, 30, 38, 255]);
                        img.fill_rect(ox + 34, oy + 64, 8, 26, [25, 30, 38, 255]);
                    }
                    sprite_kind::FLOATING_WISP => {
                        draw_disc(&mut img, ox + 32, oy + 42 + bob * 2, 16, [160, 95, 255, 175]);
                        draw_disc(&mut img, ox + 32, oy + 42 + bob * 2, 8, [235, 215, 255, 245]);
                    }
                    sprite_kind::TORCH_FLAME => {
                        draw_disc(&mut img, ox + 32, oy + 56, 15, [255, 110, 20, 220]);
                        draw_disc(&mut img, ox + 32 + bob, oy + 44, 11, [255, 190, 35, 235]);
                        draw_disc(&mut img, ox + 32, oy + 58, 7, [255, 245, 185, 250]);
                    }
                    sprite_kind::VFX_SPARK => {
                        let r = 14 + (frame as i32) * 2;
                        draw_disc(&mut img, ox + 32, oy + 48, r, [65, 225, 255, 195]);
                        draw_disc(&mut img, ox + 32, oy + 48, r / 2, [235, 252, 255, 255]);
                    }
                    sprite_kind::VFX_FIREBALL => {
                        let r = 18 + (frame as i32) * 3;
                        draw_disc(&mut img, ox + 32, oy + 48, r, [235, 72, 18, 225]);
                        draw_disc(&mut img, ox + 32 - bob, oy + 46, (r * 2) / 3, [255, 182, 32, 240]);
                        draw_disc(&mut img, ox + 32, oy + 48, r / 3, [255, 248, 200, 255]);
                    }
                    sprite_kind::VFX_SMOKE => {
                        let r = 16 + (frame as i32) * 3;
                        let a = 175u8.saturating_sub((frame as u8) * 25);
                        draw_disc(&mut img, ox + 32, oy + 48, r, [95, 98, 106, a]);
                        draw_disc(&mut img, ox + 26 + bob, oy + 42, (r * 2) / 3, [125, 128, 136, a]);
                    }
                    sprite_kind::VFX_PORTAL_RING => {
                        let r_out = 22 + (frame as i32 % 2) * 2;
                        let r_in = 14;
                        for dy in -r_out..=r_out {
                            for dx in -r_out..=r_out {
                                let d2 = dx * dx + dy * dy;
                                if d2 <= r_out * r_out && d2 >= r_in * r_in {
                                    let c = if (dx + dy) % 3 == 0 {
                                        [180, 95, 255, 225]
                                    } else {
                                        [40, 225, 255, 235]
                                    };
                                    img.set_px(ox + 32 + dx, oy + 48 + dy, c);
                                }
                            }
                        }
                    }
                    sprite_kind::NPC_FRIENDLY_BADGE => {
                        draw_disc(&mut img, ox + 32, oy + 46 + bob, 14, [24, 196, 242, 215]);
                        draw_disc(&mut img, ox + 32, oy + 46 + bob, 8, [225, 250, 255, 250]);
                    }
                    sprite_kind::NPC_QUEST_STAR => {
                        draw_disc(&mut img, ox + 32, oy + 44 + bob * 2, 15, [252, 198, 42, 230]);
                        draw_text(&mut img, ox + 27, oy + 37 + bob * 2, "!", 2, [28, 20, 10, 255]);
                    }
                    sprite_kind::VFX_HEAL_RING => {
                        draw_ring(&mut img, ox + 32, oy + 48, 12, 20 + (frame as i32), [52, 235, 138, 230]);
                        img.fill_rect(ox + 29, oy + 38, 6, 20, [215, 255, 230, 245]);
                        img.fill_rect(ox + 22, oy + 45, 20, 6, [215, 255, 230, 245]);
                    }
                    sprite_kind::VFX_ELECTRIC_ARC => {
                        draw_disc(&mut img, ox + 32, oy + 48, 16, [75, 165, 255, 200]);
                        img.fill_rect(ox + 28 + bob, oy + 26, 6, 44, [225, 245, 255, 250]);
                    }
                    sprite_kind::VFX_WATER_SPLASH => {
                        let r = 14 + (frame as i32) * 3;
                        draw_ring(&mut img, ox + 32, oy + 50, r - 6, r, [95, 205, 248, 220]);
                        draw_disc(&mut img, ox + 32, oy + 46 - bob, 10, [210, 244, 255, 230]);
                    }
                    sprite_kind::VFX_DUST_PUFF => {
                        let r = 15 + (frame as i32) * 3;
                        let a = 185u8.saturating_sub((frame as u8) * 30);
                        draw_disc(&mut img, ox + 32, oy + 52, r, [196, 182, 158, a]);
                        draw_disc(&mut img, ox + 26 + bob, oy + 46, r / 2, [222, 210, 188, a]);
                    }
                    sprite_kind::VFX_GRAPPLE_NODE => {
                        draw_ring(&mut img, ox + 32, oy + 48, 10, 17, [56, 238, 198, 235]);
                        draw_disc(&mut img, ox + 32, oy + 48, 7, [235, 255, 248, 255]);
                    }
                    _ => {
                        // VFX_FROST_SHARD
                        let r = 14 + (frame as i32) * 2;
                        draw_disc(&mut img, ox + 32, oy + 48, r, [132, 222, 255, 215]);
                        img.fill_rect(ox + 30, oy + 26, 4, 44, [238, 252, 255, 250]);
                        img.fill_rect(ox + 16, oy + 46, 32, 4, [238, 252, 255, 250]);
                    }
                }
            }
        }
    }
    img
}

fn draw_disc(img: &mut AtlasImage, cx: i32, cy: i32, r: i32, c: [u8; 4]) {
    let r2 = r * r;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                img.set_px(cx + dx, cy + dy, c);
            }
        }
    }
}

fn draw_ring(img: &mut AtlasImage, cx: i32, cy: i32, r_in: i32, r_out: i32, c: [u8; 4]) {
    let r_in2 = r_in * r_in;
    let r_out2 = r_out * r_out;
    for dy in -r_out..=r_out {
        for dx in -r_out..=r_out {
            let d2 = dx * dx + dy * dy;
            if d2 >= r_in2 && d2 <= r_out2 {
                img.set_px(cx + dx, cy + dy, c);
            }
        }
    }
}

/// A filled chevron pointing up (toward smaller y): two straight strokes `thickness` pixels wide
/// meet at the tip `(cx, cy)` and run down at 45 degrees to `(cx -/+ half_width, cy + half_width)`.
fn draw_chevron(img: &mut AtlasImage, cx: i32, cy: i32, half_width: i32, thickness: i32, c: [u8; 4]) {
    let r = thickness as f32 * 0.5;
    let pad = thickness / 2 + 1;
    // Distance from (px, py) to the stroke from the tip to (cx + side * half_width, cy + half_width).
    let stroke_dist = |px: f32, py: f32, side: f32| {
        let (ex, ey) = (side * half_width as f32, half_width as f32);
        let t = ((px * ex + py * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
        ((px - t * ex).powi(2) + (py - t * ey).powi(2)).sqrt()
    };
    for dy in -pad..=half_width + pad {
        for dx in -half_width - pad..=half_width + pad {
            let (px, py) = (dx as f32, dy as f32);
            if stroke_dist(px, py, -1.0).min(stroke_dist(px, py, 1.0)) <= r {
                img.set_px(cx + dx, cy + dy, c);
            }
        }
    }
}

pub fn draw_text(img: &mut AtlasImage, x: i32, y: i32, text: &str, scale: i32, color: [u8; 4]) {
    let s = scale.max(1);
    let mut cx = x;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    img.fill_rect(cx + rx * s, y + (ry as i32) * s, s, s, color);
                }
            }
        }
        cx += 6 * s;
    }
}

pub fn draw_hud_rgba(hud: &HudState, profile: PostProfile, rgba: &mut [u8], w: u32, h: u32) {
    rgba.fill(0);
    if w < 64 || h < 64 {
        return;
    }
    let mut img = AtlasImage::new(w, h);
    let scale = ((h / 360).max(1)).min(3) as i32;
    let pad = 14 * scale;
    let panels = hud.effective_panels();

    // The camcorder badge takes the title card's place.
    if profile == PostProfile::RetroCamcorder && panels.title_card {
        draw_disc(&mut img, pad + 5 * scale, pad + 3 * scale, 4 * scale, [240, 45, 40, 235]);
        draw_text(
            &mut img,
            pad + 13 * scale,
            pad,
            "REC",
            scale,
            [245, 245, 240, 235],
        );
        let mins = (hud.elapsed_secs as u32) / 60;
        let secs = (hud.elapsed_secs as u32) % 60;
        let frames = ((hud.elapsed_secs.fract()) * 30.0) as u32;
        let tc = format!("TC 00:{mins:02}:{secs:02}:{frames:02}");
        draw_text(
            &mut img,
            pad,
            h as i32 - pad - 8 * scale,
            &tc,
            scale,
            [240, 240, 232, 230],
        );
    } else if profile != PostProfile::RetroCamcorder {
        if hud.crosshair && hud.status == GameStatus::Playing {
            let cx = (w / 2) as i32;
            let cy = (h / 2) as i32;
            img.fill_rect(cx - 5 * scale, cy, 3 * scale, scale, [230, 245, 255, 190]);
            img.fill_rect(cx + 3 * scale, cy, 3 * scale, scale, [230, 245, 255, 190]);
            img.fill_rect(cx, cy - 5 * scale, scale, 3 * scale, [230, 245, 255, 190]);
            img.fill_rect(cx, cy + 3 * scale, scale, 3 * scale, [230, 245, 255, 190]);
        }
        if panels.title_card && !hud.title.is_empty() {
            draw_text(
                &mut img,
                pad,
                pad,
                &hud.title.to_ascii_uppercase(),
                scale,
                [225, 238, 252, 225],
            );
        }
        if panels.title_card && !hud.objective_text.is_empty() {
            draw_text(
                &mut img,
                pad,
                pad + 11 * scale,
                &hud.objective_text.to_ascii_uppercase(),
                scale,
                [130, 215, 250, 215],
            );
        }
    }

    // The status line (`CELL .. HP .. AMMO ..`) is the combat readout of the vitals card and the
    // weapon dock: shown while either is on.
    if (panels.vitals || panels.weapon_dock) && !hud.status_line.is_empty() {
        draw_text(
            &mut img,
            pad,
            h as i32 - pad - 18 * scale,
            &hud.status_line.to_ascii_uppercase(),
            scale,
            [210, 222, 235, 215],
        );
    }

    if let Some(msg) = &hud.message
        && panels.messages
    {
        let up = msg.to_ascii_uppercase();
        let tw = (up.len() as i32) * 6 * scale;
        let mx = ((w as i32 - tw) / 2).max(pad);
        let my = h as i32 - pad - 32 * scale;
        img.fill_rect(mx - 4 * scale, my - 3 * scale, tw + 8 * scale, 13 * scale, [12, 16, 22, 175]);
        draw_text(&mut img, mx, my, &up, scale, [250, 245, 215, 245]);
    }

    let len = rgba.len().min(img.rgba.len());
    rgba[..len].copy_from_slice(&img.rgba[..len]);
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        '*' => [0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000],
        '?' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        _ => [0; 7],
    }
}
