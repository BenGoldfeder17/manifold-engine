//! Hi-Res Procedural RGBA8 Atlases: 16 Wall Decors (`512x512`), 12 Floor Decals (`512x384`),
//! 6 Multi-Facing Animated Billboard Sprites, Bitmap Font, and HUD Drawer.

use manifold_core::consts::{decal, decor};
use manifold_core::view::{GameStatus, HudState, PostProfile, sprite_kind};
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
pub const DECOR_ROWS: u32 = 4;

/// Build the `512 x 512` RGBA8 wall signage & architectural decoration atlas (all 16 `decor::*` IDs).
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
            _ => {
                // PIPE_CONDUIT
                img.fill_rect(ox + 52, oy, 24, 128, [130, 136, 145, 255]);
                img.fill_rect(ox + 46, oy + 24, 36, 10, [85, 90, 98, 255]);
                img.fill_rect(ox + 46, oy + 92, 36, 10, [85, 90, 98, 255]);
                [0.40, 0.60, 0.0, 1.38]
            }
        };
        rects.push(AtlasRect { uv, placement });
    }
    (img, rects)
}

pub const DECAL_TILE: u32 = 128;
pub const DECAL_COLS: u32 = 4;
pub const DECAL_ROWS: u32 = 3;

/// Build the `512 x 384` RGBA8 floor decal atlas (all 12 `decal::*` IDs).
pub fn decal_atlas() -> (AtlasImage, Vec<AtlasRect>) {
    let w = DECAL_COLS * DECAL_TILE;
    let h = DECAL_ROWS * DECAL_TILE;
    let mut img = AtlasImage::new(w, h);
    let mut rects = Vec::with_capacity(decal::COUNT as usize);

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
            _ => {
                // MOSS_PATCH
                draw_disc(&mut img, ox + 62, oy + 64, 42, [58, 112, 42, 195]);
                draw_disc(&mut img, ox + 44, oy + 52, 26, [74, 132, 48, 185]);
            }
        }

        rects.push(AtlasRect {
            uv,
            placement: [0.18, 0.82, 0.18, 0.82],
        });
    }
    (img, rects)
}

pub const SPRITE_TILE_W: u32 = 64;
pub const SPRITE_TILE_H: u32 = 96;
pub const SPRITE_COLS: u32 = 4;
pub const SPRITE_ROWS: u32 = (sprite_kind::COUNT as u32) * 3;

/// Build the 6-archetype billboard sprite sheet (`player_body`, `stalker_entity`, `hologram_beacon`, `security_guard`, `floating_wisp`, `torch_flame`).
pub fn sprite_atlas() -> AtlasImage {
    let mut img = AtlasImage::new(SPRITE_COLS * SPRITE_TILE_W, SPRITE_ROWS * SPRITE_TILE_H);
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
                    _ => {
                        // VFX_PORTAL_RING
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

    if profile == PostProfile::RetroCamcorder {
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
    } else {
        if hud.crosshair && hud.status == GameStatus::Playing {
            let cx = (w / 2) as i32;
            let cy = (h / 2) as i32;
            img.fill_rect(cx - 5 * scale, cy, 3 * scale, scale, [230, 245, 255, 190]);
            img.fill_rect(cx + 3 * scale, cy, 3 * scale, scale, [230, 245, 255, 190]);
            img.fill_rect(cx, cy - 5 * scale, scale, 3 * scale, [230, 245, 255, 190]);
            img.fill_rect(cx, cy + 3 * scale, scale, 3 * scale, [230, 245, 255, 190]);
        }
        if !hud.title.is_empty() {
            draw_text(
                &mut img,
                pad,
                pad,
                &hud.title.to_ascii_uppercase(),
                scale,
                [225, 238, 252, 225],
            );
        }
        if !hud.objective_text.is_empty() {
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

    if !hud.status_line.is_empty() {
        draw_text(
            &mut img,
            pad,
            h as i32 - pad - 18 * scale,
            &hud.status_line.to_ascii_uppercase(),
            scale,
            [210, 222, 235, 215],
        );
    }

    if let Some(msg) = &hud.message {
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
