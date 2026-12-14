//! Camera ray model, crop bounds, and pixel filter for the CPU reference.

use manifold_core::view::Camera;

/// GPU-matched camera model for a traced image of `width x height` pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefCamera {
    /// Camera pose and field of view in the starting cell's chart.
    pub camera: Camera,
    /// Full traced image width in pixels.
    pub width: u32,
    /// Full traced image height in pixels.
    pub height: u32,
    /// Output aspect ratio matching the GPU's `output_w / output_h`.
    pub aspect: f32,
    /// Sub-pixel offset of the sample grid in pixels (matching GPU TAA jitter; `[0, 0]` = pixel centres).
    pub jitter: [f32; 2],
}

impl RefCamera {
    /// Create a camera with `aspect = width / height` and zero jitter.
    pub fn new(camera: Camera, width: u32, height: u32) -> Self {
        let aspect = if height > 0 { width as f32 / height as f32 } else { 1.0 };
        Self { camera, width, height, aspect, jitter: [0.0, 0.0] }
    }

    /// Unit ray direction in the camera cell's chart through pixel position `(sx, sy)` (top-left origin).
    ///
    /// Matches `gbuffer.wgsl`: `ndc_x = sx / width * 2 - 1`, `ndc_y = 1 - sy / height * 2`,
    /// `normalize(fwd + (right * (ndc_x * aspect) + up * ndc_y) * tan(fov_y / 2))`.
    pub fn ray_dir(&self, sx: f32, sy: f32) -> [f32; 3] {
        let rw = (self.width as f32).max(1.0);
        let rh = (self.height as f32).max(1.0);
        let ndc_x = (sx / rw) * 2.0 - 1.0;
        let ndc_y = 1.0 - (sy / rh) * 2.0;
        self.camera.ray(ndc_x, ndc_y, self.aspect)
    }

    pub(crate) fn validate(&self, world_len: usize) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err(format!("camera image dimensions must be > 0, got {}x{}", self.width, self.height));
        }
        if !self.aspect.is_finite() || self.aspect <= 0.0 {
            return Err(format!("camera.aspect must be finite and > 0, got {}", self.aspect));
        }
        if !self.jitter[0].is_finite() || !self.jitter[1].is_finite() {
            return Err(format!("camera.jitter must be finite, got {:?}", self.jitter));
        }
        if (self.camera.cell as usize) >= world_len {
            return Err(format!("camera.cell {} is out of range for world of {world_len} cells", self.camera.cell));
        }
        for (c, &v) in self.camera.pos.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("camera.pos[{c}] must be finite, got {v}"));
            }
        }
        if !self.camera.yaw.is_finite()
            || !self.camera.pitch.is_finite()
            || !self.camera.roll.is_finite()
            || !self.camera.fov_y.is_finite()
            || self.camera.fov_y <= 0.0
            || self.camera.fov_y >= std::f32::consts::PI
        {
            return Err(format!(
                "camera orientation or fov_y is invalid (yaw={}, pitch={}, roll={}, fov_y={})",
                self.camera.yaw, self.camera.pitch, self.camera.roll, self.camera.fov_y
            ));
        }
        Ok(())
    }
}

/// Rectangular sub-region of a traced image, in pixels with top-left origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefCrop {
    /// Left pixel coordinate.
    pub x: u32,
    /// Top pixel coordinate.
    pub y: u32,
    /// Crop width in pixels.
    pub w: u32,
    /// Crop height in pixels.
    pub h: u32,
}

impl RefCrop {
    /// Full-image crop `(0, 0, width, height)`.
    pub fn full(width: u32, height: u32) -> Self {
        Self { x: 0, y: 0, w: width, h: height }
    }

    /// Return `Err` if `w` or `h` is zero or if the crop extends past `width x height`.
    pub fn check(&self, width: u32, height: u32) -> Result<(), String> {
        if self.w == 0 || self.h == 0 {
            return Err(format!("crop dimensions must be > 0, got {}x{}", self.w, self.h));
        }
        let end_x = self.x.checked_add(self.w);
        let end_y = self.y.checked_add(self.h);
        if end_x.is_none_or(|ex| ex > width) || end_y.is_none_or(|ey| ey > height) {
            return Err(format!(
                "crop ({}, {}, {}x{}) extends outside image {}x{}",
                self.x, self.y, self.w, self.h, width, height
            ));
        }
        Ok(())
    }
}

/// Pixel reconstruction / sampling pattern within each pixel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PixelFilter {
    /// Samples distributed uniformly across the pixel square (shifted by camera jitter).
    #[default]
    Box,
    /// Every sample traced through the pixel centre plus camera jitter.
    Centre,
}
