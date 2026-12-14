//! GPU memory the renderer holds: one entry per texture, buffer and query set, computed from
//! the resource itself. Not CPU memory, not driver-internal memory (pipelines, shader modules,
//! NGX's DLSS allocations).

use std::collections::BTreeSet;

/// One resource: its label (a fixed per-field constant) and its allocated size in bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryEntry {
    pub label: String,
    pub bytes: u64,
}

/// What [`crate::Renderer::memory_report`] returns: entries in a fixed order, labels unique.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryReport {
    pub entries: Vec<MemoryEntry>,
}

impl MemoryReport {
    /// Sum of `bytes` over every entry.
    pub fn total(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// `bytes` of the entry labelled `label`, if any.
    pub fn bytes_of(&self, label: &str) -> Option<u64> {
        self.entries.iter().find(|e| e.label == label).map(|e| e.bytes)
    }

    /// The entries sorted by bytes, largest first, ties broken by label (for printing).
    pub fn largest_first(&self) -> Vec<&MemoryEntry> {
        let mut out: Vec<&MemoryEntry> = self.entries.iter().collect();
        out.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.label.cmp(&b.label)));
        out
    }
}

/// Bytes of a texture with these properties: the sum over mip levels `l` of
/// `ceil(w_l / bw) * ceil(h_l / bh) * d_l * block_bytes * sample_count`, where
/// `w_l = max(1, width >> l)`, `h_l = max(1, height >> l)`, `d_l = max(1, depth >> l)` for
/// `TextureDimension::D3` and `depth_or_array_layers` otherwise, `(bw, bh) = format.block_dimensions()`,
/// and `block_bytes = format.block_copy_size(None)` with a non-panicking fallback for depth/stencil
/// formats.
pub fn texture_footprint(
    format: wgpu::TextureFormat,
    size: wgpu::Extent3d,
    dimension: wgpu::TextureDimension,
    mip_level_count: u32,
    sample_count: u32,
) -> u64 {
    if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
        return 0;
    }
    let (bw, bh) = format.block_dimensions();
    let bw = bw.max(1);
    let bh = bh.max(1);
    let block_bytes = format.block_copy_size(None).unwrap_or(match format {
        wgpu::TextureFormat::Depth16Unorm => 2,
        wgpu::TextureFormat::Depth24Plus
        | wgpu::TextureFormat::Depth24PlusStencil8
        | wgpu::TextureFormat::Depth32Float => 4,
        wgpu::TextureFormat::Depth32FloatStencil8 => 8,
        wgpu::TextureFormat::Stencil8 => 1,
        _ => 4,
    });
    let mips = mip_level_count.max(1);
    let samples = u64::from(sample_count.max(1));
    let mut total = 0u64;
    for l in 0..mips {
        let w_l = size.width.checked_shr(l).unwrap_or(0).max(1);
        let h_l = size.height.checked_shr(l).unwrap_or(0).max(1);
        let d_l = if dimension == wgpu::TextureDimension::D3 {
            size.depth_or_array_layers.checked_shr(l).unwrap_or(0).max(1)
        } else {
            size.depth_or_array_layers
        };
        let bx = u64::from(w_l.div_ceil(bw));
        let by = u64::from(h_l.div_ceil(bh));
        total = total.saturating_add(bx * by * u64::from(d_l) * u64::from(block_bytes) * samples);
    }
    total
}

/// [`texture_footprint`] of `tex`'s own format, size, dimension, mip count and sample count.
pub fn texture_bytes(tex: &wgpu::Texture) -> u64 {
    texture_footprint(tex.format(), tex.size(), tex.dimension(), tex.mip_level_count(), tex.sample_count())
}

struct MemoryCollector<'a> {
    entries: Vec<MemoryEntry>,
    textures: BTreeSet<&'a wgpu::Texture>,
    buffers: BTreeSet<&'a wgpu::Buffer>,
}

impl<'a> MemoryCollector<'a> {
    fn new() -> Self {
        Self { entries: Vec::new(), textures: BTreeSet::new(), buffers: BTreeSet::new() }
    }

    fn texture(&mut self, label: impl Into<String>, tex: &'a wgpu::Texture) {
        if self.textures.insert(tex) {
            self.bytes(label, texture_bytes(tex));
        }
    }

    fn view(&mut self, label: impl Into<String>, view: &'a wgpu::TextureView) {
        self.texture(label, view.texture());
    }

    fn buffer(&mut self, label: impl Into<String>, buf: &'a wgpu::Buffer) {
        if self.buffers.insert(buf) {
            self.bytes(label, buf.size());
        }
    }

    fn bytes(&mut self, label: impl Into<String>, bytes: u64) {
        if bytes > 0 {
            self.entries.push(MemoryEntry { label: label.into(), bytes });
        }
    }
}

impl crate::Renderer {
    /// GPU memory held by this renderer: one entry per texture, buffer and query set in a fixed
    /// order, computed from the resources themselves (excluding CPU buffers and driver-internal
    /// allocations).
    pub fn memory_report(&self) -> MemoryReport {
        let mut c = MemoryCollector::new();

        // 1. Renderer's own buffers, in field order.
        c.buffer("manifold-render-uniforms", &self.uniform_buf);
        c.buffer("manifold-post-uniforms", &self.post_uniform_buf);
        c.buffer("manifold-cells-buf", &self.cells_buf);
        c.buffer("manifold-sprites-buf", &self.sprites_buf);
        c.buffer("manifold-mesh-nodes", &self.mesh_nodes_buf);
        c.buffer("manifold-mesh-tris", &self.mesh_tris_buf);
        c.buffer("manifold-mesh-insts", &self.mesh_insts_buf);
        c.buffer("manifold-dyn-lights", &self.dyn_lights_buf);
        c.buffer("manifold-custom-pbr-slots", &self.custom_pbr_slots_buf);
        c.buffer("manifold-decor-rects", &self.decor_rects_buf);
        c.buffer("manifold-decal-rects", &self.decal_rects_buf);
        c.buffer("manifold-mesh-prev", &self.mesh_prev_buf);

        // 2. Renderer's own textures, in field order.
        if let Some(tex) = &self.mesh_tex {
            c.texture("manifold-mesh-tex-array", tex);
        } else {
            c.view("manifold-mesh-tex-array", &self.mesh_tex_view);
        }
        if let Some(tex) = &self.large_tex {
            c.texture("manifold-mesh-tex-large-array", tex);
        } else {
            c.view("manifold-mesh-tex-large-array", &self.large_tex_view);
        }
        if let Some(tex) = &self.huge_tex {
            c.texture("manifold-mesh-tex-huge-array", tex);
        } else {
            c.view("manifold-mesh-tex-huge-array", &self.huge_tex_view);
        }
        if let Some(tex) = &self.custom_pbr_tex {
            c.texture("manifold-custom-pbr", tex);
        } else {
            c.view("manifold-custom-pbr", &self.custom_pbr_tex_view);
        }
        c.view("manifold-sprite-atlas", &self.sprite_atlas_view);
        c.view("manifold-decor-atlas", &self.decor_atlas_view);
        c.view("manifold-decal-atlas", &self.decal_atlas_view);
        c.view("manifold-default-texture", &self.default_texture_view);

        // 3. Render targets (when allocated).
        if let Some(t) = &self.targets {
            c.texture("manifold-g-pos-t", &t.g_pos_t);
            c.texture("manifold-g-ids", &t.g_ids);
            c.texture("manifold-g-norm-mot", &t.g_norm_mot);
            c.texture("manifold-diff-irrad", &t.diff_irrad);
            c.texture("manifold-spec-em", &t.spec_em);
            c.texture("manifold-albedo-rough", &t.albedo_rough);
            c.texture("manifold-resolved-hdr", &t.resolved_hdr);
            c.texture("manifold-upscale-depth", &t.dlss_depth);
            c.texture("manifold-upscale-motion", &t.dlss_motion);
            c.view("manifold-bloom-quarter", &t.bloom_tex_view);
            c.texture("manifold-hud-overlay", &t.hud_tex);
            if let Some(pt) = &t.physical {
                for (label, bytes) in pt.memory_entries() {
                    c.bytes(label, bytes);
                }
            }
        }

        // 4. Resource modules, in fixed module order.
        for entries in [
            self.env.memory_entries(),
            self.blue_noise.memory_entries(),
            self.mesh_materials.memory_entries(),
            self.environment.memory_entries(),
            self.probes.memory_entries(),
            self.light_profiles.memory_entries(),
            self.cell_runs.memory_entries(),
            self.denoise.memory_entries(),
            self.exposure.memory_entries(),
            self.bloom.memory_entries(),
        ] {
            for (label, bytes) in entries {
                c.bytes(label, bytes);
            }
        }

        // 5. Upscaler textures and buffers.
        for (label, tex) in self.upscaler.gpu_textures() {
            c.texture(label, tex);
        }
        for (label, buf) in self.upscaler.gpu_buffers() {
            c.buffer(label, buf);
        }

        // 6. GPU pass timer query set and resolve/readback buffers.
        c.bytes("manifold-pass-timer", self.timer.allocated_bytes());

        MemoryReport { entries: c.entries }
    }
}
