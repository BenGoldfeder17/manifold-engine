//! 128x128 two-channel RG8 void-and-cluster blue-noise sample mask for physical lighting (R6a).

use manifold_core::rng::Rng;

/// Width and height of the committed blue-noise texture in texels.
pub const BLUE_NOISE_SIZE: u32 = 128;

/// Fixed RNG seed used to generate the committed 128x128 RG8 blue-noise mask.
pub const BLUE_NOISE_SEED: u64 = 0x5EED_B1E0;

static BLUE_NOISE_RG8: &[u8; 32_768] = include_bytes!("blue_noise_128_rg8.bin");

/// Return the committed 128x128 RG8 interleaved blue-noise mask (`32_768` bytes).
#[doc(hidden)]
pub fn blue_noise_data() -> &'static [u8] {
    BLUE_NOISE_RG8
}

/// Generate one `size x size` blue-noise channel via Ulichney (1993) void-and-cluster with
/// toroidal Gaussian energy (`sigma = 1.9`, window radius `min(6, size / 2)`). Ties break by
/// lowest pixel index so the result is completely deterministic.
fn generate_channel(size: u32, seed: u64) -> Vec<u8> {
    assert!(size >= 2, "blue-noise size must be >= 2");
    let s = size as usize;
    let n = s * s;
    let radius = (s / 2).min(6);
    let win = 2 * radius + 1;

    // Precompute toroidal Gaussian kernel for offsets in `-radius..=radius`.
    let sigma = 1.9f32;
    let inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);
    let mut kernel = vec![0.0f32; win * win];
    for dy in 0..win {
        let oy = dy as isize - radius as isize;
        for dx in 0..win {
            let ox = dx as isize - radius as isize;
            let d2 = (ox * ox + oy * oy) as f32;
            kernel[dy * win + dx] = (-d2 * inv_two_sigma2).exp();
        }
    }

    let add_energy = |energy: &mut [f32], idx: usize, sign: f32| {
        let cx = idx % s;
        let cy = idx / s;
        for dy in 0..win {
            let y = (cy + s + dy - radius) % s;
            let row = y * s;
            let krow = dy * win;
            for dx in 0..win {
                let x = (cx + s + dx - radius) % s;
                energy[row + x] += sign * kernel[krow + dx];
            }
        }
    };

    // Initial binary pattern: n / 10 distinct random positions.
    let ones = (n / 10).max(1).min(n / 2);
    let mut rng = Rng::new(seed);
    let mut init_on = vec![false; n];
    let mut init_energy = vec![0.0f32; n];
    let mut placed = 0usize;
    while placed < ones {
        let idx = rng.below(n);
        if !init_on[idx] {
            init_on[idx] = true;
            add_energy(&mut init_energy, idx, 1.0);
            placed += 1;
        }
    }

    // Converge initial pattern by moving the tightest cluster to the largest void.
    let max_iters = n * 4;
    for _ in 0..max_iters {
        let mut hi_idx = 0usize;
        let mut hi_val = f32::NEG_INFINITY;
        for (i, (&is_on, &e)) in init_on.iter().zip(&init_energy).enumerate() {
            if is_on && e > hi_val {
                hi_val = e;
                hi_idx = i;
            }
        }
        init_on[hi_idx] = false;
        add_energy(&mut init_energy, hi_idx, -1.0);

        let mut lo_idx = 0usize;
        let mut lo_val = f32::INFINITY;
        for (i, (&is_on, &e)) in init_on.iter().zip(&init_energy).enumerate() {
            if !is_on && e < lo_val {
                lo_val = e;
                lo_idx = i;
            }
        }
        init_on[lo_idx] = true;
        add_energy(&mut init_energy, lo_idx, 1.0);

        if lo_idx == hi_idx {
            break;
        }
    }

    let mut ranks = vec![0usize; n];

    // Phase 1: rank `ones - 1` down to `0` by repeatedly removing the highest-energy `on` pixel.
    {
        let mut on = init_on.clone();
        let mut energy = init_energy.clone();
        for rank in (0..ones).rev() {
            let mut hi_idx = 0usize;
            let mut hi_val = f32::NEG_INFINITY;
            for (i, (&is_on, &e)) in on.iter().zip(&energy).enumerate() {
                if is_on && e > hi_val {
                    hi_val = e;
                    hi_idx = i;
                }
            }
            ranks[hi_idx] = rank;
            on[hi_idx] = false;
            add_energy(&mut energy, hi_idx, -1.0);
        }
    }

    // Phase 2: rank `ones` up to `n / 2 - 1` by repeatedly adding the lowest-energy `off` pixel.
    let half = n / 2;
    let mut on = init_on;
    let mut energy = init_energy;
    for rank in ones..half {
        let mut lo_idx = 0usize;
        let mut lo_val = f32::INFINITY;
        for (i, (&is_on, &e)) in on.iter().zip(&energy).enumerate() {
            if !is_on && e < lo_val {
                lo_val = e;
                lo_idx = i;
            }
        }
        ranks[lo_idx] = rank;
        on[lo_idx] = true;
        add_energy(&mut energy, lo_idx, 1.0);
    }

    // Phase 3: recompute energy with the remaining `off` pixels as sources, then rank `n / 2` to
    // `n - 1` by turning on the highest-energy `off` pixel.
    energy.fill(0.0);
    for (i, &is_on) in on.iter().enumerate() {
        if !is_on {
            add_energy(&mut energy, i, 1.0);
        }
    }
    for rank in half..n {
        let mut hi_idx = 0usize;
        let mut hi_val = f32::NEG_INFINITY;
        for (i, (&is_on, &e)) in on.iter().zip(&energy).enumerate() {
            if !is_on && e > hi_val {
                hi_val = e;
                hi_idx = i;
            }
        }
        ranks[hi_idx] = rank;
        on[hi_idx] = true;
        add_energy(&mut energy, hi_idx, -1.0);
    }

    ranks.into_iter().map(|r| ((r * 256) / n) as u8).collect()
}

/// Two independent void-and-cluster masks (`seed`, `seed + 1`), interleaved RG, row-major,
/// `2 * size * size` bytes; value = `floor(rank * 256 / size^2)`. Deterministic.
#[doc(hidden)]
pub fn generate_blue_noise(size: u32, seed: u64) -> Vec<u8> {
    let ch0 = generate_channel(size, seed);
    let ch1 = generate_channel(size, seed.wrapping_add(1));
    let mut out = Vec::with_capacity(ch0.len() * 2);
    for (r, g) in ch0.into_iter().zip(ch1) {
        out.push(r);
        out.push(g);
    }
    out
}

pub(crate) struct BlueNoise {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
}

impl BlueNoise {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-blue-noise"),
            size: wgpu::Extent3d { width: BLUE_NOISE_SIZE, height: BLUE_NOISE_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            BLUE_NOISE_RG8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BLUE_NOISE_SIZE * 2),
                rows_per_image: Some(BLUE_NOISE_SIZE),
            },
            wgpu::Extent3d { width: BLUE_NOISE_SIZE, height: BLUE_NOISE_SIZE, depth_or_array_layers: 1 },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self { _tex: tex, view }
    }

    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-blue-noise", crate::memory::texture_bytes(&self._tex))]
    }
}
