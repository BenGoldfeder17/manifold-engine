//! Per-cell mesh instance run table texture (`t_cell_runs`: G-buffer binding 10, light binding 29),
//! followed in the same texture by the nodes of the per-cell instance BVHs (`cell_tlas`).

use bytemuck::cast_slice;
use manifold_assets::GpuMeshInst;

/// Texels per row of the cell-run table (`t_cell_runs`; cell `c` at `(c % 256, c / 256)`).
pub(crate) const CELL_RUNS_WIDTH: u32 = 256;
/// `z` of a cell without instances: `f32::NEG_INFINITY.to_bits()`.
pub(crate) const CELL_RUN_NO_TOP: u32 = 0xFF80_0000;

/// Build one texel per cell (`rows * CELL_RUNS_WIDTH` entries, `rows = cell_count.div_ceil(256).max(1).min(max_rows)`).
///
/// `sorted` is the instance list exactly as uploaded (`sort_instances_by_cell` order, after
/// `InstancePrep::prepare`). Each cell holds `[first, count, top_bits, 0]`; a cell without instances
/// holds `[0, 0, CELL_RUN_NO_TOP, 0]`. The fourth word is filled in afterwards by
/// [`append_cell_tlas`] for cells with an instance BVH (0 = none: the run is scanned linearly). Instances whose `cell >= cell_count` and cells beyond the
/// capped table are ignored. `top` is the max of `cell_aabb_max[2]` over the run; any non-finite
/// value makes it `f32::INFINITY` so that cell is never skipped by height.
pub(crate) fn build_cell_runs(sorted: &[GpuMeshInst], cell_count: u32, max_rows: u32, out: &mut Vec<[u32; 4]>) {
    let rows = cell_count.div_ceil(CELL_RUNS_WIDTH).max(1).min(max_rows.max(1));
    let cap = (rows as usize) * (CELL_RUNS_WIDTH as usize);
    out.clear();
    out.resize(cap, [0, 0, CELL_RUN_NO_TOP, 0]);
    let limit = (cell_count as usize).min(cap);
    if limit == 0 || sorted.is_empty() {
        return;
    }

    let mut i = 0usize;
    while i < sorted.len() {
        let cell = sorted[i].cell as usize;
        let first = i as u32;
        let mut count = 0u32;
        let mut top = f32::NEG_INFINITY;
        while i < sorted.len() && sorted[i].cell as usize == cell {
            let z = sorted[i].cell_aabb_max[2];
            if !z.is_finite() {
                top = f32::INFINITY;
            } else if top < z {
                top = z;
            }
            count += 1;
            i += 1;
        }
        if cell < limit {
            if out[cell][1] == 0 {
                out[cell] = [first, count, top.to_bits(), 0];
            } else {
                debug_assert!(false, "build_cell_runs: non-contiguous run for cell {cell}");
            }
        }
    }
}

/// Append the instance-BVH nodes of `tlas` to the run table `out` (as built by
/// [`build_cell_runs`] for `cell_count` cells) and point each tree's cell at its root: two texels
/// per node after the cell rows, `[min.xyz bits, leaf_info]` and `[max.xyz bits, miss_skip]`, the
/// table padded to whole rows. Node references (a cell's fourth word, `miss_skip`) are texel
/// indices into the whole texture, `0` meaning none (texel 0 is cell 0's entry, never a node), and
/// an inner node's first child is the node after it (`+ 2` texels). Returns `false`, leaving `out`
/// as it was, when the nodes do not fit in `max_rows` rows: every run is then scanned linearly.
pub(crate) fn append_cell_tlas(
    out: &mut Vec<[u32; 4]>,
    tlas: &crate::cell_tlas::CellTlas,
    cell_count: u32,
    max_rows: u32,
) -> bool {
    let nodes = tlas.nodes();
    if nodes.is_empty() {
        return true;
    }
    let width = CELL_RUNS_WIDTH as usize;
    let base = out.len();
    debug_assert_eq!(base % width, 0);
    let total = (base + nodes.len() * 2).div_ceil(width) * width;
    if total / width > max_rows.max(1) as usize || total > u32::MAX as usize {
        return false;
    }
    let texel_of = |node: u32| if node == crate::cell_tlas::TLAS_NONE { 0 } else { (base + node as usize * 2) as u32 };
    out.reserve(total - base);
    for n in nodes {
        let lo = n.aabb_min.map(f32::to_bits);
        let hi = n.aabb_max.map(f32::to_bits);
        out.push([lo[0], lo[1], lo[2], n.leaf_info]);
        out.push([hi[0], hi[1], hi[2], texel_of(n.miss_skip)]);
    }
    out.resize(total, [0; 4]);
    let limit = (cell_count as usize).min(base);
    for &(cell, root) in tlas.roots() {
        if (cell as usize) < limit && out[cell as usize][1] != 0 {
            out[cell as usize][3] = texel_of(root);
        }
    }
    true
}

pub(crate) struct CellRuns {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    rows: u32,
    cpu: Vec<[u32; 4]>,
    scratch: Vec<[u32; 4]>,
    scan_all: bool,
    tlas: crate::cell_tlas::CellTlas,
}

impl CellRuns {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("manifold-cell-runs"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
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
            &[0u8; 16],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            tex,
            view,
            rows: 0,
            cpu: Vec::new(),
            scratch: Vec::new(),
            scan_all: false,
            tlas: crate::cell_tlas::CellTlas::default(),
        }
    }

    pub(crate) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Build this frame's per-cell instance BVHs over `sorted` (instances sorted by cell) and
    /// reorder the instances of the cells that get one, and `order` with them. Call it before
    /// anything that records positions in the sorted list, and before [`CellRuns::update`].
    pub(crate) fn build_tlas(&mut self, sorted: &mut [GpuMeshInst], order: &mut [usize]) {
        self.tlas.build(sorted, order);
    }

    /// `(frames whose trees were rebuilt, frames that reused them)`.
    pub(crate) fn tlas_counts(&self) -> (u64, u64) {
        (self.tlas.builds, self.tlas.reuses)
    }

    pub(crate) fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        insts: &[GpuMeshInst],
        cell_count: u32,
    ) {
        if insts.is_empty() {
            return;
        }
        let max_rows = device.limits().max_texture_dimension_2d.max(1);
        build_cell_runs(insts, cell_count, max_rows, &mut self.scratch);
        if self.scan_all {
            let inf_bits = f32::INFINITY.to_bits();
            let mut cursor = 0usize;
            for (c, entry) in self.scratch.iter_mut().enumerate() {
                while cursor < insts.len() && (insts[cursor].cell as usize) < c {
                    cursor += 1;
                }
                let count = entry[1].max(1);
                *entry = [cursor as u32, count, inf_bits, 0];
            }
        } else {
            append_cell_tlas(&mut self.scratch, &self.tlas, cell_count, max_rows);
        }

        let need_rows = (self.scratch.len() as u32) / CELL_RUNS_WIDTH;
        if need_rows > self.rows {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("manifold-cell-runs"),
                size: wgpu::Extent3d { width: CELL_RUNS_WIDTH, height: need_rows, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.tex = tex;
            self.rows = need_rows;
            self.cpu.clear();
        }
        if self.scratch == self.cpu {
            return;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            cast_slice(&self.scratch),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(CELL_RUNS_WIDTH * 16),
                rows_per_image: Some(need_rows),
            },
            wgpu::Extent3d { width: CELL_RUNS_WIDTH, height: need_rows, depth_or_array_layers: 1 },
        );
        std::mem::swap(&mut self.scratch, &mut self.cpu);
    }

    /// List every texture and buffer this module creates, with `memory::texture_bytes` /
    /// `Buffer::size()`; `Renderer::memory_report` collects them.
    pub(crate) fn memory_entries(&self) -> Vec<(&'static str, u64)> {
        vec![("manifold-cell-runs", crate::memory::texture_bytes(&self.tex))]
    }
}

impl crate::Renderer {
    /// Test-only mode: populate every cell-run entry with the binary-search start, count >= 1, and
    /// `+inf` top so every cell is scanned unconditionally (reproducing the pre-R40 walk).
    #[doc(hidden)]
    pub fn set_cell_runs_scan_all(&mut self, on: bool) {
        self.cell_runs.scan_all = on;
        self.cell_runs.cpu.clear();
    }

    /// Test and measurement hook: `false` turns the per-cell instance BVHs off, so every cell's
    /// instances are scanned linearly as before they existed (default `true`).
    #[doc(hidden)]
    pub fn set_cell_tlas_enabled(&mut self, on: bool) {
        self.cell_runs.tlas.set_enabled(on);
        self.cell_runs.cpu.clear();
    }

    /// `(frames whose per-cell instance BVHs were rebuilt, frames that reused the last ones)`.
    #[doc(hidden)]
    pub fn cell_tlas_counts(&self) -> (u64, u64) {
        self.cell_runs.tlas_counts()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use manifold_core::Rng;

    fn make_inst(cell: u32, top_z: f32) -> GpuMeshInst {
        GpuMeshInst { cell, cell_aabb_max: [1.0, 1.0, top_z], ..GpuMeshInst::zeroed() }
    }

    #[test]
    fn runs_match_the_binary_search() {
        let mut rng = Rng::new(0x40_CE11_5EED);
        let mut sorted = Vec::new();
        let mut out = Vec::new();
        for _case in 0..200 {
            let cell_count = 1 + (rng.next_u32() % 300);
            let mut raw = Vec::new();
            for c in 0..cell_count + 5 {
                if rng.next_u32().is_multiple_of(3) {
                    continue;
                }
                let n = rng.next_u32() % 41;
                for _ in 0..n {
                    let top = rng.f32() * 12.0 - 2.0;
                    raw.push(make_inst(c, top));
                }
            }
            // Shuffle before sorting with the renderer's own sort_instances_by_cell.
            for i in (1..raw.len()).rev() {
                let j = (rng.next_u32() as usize) % (i + 1);
                raw.swap(i, j);
            }
            crate::sort_instances_by_cell(&raw, &mut sorted);
            build_cell_runs(&sorted, cell_count, 16_384, &mut out);
            let expected_len = (cell_count.div_ceil(CELL_RUNS_WIDTH) * CELL_RUNS_WIDTH) as usize;
            assert_eq!(out.len(), expected_len);

            for c in 0..cell_count {
                let first = sorted.partition_point(|i| i.cell < c);
                let end = sorted.partition_point(|i| i.cell <= c);
                let count = (end - first) as u32;
                let entry = out[c as usize];
                if count == 0 {
                    assert_eq!(entry, [0, 0, CELL_RUN_NO_TOP, 0], "empty cell {c}");
                } else {
                    let max_top =
                        sorted[first..end].iter().map(|i| i.cell_aabb_max[2]).fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(entry, [first as u32, count, max_top.to_bits(), 0], "cell {c}");
                }
            }
            for entry in out.iter().skip(cell_count as usize) {
                assert_eq!(*entry, [0, 0, CELL_RUN_NO_TOP, 0]);
            }
        }
    }

    #[test]
    fn non_finite_tops_never_skip() {
        let insts = [
            make_inst(0, 1.5),
            make_inst(0, f32::NAN),
            make_inst(0, 2.0),
            make_inst(1, f32::NEG_INFINITY),
        ];
        let mut out = Vec::new();
        build_cell_runs(&insts, 4, 16_384, &mut out);
        assert_eq!(out[0], [0, 3, f32::INFINITY.to_bits(), 0]);
        assert_eq!(out[1], [3, 1, f32::INFINITY.to_bits(), 0]);
        assert_eq!(out[2], [0, 0, CELL_RUN_NO_TOP, 0]);
    }

    #[test]
    fn one_row_for_a_tiny_world() {
        let mut out = Vec::new();
        build_cell_runs(&[], 1, 16_384, &mut out);
        assert_eq!(out.len(), CELL_RUNS_WIDTH as usize);
        assert!(out.iter().all(|&e| e == [0, 0, CELL_RUN_NO_TOP, 0]));

        build_cell_runs(&[], 0, 16_384, &mut out);
        assert_eq!(out.len(), CELL_RUNS_WIDTH as usize);
        assert!(out.iter().all(|&e| e == [0, 0, CELL_RUN_NO_TOP, 0]));
    }

    #[test]
    fn rows_are_capped() {
        let insts = [
            make_inst(10, 2.5),
            make_inst(1023, 3.5),
            make_inst(1024, 9.0),
            make_inst(1999, 8.0),
        ];
        let mut out = Vec::new();
        build_cell_runs(&insts, 2000, 4, &mut out);
        assert_eq!(out.len(), 1024);
        assert_eq!(out[10], [0, 1, 2.5f32.to_bits(), 0]);
        assert_eq!(out[1023], [1, 1, 3.5f32.to_bits(), 0]);
    }
}
