//! Per-frame mesh instance preparation hook (stage-0 stub; filled by R72b for cutout-level selection).

#![allow(dead_code)] // stage-0 stub: R72b reads InstanceCtx and fills prepare

use crate::{RenderConfig, ShadingModel};
use manifold_assets::{GpuMeshInst, MeshGpuFrame};
use manifold_core::view::Camera;
use manifold_core::world::World;

#[allow(dead_code)] // read by stage-A hooks
pub(crate) struct InstanceCtx<'a> {
    pub camera: Camera,
    pub config: RenderConfig,
    pub shading: ShadingModel,
    pub render_size: (u32, u32),
    pub output_size: (u32, u32),
    pub world: Option<&'a World>,
    pub frame: &'a MeshGpuFrame,
    pub large_tex_size: u32,
    pub reset: bool,
}

#[derive(Default)]
pub(crate) struct InstancePrep {}

impl InstancePrep {
    pub(crate) fn prepare(&mut self, _insts: &mut [GpuMeshInst], _ctx: &InstanceCtx<'_>) {}
}
