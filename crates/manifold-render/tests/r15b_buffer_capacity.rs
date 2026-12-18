//! R15b: GPU mesh buffer capacity query matches device storage limits and `MAX_FRAME_TRIS`.

use manifold_assets::MAX_FRAME_TRIS;
use manifold_render::{BackendPreference, create_headless_context_with_storage_limit, mesh_buffer_capacity};

#[test]
fn capacity_follows_the_device_limits() {
    const LIMIT: u64 = 128 << 20;
    let ctx = match create_headless_context_with_storage_limit(BackendPreference::Auto, LIMIT) {
        Ok(c) => c,
        Err(e) => {
            manifold_render::test_support::gpu_unavailable("GPU test", &e);
            return;
        }
    };
    assert_eq!(ctx.device.limits().max_storage_buffer_binding_size, LIMIT);
    let (nodes, tris) = mesh_buffer_capacity(&ctx.device);
    assert_eq!(nodes, (LIMIT as usize) / 32);
    assert_eq!(tris, ((LIMIT as usize) / 96).min(MAX_FRAME_TRIS));
    assert!(tris <= MAX_FRAME_TRIS);
}
