//! The issue regression tests of `manifold-cli` that render on the GPU (headless contexts, scripted
//! shots, or a `manifold shot` subprocess), one module per issue test, in one test binary: `cargo
//! fmt` hands every test target's root file to rustfmt on one command line, and Windows caps a
//! command line at 32,767 characters. Every test takes [`gpu_lock`] first, so the tests of this
//! binary run one at a time. The lock covers only this binary: the older GPU test files directly
//! under `tests/` have no lock and run their tests on parallel threads.

use std::sync::{Mutex, MutexGuard};

static GPU: Mutex<()> = Mutex::new(());

/// Serialises the tests of this binary on the GPU. A test that failed while holding the lock
/// leaves it poisoned; the next test takes it all the same.
pub fn gpu_lock() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

mod issue_113_quality_medium;
mod issue_118_sharpness_order;
