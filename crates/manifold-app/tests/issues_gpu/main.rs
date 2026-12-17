//! The issue regression tests of `manifold-app` that render on the GPU (headless contexts, scripted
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

mod issue_118_physical_defaults;
mod issue_118_sharpening_switch;
mod issue_119_active_shading;
mod issue_121_backdrop_shot;
mod issue_123_shot_timings;
mod issue_158_shot_flags;
