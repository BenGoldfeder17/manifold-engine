//! Deterministic cross-platform pseudo-random number generator and integer hashes.
//!
//! Manifold avoids OS/thread-dependent `rand` in world generation so identical seeds produce
//! bit-identical Euclidean and Non-Euclidean worlds on Windows, Linux, and Apple Silicon.
//! The exceptions are [`Rng::normal`], [`Rng::normal_with`] and [`Rng::exponential`]: they call
//! the host's `ln` / `cos`, so their values repeat on one machine but may differ in the last bit
//! between operating systems (the generator state they leave behind is identical everywhere).

/// Deterministic 64-bit SplitMix64 PRNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x9E37_79B9_7F4A_7C15 }
    }

    /// Fork an independent child stream mixed with `salt`.
    pub fn fork(&mut self, salt: u64) -> Self {
        Self::new(self.next_u64() ^ salt.wrapping_mul(0xBF58_476D_1CE4_E5B9))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * (1.0 / 16_777_216.0)
    }

    /// Uniform float in `[lo, hi)`.
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    /// Uniform integer in `0..upper` (returns 0 if `upper == 0`).
    pub fn below(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() % (upper as u64)) as usize
    }

    /// Uniform integer in `[lo, hi]` inclusive.
    pub fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        if hi <= lo {
            return lo;
        }
        let span = (i64::from(hi) - i64::from(lo) + 1) as u64;
        (i64::from(lo) + (self.next_u64() % span) as i64) as i32
    }

    /// True with probability `p` (`0.0..=1.0`).
    pub fn chance(&mut self, p: f32) -> bool {
        self.f32() < p
    }

    /// Fisher-Yates shuffle of a slice in place.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.below(i + 1);
            slice.swap(i, j);
        }
    }

    /// Standard normal draw (mean 0, standard deviation 1) by the Box-Muller transform. Always
    /// finite (magnitude at most about 5.8) and always consumes exactly two [`Rng::next_u32`]
    /// draws, so replays stay in step. Uses the host's `ln` / `cos`: repeatable on one machine,
    /// not promised bit-identical across operating systems.
    pub fn normal(&mut self) -> f32 {
        // `1 - f32()` lies in `(0, 1]`, so the logarithm is finite.
        let u1 = 1.0 - self.f32();
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// Normal draw with the given `mean` and `std_dev` (two draws, see [`Rng::normal`]).
    pub fn normal_with(&mut self, mean: f32, std_dev: f32) -> f32 {
        mean + std_dev * self.normal()
    }

    /// Exponential draw with rate `lambda` (mean `1 / lambda`), e.g. the wait until the next event
    /// of a process that fires `lambda` times per second. Never negative, always finite (at most
    /// about `16.6 / lambda`, capped at `f32::MAX` for a rate so small that this overflows), and
    /// always consumes exactly one [`Rng::next_u32`] draw. Returns `0.0` when `lambda` is not
    /// finite and positive. Uses the host's `ln` (see [`Rng::normal`]).
    pub fn exponential(&mut self, lambda: f32) -> f32 {
        let u = 1.0 - self.f32();
        if !(lambda.is_finite() && lambda > 0.0) {
            return 0.0;
        }
        // `u` is in `(0, 1]`, so `-ln(u)` is in `[0, 16.7)`; only a tiny rate can overflow.
        let x = -u.ln() / lambda;
        if x > 0.0 { x.min(f32::MAX) } else { 0.0 }
    }
}

/// 32-bit hash matching `hash_u32(a, b)` in `wgsl::prelude()` bit-for-bit.
pub const fn hash2(a: u32, b: u32) -> u32 {
    let bm = b.wrapping_mul(0x85EB_CA6B);
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ bm.rotate_left(13);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

/// Convenience 3-input 32-bit hash.
pub const fn hash3(a: u32, b: u32, c: u32) -> u32 {
    hash2(hash2(a, b), c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_i32_full_span_does_not_overflow() {
        let mut rng = Rng::new(42);
        let mut saw_neg = false;
        let mut saw_pos = false;
        for _ in 0..1000 {
            let v = rng.range_i32(i32::MIN, i32::MAX);
            saw_neg |= v < 0;
            saw_pos |= v > 0;
        }
        assert!(saw_neg && saw_pos);

        for _ in 0..1000 {
            let v = rng.range_i32(-2_000_000_000, 2_000_000_000);
            assert!((-2_000_000_000..=2_000_000_000).contains(&v));
        }
    }
}
