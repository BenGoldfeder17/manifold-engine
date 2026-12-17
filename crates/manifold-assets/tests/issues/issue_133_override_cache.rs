//! Issue #133: generated material overrides were rebuilt on the CPU at every start. With
//! `OverrideCache` the bake runs once per key and later starts read the stored images back;
//! damaged or foreign files fall back to the bake and are rewritten.

use manifold_assets::{
    AssetRegistry, AtlasImage, GAME_MATERIAL_FIRST, MaterialOverride, NormalConvention, OverrideCache,
};
use std::cell::Cell;
use std::fs;
use std::path::PathBuf;

fn temp_cache(tag: &str) -> (OverrideCache, PathBuf) {
    let dir = std::env::temp_dir().join(format!("manifold_issue133_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    (OverrideCache::new(&dir), dir)
}

/// A cheap stand-in for a game's texture generator: a value-noise-like pattern from `seed`.
fn paint(side: u32, seed: u32) -> AtlasImage {
    let mut rgba = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let h = (x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA6B) ^ seed).wrapping_mul(0xC2B2_AE35);
            rgba.extend_from_slice(&[(h >> 24) as u8, (h >> 16) as u8, (h >> 8) as u8, 255]);
        }
    }
    AtlasImage { width: side, height: side, rgba }
}

/// An override with every field away from its default.
fn full_override(side: u32) -> MaterialOverride {
    MaterialOverride::gl_upright(paint(side, 1))
        .with_normal(paint(side, 2))
        .with_orm(paint(side / 2, 3))
        .with_emissive([0.25, 0.5, 2.0], 3.5)
        .with_world_uv(6.0)
        .with_macro_strength(0.375)
        .with_anti_tiling(0.625)
        .with_scroll([0.75, -1.5])
        .with_macro_hue(0.125)
        .with_triplanar(true)
}

#[test]
fn keys_are_stable_and_separate_their_parts() {
    // FNV-1a 64 of nothing, and a fixed value that must never change between releases (cache
    // files written by one build stay valid for the next).
    assert_eq!(OverrideCache::key(&[]), 0xCBF2_9CE4_8422_2325);
    let k = OverrideCache::key(&[b"ground v1", &7u64.to_le_bytes(), &1024u32.to_le_bytes()]);
    assert_eq!(k, OverrideCache::key(&[b"ground v1", &7u64.to_le_bytes(), &1024u32.to_le_bytes()]));
    assert_ne!(k, OverrideCache::key(&[b"ground v2", &7u64.to_le_bytes(), &1024u32.to_le_bytes()]));
    assert_ne!(k, OverrideCache::key(&[b"ground v1", &8u64.to_le_bytes(), &1024u32.to_le_bytes()]));
    assert_ne!(OverrideCache::key(&[b"ab", b"c"]), OverrideCache::key(&[b"a", b"bc"]));
    assert_ne!(OverrideCache::key(&[b"abc"]), OverrideCache::key(&[b"abc", b""]));
    let assets = PathBuf::from("some").join("assets");
    assert_eq!(OverrideCache::in_assets_dir(&assets).dir(), assets.join(".cache").join("overrides"));
}

#[test]
fn every_field_survives_a_round_trip() {
    let (cache, dir) = temp_cache("round_trip");
    assert!(cache.load(1).is_none(), "an empty cache has nothing");
    let o = full_override(64);
    cache.store(1, &o).unwrap();
    assert_eq!(cache.load(1).as_ref(), Some(&o));
    assert!(cache.path(1).ends_with("0000000000000001.mfo"));

    // Without the optional maps, and with the default conventions.
    let plain = MaterialOverride::new(paint(16, 9));
    assert_eq!(plain.normal_convention, NormalConvention::DirectX);
    cache.store(2, &plain).unwrap();
    assert_eq!(cache.load(2), Some(plain));
    // Storing again replaces the entry; other keys are untouched.
    let other = MaterialOverride::new(paint(32, 10)).with_scale(0.5);
    cache.store(1, &other).unwrap();
    assert_eq!(cache.load(1), Some(other));
    assert!(cache.load(3).is_none());
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2, "no temporary files are left behind");

    // An image that does not match its size is refused, and nothing is written for it.
    let mut bad = MaterialOverride::new(paint(8, 1));
    bad.albedo.rgba.pop();
    assert!(cache.store(4, &bad).unwrap_err().contains("expected 256"));
    assert!(!cache.path(4).exists());

    assert_eq!(cache.clear().unwrap(), 2);
    assert!(cache.load(1).is_none());
    assert_eq!(cache.clear().unwrap(), 0);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(cache.clear().unwrap(), 0, "a missing folder is not an error");
}

#[test]
fn the_bake_runs_once_and_the_second_start_gets_the_same_bytes() {
    let (cache, dir) = temp_cache("once");
    let key = OverrideCache::key(&[b"full v1", &256u32.to_le_bytes()]);
    let bakes = Cell::new(0);
    let slot = GAME_MATERIAL_FIRST + 3;
    let start = |bakes: &Cell<u32>| {
        // One game start: a fresh registry, the same call.
        let mut reg = AssetRegistry::builtin_starter();
        let hit = reg
            .set_material_override_cached(slot, &cache, key, || {
                bakes.set(bakes.get() + 1);
                full_override(256)
            })
            .unwrap();
        (reg, hit)
    };
    let (first, hit1) = start(&bakes);
    let (second, hit2) = start(&bakes);
    assert_eq!((hit1, hit2, bakes.get()), (false, true, 1));
    assert!(first.warnings.is_empty() && second.warnings.is_empty());
    assert_eq!(first.custom_pbr_layers, second.custom_pbr_layers, "the cached start draws the same texels");
    assert_eq!(first.custom_pbr_layout[slot as usize], second.custom_pbr_layout[slot as usize]);
    assert_eq!(first.custom_pbr_emissive[slot as usize], second.custom_pbr_emissive[slot as usize]);
    assert_eq!(first.custom_pbr_scale[slot as usize], second.custom_pbr_scale[slot as usize]);

    // Another key bakes again.
    let mut reg = AssetRegistry::builtin_starter();
    let hit = reg
        .set_material_override_cached(slot, &cache, key ^ 1, || {
            bakes.set(bakes.get() + 1);
            full_override(256)
        })
        .unwrap();
    assert_eq!((hit, bakes.get()), (false, 2));

    // An override the registry refuses is still an error (and nothing is set).
    let mut reg = AssetRegistry::builtin_starter();
    let err = reg.set_material_override_cached(255, &cache, key, || full_override(256)).unwrap_err();
    assert!(err.contains("sky"), "{err}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_override_the_registry_refuses_is_never_cached() {
    let (cache, dir) = temp_cache("refused");
    let (key, slot) = (77u64, GAME_MATERIAL_FIRST + 1);
    let bakes = Cell::new(0);
    // A generator bug: an image two cells wide on a slot without world_uv.
    let mut reg = AssetRegistry::builtin_starter();
    let err = reg
        .set_material_override_cached(slot, &cache, key, || {
            bakes.set(bakes.get() + 1);
            MaterialOverride::new(paint(16, 4)).with_scale(2.0)
        })
        .unwrap_err();
    assert!(err.contains("scale"), "{err}");
    assert_eq!(reg.custom_pbr_slots[slot as usize], u32::MAX, "nothing was set");
    assert!(!cache.path(key).exists() && cache.load(key).is_none(), "the refused bake was cached");

    // Once the generator is fixed, the same key bakes again (instead of repeating the error from
    // the cache), and that bake is the one stored.
    let fixed = || {
        bakes.set(bakes.get() + 1);
        MaterialOverride::new(paint(16, 4)).with_scale(0.5)
    };
    assert!(!reg.set_material_override_cached(slot, &cache, key, fixed).unwrap());
    assert_eq!(bakes.get(), 2);
    let mut next_start = AssetRegistry::builtin_starter();
    assert!(next_start.set_material_override_cached(slot, &cache, key, fixed).unwrap());
    assert_eq!(bakes.get(), 2);
    assert_eq!(next_start.custom_pbr_scale[slot as usize], 0.5);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn damaged_and_foreign_files_fall_back_to_the_bake_and_are_rewritten() {
    let (cache, dir) = temp_cache("damaged");
    let key = 0xABCD_EF01_2345_6789u64;
    let o = full_override(32);
    cache.store(key, &o).unwrap();
    let good = fs::read(cache.path(key)).unwrap();

    let mut flipped = good.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 0x40;
    let mut wrong_version = good.clone();
    wrong_version[4] = wrong_version[4].wrapping_add(1);
    let mut wrong_magic = good.clone();
    wrong_magic[0] = b'X';
    // A header that claims 100000 x 100000 texels (40 GB) with nothing behind it.
    let mut forged = good[..16 + 4 * 10 + 3].to_vec();
    forged.push(1);
    forged.extend_from_slice(&100_000u32.to_le_bytes());
    forged.extend_from_slice(&100_000u32.to_le_bytes());
    forged.extend_from_slice(&[0u8; 8]);
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("seven bytes", good[..7].to_vec()),
        ("truncated", good[..good.len() - 100].to_vec()),
        ("one byte short", good[..good.len() - 1].to_vec()),
        ("trailing byte", [good.clone(), vec![0]].concat()),
        ("flipped bit", flipped),
        ("wrong version", wrong_version),
        ("wrong magic", wrong_magic),
        ("forged size", forged),
    ];
    for (name, bytes) in cases {
        fs::write(cache.path(key), &bytes).unwrap();
        assert!(cache.load(key).is_none(), "{name}: a damaged file was accepted");
        let baked = Cell::new(false);
        let (got, hit, problem) = cache.get_or_bake(key, || {
            baked.set(true);
            o.clone()
        });
        assert!(baked.get() && !hit && problem.is_none(), "{name}");
        assert_eq!(got, o, "{name}");
        assert_eq!(fs::read(cache.path(key)).unwrap(), good, "{name}: the file was not rewritten");
    }

    // A file copied under another key's name is not that key's entry.
    fs::copy(cache.path(key), cache.path(key + 1)).unwrap();
    assert!(cache.load(key + 1).is_none());
    assert_eq!(cache.load(key), Some(o));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_cache_folder_that_cannot_be_written_only_costs_the_bake() {
    // The "folder" is a file, so creating it fails on every platform.
    let (_, dir) = temp_cache("readonly");
    fs::create_dir_all(&dir).unwrap();
    let blocker = dir.join("not_a_folder");
    fs::write(&blocker, b"x").unwrap();
    let cache = OverrideCache::new(&blocker);
    let mut reg = AssetRegistry::builtin_starter();
    for _ in 0..2 {
        let hit = reg
            .set_material_override_cached(GAME_MATERIAL_FIRST, &cache, 5, || MaterialOverride::new(paint(8, 1)))
            .unwrap();
        assert!(!hit);
    }
    assert_ne!(reg.custom_pbr_slots[GAME_MATERIAL_FIRST as usize], u32::MAX);
    assert_eq!(reg.warnings.iter().filter(|w| w.contains("override cache")).count(), 2, "{:?}", reg.warnings);
    let _ = fs::remove_dir_all(&dir);
}

/// A map wider than the cache stores (4096) is drawn as usual but not written, and each start
/// says so: before, such a file was written on every start and never read back, silently.
#[test]
fn a_map_too_large_for_the_cache_is_drawn_and_reported() {
    let (cache, dir) = temp_cache("too_large");
    let wide = AtlasImage { width: 4100, height: 2, rgba: vec![128; 4100 * 2 * 4] };
    let bakes = Cell::new(0);
    for start in 1..=2 {
        let mut reg = AssetRegistry::builtin_starter();
        let hit = reg
            .set_material_override_cached(GAME_MATERIAL_FIRST, &cache, 9, || {
                bakes.set(bakes.get() + 1);
                MaterialOverride::new(wide.clone())
            })
            .unwrap();
        assert!(!hit && bakes.get() == start);
        assert_ne!(reg.custom_pbr_slots[GAME_MATERIAL_FIRST as usize], u32::MAX, "the override is set");
        let notes: Vec<_> = reg.warnings.iter().filter(|w| w.contains("override cache")).collect();
        assert!(notes.len() == 1 && notes[0].contains("4100x2") && notes[0].contains("not cached"), "{notes:?}");
        assert!(!cache.path(9).exists());
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Measured before / after for the report: three `1024x1024` maps for each of four ground slots,
/// painted by a generator against read back from the cache. `cargo test -p manifold-assets
/// --test issues -- --ignored --nocapture issue_133_override_cache::`.
#[test]
#[ignore = "timing printout"]
fn bench_cached_start_against_bake() {
    let (cache, dir) = temp_cache("bench");
    // A generator with real per-texel work (four octaves of hashed value noise per channel).
    let generate = |seed: u32| {
        let side = 1024u32;
        let map = |salt: u32| {
            let mut rgba = Vec::with_capacity((side * side * 4) as usize);
            for y in 0..side {
                for x in 0..side {
                    let mut px = [0u8; 4];
                    for (c, out) in px.iter_mut().enumerate() {
                        let mut v = 0.0f32;
                        for o in 0..4u32 {
                            let (fx, fy) = (x as f32 / (64 >> o) as f32, y as f32 / (64 >> o) as f32);
                            let h = |ix: u32, iy: u32| {
                                let k = (ix.wrapping_mul(0x9E37_79B1)
                                    ^ iy.wrapping_mul(0x85EB_CA6B)
                                    ^ seed
                                    ^ salt
                                    ^ c as u32)
                                    .wrapping_mul(0xC2B2_AE35);
                                (k >> 8) as f32 / 16_777_216.0
                            };
                            let (ix, iy) = (fx as u32, fy as u32);
                            let (tx, ty) = (fx.fract(), fy.fract());
                            let a = h(ix, iy) + (h(ix + 1, iy) - h(ix, iy)) * tx;
                            let b = h(ix, iy + 1) + (h(ix + 1, iy + 1) - h(ix, iy + 1)) * tx;
                            v += (a + (b - a) * ty) / (1 << (o + 1)) as f32;
                        }
                        *out = (v * 255.0) as u8;
                    }
                    px[3] = 255;
                    rgba.extend_from_slice(&px);
                }
            }
            AtlasImage { width: side, height: side, rgba }
        };
        MaterialOverride::new(map(1)).with_normal(map(2)).with_orm(map(3)).with_world_uv(4.0)
    };
    let run = |label: &str| {
        let t = std::time::Instant::now();
        let mut reg = AssetRegistry::builtin_starter();
        let mut hits = 0;
        for k in 0..4u8 {
            let key = OverrideCache::key(&[b"bench", &[k]]);
            hits += u32::from(
                reg.set_material_override_cached(GAME_MATERIAL_FIRST + k, &cache, key, || generate(k as u32)).unwrap(),
            );
        }
        eprintln!(
            "{label}: {:.1} ms for 4 overrides of 3 x 1024x1024 ({hits} cache hits)",
            t.elapsed().as_secs_f64() * 1e3
        );
    };
    run("first start (bake + store)");
    run("second start (cache)");
    run("third start (cache)");
    // Where a cached start spends its time: reading the files back, and the registry's own copy
    // into its texture layers (which a bake pays as well).
    let t = std::time::Instant::now();
    let loaded: Vec<MaterialOverride> =
        (0..4u8).map(|k| cache.load(OverrideCache::key(&[b"bench", &[k]])).expect("cached")).collect();
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    let mut reg = AssetRegistry::builtin_starter();
    for (k, o) in loaded.into_iter().enumerate() {
        reg.set_material_override(GAME_MATERIAL_FIRST + k as u8, o).unwrap();
    }
    eprintln!("of which: cache.load {load_ms:.1} ms, set_material_override {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let _ = fs::remove_dir_all(&dir);
}
