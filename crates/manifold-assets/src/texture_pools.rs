//! The registry's three texture pools (`256`, `1024` and `2048` classes) seen from a game: what
//! is in them ([`AssetRegistry::texture_pool_usage`], [`AssetRegistry::material_override_side`])
//! and what happens when one is full ([`TextureOverflow`]).
//!
//! Mesh textures and material overrides share each class: one layer capacity per class
//! ([`AssetRegistry::set_large_texture_capacity`], [`AssetRegistry::set_huge_texture_capacity`])
//! and one byte budget over all three ([`AssetRegistry::set_texture_budget`]). An override takes
//! three layers of its class (albedo, normal, ORM). Whoever registers first gets the room, so
//! raise the limits before adding meshes and overrides, or register in priority order.

use crate::mesh_texture::{MeshTexClass, mesh_tex_class};
use crate::starter::{AssetRegistry, MAX_MESH_TEXTURE_LAYERS};

/// What a `1024x1024` or `2048x2048` layer added from game code does when its class array is at
/// capacity or [`AssetRegistry::texture_budget`] is used up
/// ([`AssetRegistry::set_texture_overflow`]). Applies to
/// [`AssetRegistry::add_large_texture_layer`], [`AssetRegistry::add_huge_texture_layer`] and
/// [`AssetRegistry::set_material_override`]. Meshes ([`AssetRegistry::add_mesh`]) and files loaded
/// from the assets folder always demote with a warning, so a level never fails to load over a
/// texture size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TextureOverflow {
    /// Store the picture one class smaller (`2048` -> `1024` -> `256`) with a warning in
    /// [`AssetRegistry::warnings`] and return `Ok`.
    #[default]
    Demote,
    /// Return `Err` naming the limit and its setter; the registry is unchanged.
    Error,
}

/// Layers of one texture-pool class ([`TexturePoolUsage`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TextureClassUsage {
    /// Layers owned by meshes and by `add_*_texture_layer` calls.
    pub mesh_layers: usize,
    /// Layers owned by material overrides (three per overridden slot; freed triples stay
    /// allocated for reuse and are counted).
    pub override_layers: usize,
    /// Most layers the class holds, meshes and overrides together.
    pub capacity: usize,
}

impl TextureClassUsage {
    /// Layers in use (`mesh_layers + override_layers`).
    pub fn used(&self) -> usize {
        self.mesh_layers + self.override_layers
    }

    /// Layers still free by capacity alone (the byte budget may allow fewer).
    pub fn free(&self) -> usize {
        self.capacity.saturating_sub(self.used())
    }
}

/// Snapshot of the registry's texture pools ([`AssetRegistry::texture_pool_usage`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TexturePoolUsage {
    /// `256x256` class (capacity [`MAX_MESH_TEXTURE_LAYERS`]; overrides take at most
    /// [`crate::MAX_CUSTOM_PBR_LAYERS`] of it).
    pub standard: TextureClassUsage,
    /// `1024x1024` class (capacity [`AssetRegistry::large_texture_capacity`]).
    pub large: TextureClassUsage,
    /// `2048x2048` class (capacity [`AssetRegistry::huge_texture_capacity`]).
    pub huge: TextureClassUsage,
    /// Bytes held across all classes including mip chains ([`AssetRegistry::texture_bytes`]).
    pub bytes: u64,
    /// The byte budget those count against ([`AssetRegistry::texture_budget`]).
    pub budget: u64,
}

impl AssetRegistry {
    /// Policy for a full `1024` / `2048` class (default [`TextureOverflow::Demote`]).
    pub fn texture_overflow(&self) -> TextureOverflow {
        self.texture_overflow
    }

    /// Choose what [`AssetRegistry::add_large_texture_layer`],
    /// [`AssetRegistry::add_huge_texture_layer`] (and their `_of_kind` forms) and
    /// [`AssetRegistry::set_material_override`] do from now on when the picture's class is full:
    /// demote with a warning (default) or return an error. The policy is part of the registry and
    /// is cloned with it.
    pub fn set_texture_overflow(&mut self, overflow: TextureOverflow) {
        self.texture_overflow = overflow;
    }

    /// [`AssetRegistry::add_large_texture_layer`] that never demotes: `Err` (nothing stored) when
    /// the `1024` array is at capacity or the texture budget is used up, whatever
    /// [`AssetRegistry::texture_overflow`] says. `Ok` always carries a large-layer word.
    pub fn try_add_large_texture_layer(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        self.add_large_texture_layer_with(rgba, crate::MeshLayerKind::Colour, TextureOverflow::Error)
    }

    /// [`AssetRegistry::add_huge_texture_layer`] that never demotes: `Err` (nothing stored) when
    /// the `2048` array is at capacity or the texture budget is used up. `Ok` always carries a
    /// huge-layer word.
    pub fn try_add_huge_texture_layer(&mut self, rgba: Vec<u8>) -> Result<u32, String> {
        self.add_huge_texture_layer_with(rgba, crate::MeshLayerKind::Colour, TextureOverflow::Error)
    }

    /// Side in texels (`256`, `1024` or `2048`) at which material `slot`'s override is stored:
    /// smaller than the images given when the override was demoted. `None` without an override.
    pub fn material_override_side(&self, slot: u8) -> Option<u32> {
        mesh_tex_class(self.custom_pbr_slots[slot as usize]).map(MeshTexClass::side)
    }

    /// How full each texture-pool class is, meshes and material overrides counted apart, and the
    /// bytes held against the budget.
    pub fn texture_pool_usage(&self) -> TexturePoolUsage {
        TexturePoolUsage {
            standard: TextureClassUsage {
                mesh_layers: self.mesh_textures.len(),
                override_layers: self.custom_pbr_layers.len(),
                capacity: MAX_MESH_TEXTURE_LAYERS,
            },
            large: TextureClassUsage {
                mesh_layers: self.large_mesh_textures.len(),
                override_layers: self.custom_pbr_large_layers.len(),
                capacity: self.large_texture_capacity(),
            },
            huge: TextureClassUsage {
                mesh_layers: self.huge_mesh_textures.len(),
                override_layers: self.custom_pbr_huge_layers.len(),
                capacity: self.huge_texture_capacity(),
            },
            bytes: self.texture_bytes(),
            budget: self.texture_budget(),
        }
    }
}
