//! Bookkeeping of the registry-wide mesh material table: identical records share one entry, and an
//! entry no mesh uses any more is handed out again.
//!
//! The table itself stays the public `AssetRegistry::mesh_materials` list; this keeps, beside it,
//! how many registered meshes use each entry. Entries the bookkeeping did not hand out (entry 0,
//! and records a game pushed into the list itself) are pinned: never shared, freed or reused.

use crate::mesh_material::{GpuMeshMaterial, MESH_MATERIAL_COUNT};
use std::collections::{BTreeSet, HashMap};

/// Use count marking an entry the bookkeeping does not own.
const PINNED: u32 = u32::MAX;

type Key = [u8; std::mem::size_of::<GpuMeshMaterial>()];

fn key(gpu: &GpuMeshMaterial) -> Key {
    let mut k: Key = [0; std::mem::size_of::<GpuMeshMaterial>()];
    k.copy_from_slice(bytemuck::bytes_of(gpu));
    k
}

#[derive(Clone, Debug, Default)]
pub(crate) struct MeshMaterialSlots {
    /// Per table entry: how many material slots of registered meshes name it (`PINNED` = not ours).
    refs: Vec<u32>,
    /// Record bytes -> entry holding them. Only looked up, never iterated.
    lookup: HashMap<Key, u16>,
    /// Entries whose last user went away, lowest id first.
    free: BTreeSet<u16>,
}

impl MeshMaterialSlots {
    /// Bring the counts in step with a table the game may have pushed to or shortened.
    fn sync(&mut self, table: &[GpuMeshMaterial]) {
        if self.refs.len() != table.len() {
            self.refs.resize(table.len(), PINNED);
            let len = table.len();
            self.free.retain(|&id| (id as usize) < len);
        }
    }

    fn owned(&self, id: u16) -> bool {
        self.refs.get(id as usize).is_some_and(|&r| r != PINNED && r > 0)
    }

    /// Entry for `gpu`: the entry already holding the same bytes (one more use), else the lowest
    /// freed entry, else a new one; `None` when the table is full. The flag tells whether the
    /// table's contents changed.
    pub(crate) fn acquire(&mut self, table: &mut Vec<GpuMeshMaterial>, gpu: GpuMeshMaterial) -> Option<(u16, bool)> {
        self.sync(table);
        let k = key(&gpu);
        if let Some(&id) = self.lookup.get(&k) {
            // A record edited in place by the game no longer matches its key: do not share it.
            if self.owned(id) && key(&table[id as usize]) == k {
                self.refs[id as usize] += 1;
                return Some((id, false));
            }
            self.lookup.remove(&k);
        }
        let id = if let Some(id) = self.free.pop_first() {
            table[id as usize] = gpu;
            id
        } else if table.len() < MESH_MATERIAL_COUNT {
            table.push(gpu);
            self.refs.push(0);
            (table.len() - 1) as u16
        } else {
            return None;
        };
        self.refs[id as usize] = 1;
        self.lookup.insert(k, id);
        Some((id, true))
    }

    /// One more use of entry `id` (a second mesh taking over another mesh's ids).
    pub(crate) fn retain(&mut self, table: &[GpuMeshMaterial], id: u16) {
        self.sync(table);
        if self.owned(id) {
            self.refs[id as usize] += 1;
        }
    }

    /// One use of entry `id` less. When it was the last, the entry is zeroed and free for the next
    /// new material; returns `true` then (the table's contents changed).
    pub(crate) fn release(&mut self, table: &mut [GpuMeshMaterial], id: u16) -> bool {
        self.sync(table);
        if !self.owned(id) {
            return false;
        }
        let i = id as usize;
        self.refs[i] -= 1;
        if self.refs[i] > 0 {
            return false;
        }
        let k = key(&table[i]);
        if self.lookup.get(&k) == Some(&id) {
            self.lookup.remove(&k);
        } else {
            // A record the game edited in place left its old key behind: drop it.
            self.lookup.retain(|_, v| *v != id);
        }
        table[i] = bytemuck::Zeroable::zeroed();
        self.free.insert(id);
        true
    }

    /// Entries in use (entry 0 and freed entries not counted).
    pub(crate) fn used(&self, table: &[GpuMeshMaterial]) -> usize {
        let free = self.free.iter().filter(|&&id| (id as usize) < table.len()).count();
        table.len().saturating_sub(1).saturating_sub(free)
    }
}
