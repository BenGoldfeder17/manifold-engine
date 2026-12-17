//! Minimal self-contained binary glTF 2.0 (`.glb`) writer for the realism kit.

use super::maps::encode_png_rgba8;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// A scene to serialise as one `.glb` file.
#[derive(Clone, Debug)]
pub struct KitScene {
    pub name: String,
    pub nodes: Vec<KitNode>,
    pub roots: Vec<usize>,
    pub meshes: Vec<KitMesh>,
    pub materials: Vec<KitMaterial>,
    pub images: Vec<KitImage>,
    pub skins: Vec<KitSkin>,
    pub animations: Vec<KitAnimation>,
}

impl KitScene {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            nodes: Vec::new(),
            roots: Vec::new(),
            meshes: Vec::new(),
            materials: Vec::new(),
            images: Vec::new(),
            skins: Vec::new(),
            animations: Vec::new(),
        }
    }

    pub fn triangle_count(&self) -> u64 {
        self.meshes.iter().flat_map(|m| m.primitives.iter()).map(|p| (p.indices.len() / 3) as u64).sum()
    }

    pub fn vertex_count(&self) -> u64 {
        self.meshes.iter().flat_map(|m| m.primitives.iter()).map(|p| p.positions.len() as u64).sum()
    }
}

/// A scene-graph node in the kit frame (Z-up, metres, `+x` front).
#[derive(Clone, Debug)]
pub struct KitNode {
    pub name: String,
    pub translation: [f32; 3],
    /// Quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub children: Vec<usize>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
}

impl KitNode {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            children: Vec::new(),
            mesh: None,
            skin: None,
        }
    }
}

/// One mesh holding one or more indexed triangle primitives.
#[derive(Clone, Debug)]
pub struct KitMesh {
    pub name: String,
    pub primitives: Vec<KitPrimitive>,
}

/// One indexed triangle primitive in the kit frame.
#[derive(Clone, Debug)]
pub struct KitPrimitive {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub tangents: Option<Vec<[f32; 4]>>,
    /// Indices into the skin's `joints` list (`JOINTS_0`).
    pub joints: Option<Vec<[u16; 4]>>,
    /// Per-vertex linear-blend skinning weights (`WEIGHTS_0`).
    pub weights: Option<Vec<[f32; 4]>>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub material: usize,
}

impl KitPrimitive {
    pub fn new(material: usize) -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            tangents: None,
            joints: None,
            weights: None,
            uvs: Vec::new(),
            indices: Vec::new(),
            material,
        }
    }

    pub fn validate(&self, materials: usize) -> Result<(), String> {
        let n = self.positions.len();
        if n == 0 {
            return Err("primitive has no vertices".to_string());
        }
        if self.normals.len() != n {
            return Err(format!("primitive normals length {} != positions length {n}", self.normals.len()));
        }
        if self.uvs.len() != n {
            return Err(format!("primitive uvs length {} != positions length {n}", self.uvs.len()));
        }
        if let Some(t) = &self.tangents
            && t.len() != n
        {
            return Err(format!("primitive tangents length {} != positions length {n}", t.len()));
        }
        if self.indices.is_empty() || !self.indices.len().is_multiple_of(3) {
            return Err(format!(
                "primitive indices length {} must be non-empty and a multiple of 3",
                self.indices.len()
            ));
        }
        for (i, &idx) in self.indices.iter().enumerate() {
            if idx as usize >= n {
                return Err(format!("primitive index[{i}] = {idx} out of range (vertex count {n})"));
            }
        }
        if self.material >= materials {
            return Err(format!("primitive material index {} out of range (materials {materials})", self.material));
        }
        for (i, p) in self.positions.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(format!("primitive position[{i}] contains non-finite value {p:?}"));
            }
        }
        for (i, nor) in self.normals.iter().enumerate() {
            if !nor.iter().all(|v| v.is_finite()) {
                return Err(format!("primitive normal[{i}] contains non-finite value {nor:?}"));
            }
            let len = (nor[0] * nor[0] + nor[1] * nor[1] + nor[2] * nor[2]).sqrt();
            if (len - 1.0).abs() > 1.0e-3 {
                return Err(format!("primitive normal[{i}] length {len} is not unit ({nor:?})"));
            }
        }
        if let Some(tangs) = &self.tangents {
            for (i, t) in tangs.iter().enumerate() {
                if !t.iter().all(|v| v.is_finite()) {
                    return Err(format!("primitive tangent[{i}] contains non-finite value {t:?}"));
                }
                let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
                if (len - 1.0).abs() > 1.0e-3 {
                    return Err(format!("primitive tangent[{i}] xyz length {len} is not unit ({t:?})"));
                }
                if t[3] != 1.0 && t[3] != -1.0 {
                    return Err(format!("primitive tangent[{i}] handedness w = {} must be +1.0 or -1.0", t[3]));
                }
            }
        }
        for (i, uv) in self.uvs.iter().enumerate() {
            if !uv.iter().all(|v| v.is_finite()) {
                return Err(format!("primitive uv[{i}] contains non-finite value {uv:?}"));
            }
        }
        match (&self.joints, &self.weights) {
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => {
                return Err("primitive must provide both joints and weights or neither".to_string());
            }
            (Some(joints), Some(weights)) => {
                if joints.len() != n {
                    return Err(format!("primitive joints length {} != positions length {n}", joints.len()));
                }
                if weights.len() != n {
                    return Err(format!("primitive weights length {} != positions length {n}", weights.len()));
                }
                for (i, w) in weights.iter().enumerate() {
                    if !w.iter().all(|v| v.is_finite() && *v >= 0.0) {
                        return Err(format!("primitive weight[{i}] contains non-finite or negative value {w:?}"));
                    }
                    let sum: f32 = w.iter().sum();
                    if (sum - 1.0).abs() > 1.0e-3 {
                        return Err(format!("primitive weight[{i}] sum {sum} not within 1e-3 of 1.0 ({w:?})"));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Alpha mode of a [`KitMaterial`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KitAlpha {
    Opaque,
    Mask(f32),
}

/// `KHR_materials_volume` properties of a solid transmissive material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KitVolume {
    pub thickness: f32,
    pub attenuation_distance: f32,
    pub attenuation_color: [f32; 3],
}

/// PBR metallic-roughness material written into glTF JSON.
#[derive(Clone, Debug, PartialEq)]
pub struct KitMaterial {
    pub name: String,
    pub base_color_factor: [f32; 4],
    pub base_color_texture: Option<usize>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub orm_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub emissive_factor: [f32; 3],
    pub emissive_texture: Option<usize>,
    pub emissive_strength: f32,
    pub alpha: KitAlpha,
    pub double_sided: bool,
    pub transmission: Option<f32>,
    /// Back-lit foliage translucency in `0..=1`, written as
    /// `KHR_materials_diffuse_transmission.diffuseTransmissionFactor` (the importer reads it into
    /// `MeshMaterial::translucency`).
    pub diffuse_transmission: Option<f32>,
    pub ior: Option<f32>,
    pub volume: Option<KitVolume>,
}

impl KitMaterial {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            base_color_texture: None,
            metallic_factor: 0.0,
            roughness_factor: 0.5,
            orm_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_texture: None,
            emissive_strength: 1.0,
            alpha: KitAlpha::Opaque,
            double_sided: false,
            transmission: None,
            diffuse_transmission: None,
            ior: None,
            volume: None,
        }
    }
}

/// RGBA8 image embedded as a PNG buffer view inside the `.glb`.
#[derive(Clone, Debug)]
pub struct KitImage {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Skeletal skin binding a mesh primitive's `JOINTS_0` to scene joint nodes.
#[derive(Clone, Debug)]
pub struct KitSkin {
    pub name: String,
    /// Indices into [`KitScene::nodes`].
    pub joints: Vec<usize>,
    /// Column-major 4×4 inverse bind matrices in the kit frame (one per joint).
    pub inverse_bind: Vec<[[f32; 4]; 4]>,
    pub skeleton: Option<usize>,
}

/// Animated TRS property targeted by a [`KitChannel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KitPath {
    Translation,
    Rotation,
    Scale,
}

/// One `LINEAR` keyframe channel targeting a node property in the kit frame.
#[derive(Clone, Debug)]
pub struct KitChannel {
    pub node: usize,
    pub path: KitPath,
    pub times: Vec<f32>,
    /// Translation/scale (`xyz`, `w` unused) or unit rotation quaternion (`xyzw`) in the kit frame.
    pub values: Vec<[f32; 4]>,
}

/// One glTF animation clip (`LINEAR` interpolation).
#[derive(Clone, Debug)]
pub struct KitAnimation {
    pub name: String,
    pub channels: Vec<KitChannel>,
}

/// Kit frame (Z-up, +x front) to glTF frame (Y-up, +z front): `(x, y, z) -> (y, z, x)`.
#[inline]
fn kit_to_yup(v: [f32; 3]) -> [f32; 3] {
    [v[1], v[2], v[0]]
}

#[inline]
fn kit_quat_to_yup(q: [f32; 4]) -> [f32; 4] {
    [q[1], q[2], q[0], q[3]]
}

#[inline]
fn kit_tangent_to_yup(t: [f32; 4]) -> [f32; 4] {
    [t[1], t[2], t[0], t[3]]
}

/// Similarity transform `P M P^-1` converting a column-major kit-frame 4×4 matrix to glTF Y-up.
#[inline]
fn kit_mat4_to_yup(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    const PERM: [usize; 4] = [1, 2, 0, 3];
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = m[PERM[c]][PERM[r]];
        }
    }
    out
}

fn validate_scene(scene: &KitScene) -> Result<(), String> {
    if scene.meshes.is_empty() {
        return Err("scene has no meshes".to_string());
    }
    if scene.materials.is_empty() {
        return Err("scene has no materials".to_string());
    }
    for (i, img) in scene.images.iter().enumerate() {
        if !(1..=8192).contains(&img.width) || !(1..=8192).contains(&img.height) {
            return Err(format!("image[{i}] '{}' dimensions {}x{} out of 1..=8192", img.name, img.width, img.height));
        }
        let expected = (img.width as usize).checked_mul(img.height as usize).and_then(|n| n.checked_mul(4));
        if expected != Some(img.rgba.len()) {
            return Err(format!(
                "image[{i}] '{}' rgba length {} != {}x{}x4",
                img.name,
                img.rgba.len(),
                img.width,
                img.height
            ));
        }
    }
    let img_count = scene.images.len();
    for (i, mat) in scene.materials.iter().enumerate() {
        if !mat.base_color_factor.iter().all(|v| v.is_finite())
            || !mat.metallic_factor.is_finite()
            || !mat.roughness_factor.is_finite()
            || !mat.normal_scale.is_finite()
            || !mat.occlusion_strength.is_finite()
            || !mat.emissive_factor.iter().all(|v| v.is_finite())
            || !mat.emissive_strength.is_finite()
            || mat.emissive_strength < 0.0
        {
            return Err(format!("material[{i}] '{}' has non-finite or negative factor", mat.name));
        }
        if mat.emissive_factor.iter().any(|&v| !(0.0..=1.0).contains(&v)) {
            return Err(format!(
                "material[{i}] '{}' emissive_factor {:?} must be in [0, 1] (use emissive_strength for HDR)",
                mat.name, mat.emissive_factor
            ));
        }
        if let KitAlpha::Mask(c) = mat.alpha
            && !c.is_finite()
        {
            return Err(format!("material[{i}] '{}' has non-finite alpha cutoff", mat.name));
        }
        if let Some(t) = mat.transmission
            && !t.is_finite()
        {
            return Err(format!("material[{i}] '{}' has non-finite transmission", mat.name));
        }
        if let Some(t) = mat.diffuse_transmission
            && !(t.is_finite() && (0.0..=1.0).contains(&t))
        {
            return Err(format!("material[{i}] '{}' has diffuse transmission {t} outside 0..=1", mat.name));
        }
        if let Some(ior) = mat.ior
            && (!ior.is_finite() || ior <= 0.0)
        {
            return Err(format!("material[{i}] '{}' has invalid ior {ior}", mat.name));
        }
        if let Some(vol) = mat.volume
            && (!vol.thickness.is_finite()
                || !vol.attenuation_distance.is_finite()
                || !vol.attenuation_color.iter().all(|v| v.is_finite()))
        {
            return Err(format!("material[{i}] '{}' has non-finite volume parameter", mat.name));
        }
        for (slot, idx) in [
            ("base_color_texture", mat.base_color_texture),
            ("orm_texture", mat.orm_texture),
            ("normal_texture", mat.normal_texture),
            ("emissive_texture", mat.emissive_texture),
        ] {
            if let Some(ix) = idx
                && ix >= img_count
            {
                return Err(format!("material[{i}] '{}' {slot} {ix} out of range (images {img_count})", mat.name));
            }
        }
    }
    for (mi, mesh) in scene.meshes.iter().enumerate() {
        if mesh.primitives.is_empty() {
            return Err(format!("mesh[{mi}] '{}' has no primitives", mesh.name));
        }
        for (pi, prim) in mesh.primitives.iter().enumerate() {
            prim.validate(scene.materials.len())
                .map_err(|e| format!("mesh[{mi}] '{}' primitive[{pi}]: {e}", mesh.name))?;
        }
    }

    // Validate node indices, single-parent tree invariant, and acyclicity.
    let node_count = scene.nodes.len();
    let mut parent_count = vec![0usize; node_count];
    for (ni, node) in scene.nodes.iter().enumerate() {
        if !node.translation.iter().all(|v| v.is_finite())
            || !node.rotation.iter().all(|v| v.is_finite())
            || !node.scale.iter().all(|v| v.is_finite())
        {
            return Err(format!("node[{ni}] '{}' has non-finite TRS", node.name));
        }
        if let Some(mi) = node.mesh
            && mi >= scene.meshes.len()
        {
            return Err(format!("node[{ni}] '{}' mesh {mi} out of range", node.name));
        }
        for &c in &node.children {
            if c >= node_count {
                return Err(format!("node[{ni}] '{}' child {c} out of range (nodes {node_count})", node.name));
            }
            if c == ni {
                return Err(format!("node[{ni}] '{}' has a self-cycle", node.name));
            }
            parent_count[c] += 1;
            if parent_count[c] > 1 {
                return Err(format!("node {c} has multiple parents (not a tree)"));
            }
        }
    }
    let mut root_seen = BTreeSet::new();
    for &r in &scene.roots {
        if r >= node_count {
            return Err(format!("root node {r} out of range (nodes {node_count})"));
        }
        if !root_seen.insert(r) {
            return Err(format!("duplicate root node {r}"));
        }
        if parent_count[r] > 0 {
            return Err(format!("root node {r} is also referenced as a child"));
        }
    }
    // DFS cycle detection across all nodes (catches disconnected cycles too).
    let mut state = vec![0u8; node_count]; // 0 = unvisited, 1 = active, 2 = done
    fn visit(ni: usize, nodes: &[KitNode], state: &mut [u8]) -> Result<(), String> {
        state[ni] = 1;
        for &c in &nodes[ni].children {
            match state[c] {
                1 => return Err(format!("cycle detected in node hierarchy at node {c}")),
                0 => visit(c, nodes, state)?,
                _ => {}
            }
        }
        state[ni] = 2;
        Ok(())
    }
    for ni in 0..node_count {
        if state[ni] == 0 {
            visit(ni, &scene.nodes, &mut state)?;
        }
    }

    // Validate skins.
    for (si, skin) in scene.skins.iter().enumerate() {
        if skin.joints.is_empty() {
            return Err(format!("skin[{si}] '{}' has no joints", skin.name));
        }
        if skin.inverse_bind.len() != skin.joints.len() {
            return Err(format!(
                "skin[{si}] '{}' inverse_bind length {} != joints length {}",
                skin.name,
                skin.inverse_bind.len(),
                skin.joints.len()
            ));
        }
        let mut seen = BTreeSet::new();
        for &jn in &skin.joints {
            if jn >= node_count {
                return Err(format!("skin[{si}] '{}' joint node {jn} out of range (nodes {node_count})", skin.name));
            }
            if !seen.insert(jn) {
                return Err(format!("skin[{si}] '{}' repeats joint node {jn}", skin.name));
            }
        }
        if let Some(sk) = skin.skeleton
            && sk >= node_count
        {
            return Err(format!("skin[{si}] '{}' skeleton node {sk} out of range (nodes {node_count})", skin.name));
        }
        for (ji, mat) in skin.inverse_bind.iter().enumerate() {
            if !mat.iter().flatten().all(|v| v.is_finite()) {
                return Err(format!("skin[{si}] '{}' inverse_bind[{ji}] contains non-finite value", skin.name));
            }
        }
    }

    // Validate node skin references, skinned-node TRS/root rule, and primitive joint indices.
    for (ni, node) in scene.nodes.iter().enumerate() {
        if let Some(si) = node.skin {
            if si >= scene.skins.len() {
                return Err(format!("node[{ni}] '{}' skin {si} out of range (skins {})", node.name, scene.skins.len()));
            }
            if node.mesh.is_none() {
                return Err(format!("node[{ni}] '{}' has skin {si} without a mesh", node.name));
            }
            let is_identity = node.translation == [0.0, 0.0, 0.0]
                && node.rotation == [0.0, 0.0, 0.0, 1.0]
                && node.scale == [1.0, 1.0, 1.0];
            if !is_identity {
                return Err(format!("skinned mesh node[{ni}] '{}' must have identity TRS", node.name));
            }
            if !root_seen.contains(&ni) {
                return Err(format!("skinned mesh node[{ni}] '{}' must be a scene root", node.name));
            }
            let joint_count = scene.skins[si].joints.len();
            let mi = node.mesh.unwrap();
            for (pi, prim) in scene.meshes[mi].primitives.iter().enumerate() {
                if let Some(joints) = &prim.joints {
                    for (vi, js) in joints.iter().enumerate() {
                        for &j in js {
                            if j as usize >= joint_count {
                                return Err(format!(
                                    "mesh[{mi}] primitive[{pi}] vertex[{vi}] joint index {j} >= skin[{si}] joints {joint_count}"
                                ));
                            }
                        }
                    }
                }
            }
        } else if let Some(mi) = node.mesh {
            for (pi, prim) in scene.meshes[mi].primitives.iter().enumerate() {
                if prim.joints.is_some() {
                    return Err(format!(
                        "node[{ni}] '{}' references skinned mesh[{mi}] primitive[{pi}] without a skin",
                        node.name
                    ));
                }
            }
        }
    }

    // Validate animations and channels.
    for (ai, anim) in scene.animations.iter().enumerate() {
        for (ci, ch) in anim.channels.iter().enumerate() {
            if ch.node >= node_count {
                return Err(format!(
                    "animation[{ai}] '{}' channel[{ci}] node {} out of range (nodes {node_count})",
                    anim.name, ch.node
                ));
            }
            if ch.times.is_empty() {
                return Err(format!("animation[{ai}] '{}' channel[{ci}] has empty times", anim.name));
            }
            if ch.values.len() != ch.times.len() {
                return Err(format!(
                    "animation[{ai}] '{}' channel[{ci}] values length {} != times length {}",
                    anim.name,
                    ch.values.len(),
                    ch.times.len()
                ));
            }
            for (ki, &t) in ch.times.iter().enumerate() {
                if !t.is_finite() || t < 0.0 {
                    return Err(format!(
                        "animation[{ai}] '{}' channel[{ci}] time[{ki}] = {t} must be finite and >= 0",
                        anim.name
                    ));
                }
                if ki > 0 && t <= ch.times[ki - 1] {
                    return Err(format!(
                        "animation[{ai}] '{}' channel[{ci}] times not strictly increasing at [{ki}]: {} <= {}",
                        anim.name,
                        t,
                        ch.times[ki - 1]
                    ));
                }
            }
            for (ki, v) in ch.values.iter().enumerate() {
                match ch.path {
                    KitPath::Translation | KitPath::Scale => {
                        if !v[0..3].iter().all(|x| x.is_finite()) {
                            return Err(format!(
                                "animation[{ai}] '{}' channel[{ci}] value[{ki}] contains non-finite component",
                                anim.name
                            ));
                        }
                    }
                    KitPath::Rotation => {
                        if !v.iter().all(|x| x.is_finite()) {
                            return Err(format!(
                                "animation[{ai}] '{}' channel[{ci}] rotation[{ki}] contains non-finite component",
                                anim.name
                            ));
                        }
                        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
                        if (len - 1.0).abs() > 1.0e-3 {
                            return Err(format!(
                                "animation[{ai}] '{}' channel[{ci}] rotation[{ki}] length {len} is not unit",
                                anim.name
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct BinBuilder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl BinBuilder {
    fn align4(&mut self) {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
    }

    fn push_view(&mut self, bytes: &[u8]) -> usize {
        self.align4();
        let offset = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len(),
        }));
        self.views.len() - 1
    }

    fn push_vec_f32(&mut self, data: &[f32], n: usize, ty: &str, with_min_max: bool) -> usize {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let view = self.push_view(&bytes);
        let count = data.len() / n;
        let mut acc = json!({
            "bufferView": view,
            "componentType": 5126,
            "count": count,
            "type": ty,
        });
        if with_min_max && count > 0 {
            let mut lo = vec![f32::INFINITY; n];
            let mut hi = vec![f32::NEG_INFINITY; n];
            for e in data.chunks_exact(n) {
                for k in 0..n {
                    lo[k] = lo[k].min(e[k]);
                    hi[k] = hi[k].max(e[k]);
                }
            }
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        self.accessors.push(acc);
        self.accessors.len() - 1
    }

    fn push_u16_vec4(&mut self, data: &[[u16; 4]]) -> usize {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &j in data {
            for c in j {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let view = self.push_view(&bytes);
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": 5123,
            "count": data.len(),
            "type": "VEC4",
        }));
        self.accessors.len() - 1
    }

    fn push_indices(&mut self, indices: &[u32], vertex_count: usize) -> usize {
        let (comp_type, bytes) = if vertex_count <= 65_535 {
            let mut b = Vec::with_capacity(indices.len() * 2);
            for &ix in indices {
                b.extend_from_slice(&(ix as u16).to_le_bytes());
            }
            (5123u32, b)
        } else {
            let mut b = Vec::with_capacity(indices.len() * 4);
            for &ix in indices {
                b.extend_from_slice(&ix.to_le_bytes());
            }
            (5125u32, b)
        };
        let view = self.push_view(&bytes);
        self.accessors.push(json!({
            "bufferView": view,
            "componentType": comp_type,
            "count": indices.len(),
            "type": "SCALAR",
        }));
        self.accessors.len() - 1
    }
}

/// Validate `scene` and encode it as a binary glTF 2.0 (`.glb`) buffer.
pub fn write_glb(scene: &KitScene) -> Result<Vec<u8>, String> {
    validate_scene(scene)?;
    let mut b = BinBuilder::default();

    // Meshes and accessors (converting kit Z-up to glTF Y-up).
    let mut meshes_json = Vec::with_capacity(scene.meshes.len());
    for mesh in &scene.meshes {
        let mut prims_json = Vec::with_capacity(mesh.primitives.len());
        for prim in &mesh.primitives {
            let n = prim.positions.len();
            let mut pos_f32 = Vec::with_capacity(n * 3);
            let mut nor_f32 = Vec::with_capacity(n * 3);
            let mut uv_f32 = Vec::with_capacity(n * 2);
            for i in 0..n {
                pos_f32.extend_from_slice(&kit_to_yup(prim.positions[i]));
                nor_f32.extend_from_slice(&kit_to_yup(prim.normals[i]));
                uv_f32.extend_from_slice(&prim.uvs[i]);
            }
            let pos_acc = b.push_vec_f32(&pos_f32, 3, "VEC3", true);
            let nor_acc = b.push_vec_f32(&nor_f32, 3, "VEC3", false);
            let uv_acc = b.push_vec_f32(&uv_f32, 2, "VEC2", false);
            let mut attrs = json!({
                "POSITION": pos_acc,
                "NORMAL": nor_acc,
                "TEXCOORD_0": uv_acc,
            });
            if let Some(tangs) = &prim.tangents {
                let mut tan_f32 = Vec::with_capacity(n * 4);
                for &t in tangs {
                    tan_f32.extend_from_slice(&kit_tangent_to_yup(t));
                }
                let tan_acc = b.push_vec_f32(&tan_f32, 4, "VEC4", false);
                attrs["TANGENT"] = json!(tan_acc);
            }
            if let (Some(joints), Some(weights)) = (&prim.joints, &prim.weights) {
                let jnt_acc = b.push_u16_vec4(joints);
                let mut wgt_f32 = Vec::with_capacity(n * 4);
                for &w in weights {
                    wgt_f32.extend_from_slice(&w);
                }
                let wgt_acc = b.push_vec_f32(&wgt_f32, 4, "VEC4", false);
                attrs["JOINTS_0"] = json!(jnt_acc);
                attrs["WEIGHTS_0"] = json!(wgt_acc);
            }
            let idx_acc = b.push_indices(&prim.indices, n);
            prims_json.push(json!({
                "attributes": attrs,
                "indices": idx_acc,
                "material": prim.material,
            }));
        }
        meshes_json.push(json!({
            "name": mesh.name,
            "primitives": prims_json,
        }));
    }

    // Embedded PNG images and deduplicated textures (one texture per image used).
    let mut images_json = Vec::with_capacity(scene.images.len());
    for img in &scene.images {
        let png_bytes = encode_png_rgba8(img.width, img.height, &img.rgba)?;
        let view = b.push_view(&png_bytes);
        images_json.push(json!({
            "name": img.name,
            "bufferView": view,
            "mimeType": "image/png",
        }));
    }

    let mut tex_by_image: BTreeMap<usize, usize> = BTreeMap::new();
    let mut textures_json: Vec<Value> = Vec::new();
    let mut tex_for_image = |img_idx: usize| -> usize {
        if let Some(&ti) = tex_by_image.get(&img_idx) {
            ti
        } else {
            let ti = textures_json.len();
            textures_json.push(json!({ "source": img_idx, "sampler": 0 }));
            tex_by_image.insert(img_idx, ti);
            ti
        }
    };

    // Materials and used extensions.
    let mut extensions_used: BTreeSet<&'static str> = BTreeSet::new();
    let mut materials_json = Vec::with_capacity(scene.materials.len());
    for mat in &scene.materials {
        let mut pbr = json!({
            "baseColorFactor": mat.base_color_factor,
            "metallicFactor": mat.metallic_factor,
            "roughnessFactor": mat.roughness_factor,
        });
        if let Some(img_idx) = mat.base_color_texture {
            pbr["baseColorTexture"] = json!({ "index": tex_for_image(img_idx) });
        }
        if let Some(img_idx) = mat.orm_texture {
            pbr["metallicRoughnessTexture"] = json!({ "index": tex_for_image(img_idx) });
        }

        let mut mj = json!({
            "name": mat.name,
            "pbrMetallicRoughness": pbr,
        });

        if let Some(img_idx) = mat.orm_texture {
            let mut occ = json!({ "index": tex_for_image(img_idx) });
            if (mat.occlusion_strength - 1.0).abs() > 1.0e-6 {
                occ["strength"] = json!(mat.occlusion_strength);
            }
            mj["occlusionTexture"] = occ;
        }
        if let Some(img_idx) = mat.normal_texture {
            let mut nor = json!({ "index": tex_for_image(img_idx) });
            if (mat.normal_scale - 1.0).abs() > 1.0e-6 {
                nor["scale"] = json!(mat.normal_scale);
            }
            mj["normalTexture"] = nor;
        }
        if let Some(img_idx) = mat.emissive_texture {
            mj["emissiveTexture"] = json!({ "index": tex_for_image(img_idx) });
        }
        if mat.emissive_factor != [0.0, 0.0, 0.0] {
            mj["emissiveFactor"] = json!(mat.emissive_factor);
        }
        if let KitAlpha::Mask(cutoff) = mat.alpha {
            mj["alphaMode"] = json!("MASK");
            mj["alphaCutoff"] = json!(cutoff);
        }
        if mat.double_sided {
            mj["doubleSided"] = json!(true);
        }

        let mut exts = serde_json::Map::new();
        if (mat.emissive_strength - 1.0).abs() > 1.0e-6 {
            extensions_used.insert("KHR_materials_emissive_strength");
            exts.insert(
                "KHR_materials_emissive_strength".to_string(),
                json!({ "emissiveStrength": mat.emissive_strength }),
            );
        }
        if let Some(tr) = mat.transmission {
            extensions_used.insert("KHR_materials_transmission");
            exts.insert("KHR_materials_transmission".to_string(), json!({ "transmissionFactor": tr }));
        }
        if let Some(dt) = mat.diffuse_transmission {
            extensions_used.insert("KHR_materials_diffuse_transmission");
            exts.insert("KHR_materials_diffuse_transmission".to_string(), json!({ "diffuseTransmissionFactor": dt }));
        }
        if let Some(ior) = mat.ior {
            extensions_used.insert("KHR_materials_ior");
            exts.insert("KHR_materials_ior".to_string(), json!({ "ior": ior }));
        }
        if let Some(vol) = mat.volume {
            extensions_used.insert("KHR_materials_volume");
            exts.insert(
                "KHR_materials_volume".to_string(),
                json!({
                    "thicknessFactor": vol.thickness,
                    "attenuationDistance": vol.attenuation_distance,
                    "attenuationColor": vol.attenuation_color,
                }),
            );
        }
        if !exts.is_empty() {
            mj["extensions"] = Value::Object(exts);
        }
        materials_json.push(mj);
    }

    // Nodes.
    let mut nodes_json = Vec::with_capacity(scene.nodes.len());
    for node in &scene.nodes {
        let mut nj = json!({ "name": node.name });
        if node.translation != [0.0, 0.0, 0.0] {
            nj["translation"] = json!(kit_to_yup(node.translation));
        }
        if node.rotation != [0.0, 0.0, 0.0, 1.0] {
            nj["rotation"] = json!(kit_quat_to_yup(node.rotation));
        }
        if node.scale != [1.0, 1.0, 1.0] {
            nj["scale"] = json!(kit_to_yup(node.scale));
        }
        if !node.children.is_empty() {
            nj["children"] = json!(node.children);
        }
        if let Some(mi) = node.mesh {
            nj["mesh"] = json!(mi);
        }
        if let Some(si) = node.skin {
            nj["skin"] = json!(si);
        }
        nodes_json.push(nj);
    }

    // Skins.
    let mut skins_json = Vec::with_capacity(scene.skins.len());
    for skin in &scene.skins {
        let mut flat = Vec::with_capacity(skin.inverse_bind.len() * 16);
        for &m in &skin.inverse_bind {
            let ym = kit_mat4_to_yup(m);
            for col in &ym {
                flat.extend_from_slice(col);
            }
        }
        let ibm_acc = b.push_vec_f32(&flat, 16, "MAT4", false);
        let mut sj = json!({
            "name": skin.name,
            "joints": skin.joints,
            "inverseBindMatrices": ibm_acc,
        });
        if let Some(sk) = skin.skeleton {
            sj["skeleton"] = json!(sk);
        }
        skins_json.push(sj);
    }

    // Animations (LINEAR).
    let mut animations_json = Vec::with_capacity(scene.animations.len());
    for anim in &scene.animations {
        let mut samplers_json = Vec::with_capacity(anim.channels.len());
        let mut channels_json = Vec::with_capacity(anim.channels.len());
        for ch in &anim.channels {
            let input_acc = b.push_vec_f32(&ch.times, 1, "SCALAR", true);
            let (path_str, output_acc) = match ch.path {
                KitPath::Translation => {
                    let mut flat = Vec::with_capacity(ch.values.len() * 3);
                    for &v in &ch.values {
                        flat.extend_from_slice(&kit_to_yup([v[0], v[1], v[2]]));
                    }
                    ("translation", b.push_vec_f32(&flat, 3, "VEC3", false))
                }
                KitPath::Scale => {
                    let mut flat = Vec::with_capacity(ch.values.len() * 3);
                    for &v in &ch.values {
                        flat.extend_from_slice(&kit_to_yup([v[0], v[1], v[2]]));
                    }
                    ("scale", b.push_vec_f32(&flat, 3, "VEC3", false))
                }
                KitPath::Rotation => {
                    let mut flat = Vec::with_capacity(ch.values.len() * 4);
                    for &v in &ch.values {
                        flat.extend_from_slice(&kit_quat_to_yup(v));
                    }
                    ("rotation", b.push_vec_f32(&flat, 4, "VEC4", false))
                }
            };
            let sampler_idx = samplers_json.len();
            samplers_json.push(json!({
                "input": input_acc,
                "output": output_acc,
                "interpolation": "LINEAR",
            }));
            channels_json.push(json!({
                "sampler": sampler_idx,
                "target": {
                    "node": ch.node,
                    "path": path_str,
                },
            }));
        }
        animations_json.push(json!({
            "name": anim.name,
            "samplers": samplers_json,
            "channels": channels_json,
        }));
    }

    b.align4();
    let mut root = json!({
        "asset": {
            "version": "2.0",
            "generator": "Manifold Engine realism kit",
        },
        "scene": 0,
        "scenes": [{
            "name": scene.name,
            "nodes": scene.roots,
        }],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "materials": materials_json,
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{ "byteLength": b.bin.len() }],
    });
    if !images_json.is_empty() {
        root["images"] = Value::Array(images_json);
    }
    if !skins_json.is_empty() {
        root["skins"] = Value::Array(skins_json);
    }
    if !animations_json.is_empty() {
        root["animations"] = Value::Array(animations_json);
    }
    if !textures_json.is_empty() {
        root["textures"] = Value::Array(textures_json);
        root["samplers"] = json!([{
            "magFilter": 9729,
            "minFilter": 9987,
            "wrapS": 10497,
            "wrapT": 10497,
        }]);
    }
    if !extensions_used.is_empty() {
        let list: Vec<&str> = extensions_used.into_iter().collect();
        root["extensionsUsed"] = json!(list);
    }

    let mut json_bytes = serde_json::to_vec(&root).map_err(|e| format!("failed to serialise glTF JSON: {e}"))?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + b.bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    // BIN chunk
    glb.extend_from_slice(&(b.bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&b.bin);
    Ok(glb)
}
