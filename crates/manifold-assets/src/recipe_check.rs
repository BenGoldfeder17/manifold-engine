//! Checks of the numbers of a mesh recipe part ([`MeshPartRecipe`]) and node
//! ([`MeshNodeRecipe`]): a size that cannot build a shape is an error that names the part (or
//! node) and the key, not a silently empty, inside-out or non-finite shape.

use crate::forge::{MeshNodeRecipe, MeshPartRecipe};

fn finite3(v: [f32; 3], key: &str, at: &str) -> Result<(), String> {
    if v.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(format!("{at}: {key} {v:?} has a value that is not a finite number"))
    }
}

fn finite(v: f32, key: &str, at: &str) -> Result<(), String> {
    if v.is_finite() { Ok(()) } else { Err(format!("{at}: {key} {v} is not a finite number")) }
}

fn positive(v: Option<f32>, key: &str, at: &str) -> Result<(), String> {
    match v {
        Some(x) if !(x.is_finite() && x > 0.0) => {
            Err(format!("{at}: {key} = {x} must be a positive number (leave the key out for the default)"))
        }
        _ => Ok(()),
    }
}

/// Check the numbers of `part`, whose shape (after aliases) is `shape`. `at` names the part in
/// errors (`part #3`).
///
/// `radius` and `height`, when given, must be positive; `radius_top` must not be negative (and
/// must be positive for a torus, where it is the tube radius); every coordinate and surface
/// value must be finite. The `size` array keeps its lenient meaning: a finite component that is
/// not positive stands for the shape's default.
pub(crate) fn check_part_numbers(part: &MeshPartRecipe, shape: &str, at: &str) -> Result<(), String> {
    finite3(part.pos, "pos", at)?;
    for (v, key) in [(part.pos2, "pos2"), (part.min, "min"), (part.max, "max")] {
        if let Some(v) = v {
            finite3(v, key, at)?;
        }
    }
    finite3(part.size, "size", at)?;
    for (i, p) in part.points.iter().enumerate() {
        finite3(*p, &format!("points[{i}]"), at)?;
    }
    positive(part.radius, "radius", at)?;
    positive(part.height, "height", at)?;
    if let Some(r) = part.radius_top {
        let torus = matches!(shape, "torus" | "ring");
        if !r.is_finite() || r < 0.0 || (torus && r == 0.0) {
            let rule = if torus { "must be a positive number (the tube radius)" } else { "must be 0 or more" };
            return Err(format!("{at}: radius_top = {r} {rule}"));
        }
    }
    finite(part.roughness, "roughness", at)?;
    finite(part.metallic, "metallic", at)?;
    finite(part.emissive, "emissive", at)?;
    Ok(())
}

/// The lower and upper corner of a box given by two opposite corners `a` and `b` (`min` / `max`
/// or `pos` / `pos2`), in either order, so the box always faces out. A box that is a point or a
/// line (the corners differ on fewer than two axes) has no surface and is an error; a flat box
/// (one axis) is a two-sided plane.
pub(crate) fn box_corners(a: [f32; 3], b: [f32; 3], keys: &str, at: &str) -> Result<([f32; 3], [f32; 3]), String> {
    let lo = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
    let hi = [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])];
    if (0..3).filter(|&i| hi[i] > lo[i]).count() < 2 {
        return Err(format!(
            "{at}: the box {keys} {a:?} and {b:?} has no surface (the corners must differ on at least two axes)"
        ));
    }
    Ok((lo, hi))
}

/// Check the numbers of node `n`: its `position`, `anim_duration` and `anim_amplitude` must be
/// finite (its rotation and scale are checked where they are read). `at` names the node in
/// errors.
pub(crate) fn check_node_numbers(n: &MeshNodeRecipe, at: &str) -> Result<(), String> {
    finite3(n.position, "position", at)?;
    finite(n.anim_duration, "anim_duration", at)?;
    finite(n.anim_amplitude, "anim_amplitude", at)
}
