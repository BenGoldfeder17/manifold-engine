//! Pure-Rust 3D vector, matrix, quaternion, and compact GPU attribute packing helpers.

pub type Mat4 = [[f32; 4]; 4];
pub type Quat = [f32; 4]; // [x, y, z, w]

pub const MAT4_IDENTITY: Mat4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub const QUAT_IDENTITY: Quat = [0.0, 0.0, 0.0, 1.0];

#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1.0e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
}

#[inline]
pub fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

pub fn quat_normalize(q: Quat) -> Quat {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1.0e-12 { [q[0] / l, q[1] / l, q[2] / l, q[3] / l] } else { QUAT_IDENTITY }
}

pub fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> Quat {
    let a = normalize3(axis);
    let (s, c) = (angle_rad * 0.5).sin_cos();
    quat_normalize([a[0] * s, a[1] * s, a[2] * s, c])
}

pub fn quat_slerp(a: Quat, mut b: Quat, t: f32) -> Quat {
    let mut cos_om = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if cos_om < 0.0 {
        cos_om = -cos_om;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    let (sa, sb) = if cos_om > 0.9995 {
        (1.0 - t, t)
    } else {
        let om = cos_om.clamp(-1.0, 1.0).acos();
        let sin_om = om.sin();
        (((1.0 - t) * om).sin() / sin_om, (t * om).sin() / sin_om)
    };
    quat_normalize([
        sa * a[0] + sb * b[0],
        sa * a[1] + sb * b[1],
        sa * a[2] + sb * b[2],
        sa * a[3] + sb * b[3],
    ])
}

/// Hamilton product `a * b`: the rotation that applies `b` first and then `a` (the same order as
/// [`mat4_mul`]`(a, b)`). The result is not normalised, so multiplying by [`QUAT_IDENTITY`] on
/// either side returns the other quaternion exactly. A child's world rotation is
/// `quat_mul(parent, child_local)`; a rest rotation turned by a local delta is `quat_mul(rest, delta)`.
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// Conjugate `[-x, -y, -z, w]`: the inverse rotation of a unit quaternion.
pub fn quat_conjugate(q: Quat) -> Quat {
    [-q[0], -q[1], -q[2], q[3]]
}

/// Rotate the vector `v` by the quaternion `q` (normalised first; the same result as
/// [`mat4_transform_dir`] with [`mat4_from_quat`]`(q)`).
pub fn quat_rotate_vec3(q: Quat, v: [f32; 3]) -> [f32; 3] {
    let q = quat_normalize(q);
    let u = [q[0], q[1], q[2]];
    let t = cross3(u, v);
    let t = [t[0] + t[0], t[1] + t[1], t[2] + t[2]];
    let c = cross3(u, t);
    [v[0] + q[3] * t[0] + c[0], v[1] + q[3] * t[1] + c[1], v[2] + q[3] * t[2] + c[2]]
}

/// Quaternion from Euler angles in radians: a turn of `x` about the X axis, then `y` about the Y
/// axis, then `z` about the Z axis, each about the fixed (parent) axes; that is
/// `qz * qy * qx` with [`quat_mul`]. Positive angles turn counter-clockwise seen from the axis'
/// positive end (right-handed), as [`quat_from_axis_angle`].
pub fn quat_from_euler(x: f32, y: f32, z: f32) -> Quat {
    let qx = quat_from_axis_angle([1.0, 0.0, 0.0], x);
    let qy = quat_from_axis_angle([0.0, 1.0, 0.0], y);
    let qz = quat_from_axis_angle([0.0, 0.0, 1.0], z);
    quat_normalize(quat_mul(qz, quat_mul(qy, qx)))
}

/// [`quat_from_euler`] with the angles `[x, y, z]` in degrees (the convention of mesh recipes).
pub fn quat_from_euler_deg(deg: [f32; 3]) -> Quat {
    quat_from_euler(deg[0].to_radians(), deg[1].to_radians(), deg[2].to_radians())
}

/// Euler angles `[x, y, z]` in radians of a quaternion, the inverse of [`quat_from_euler`]:
/// `x` and `z` in `-PI..=PI`, `y` in `-PI/2..=PI/2`. At `y = +/-PI/2` (gimbal lock) only the sum or
/// difference of `x` and `z` is defined; the angles returned there still give the same rotation.
pub fn quat_to_euler(q: Quat) -> [f32; 3] {
    let [x, y, z, w] = quat_normalize(q);
    let sy = 2.0 * (w * y - z * x);
    if sy.abs() > 0.999_999 {
        // Gimbal lock: put the whole turn about the vertical into `z`.
        let half_pi = std::f32::consts::FRAC_PI_2.copysign(sy);
        let zr = (2.0 * (w * z - x * y)).atan2(1.0 - 2.0 * (x * x + z * z));
        return [0.0, half_pi, zr];
    }
    [
        (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y)),
        sy.clamp(-1.0, 1.0).asin(),
        (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z)),
    ]
}

/// Column-major rotation matrix of a quaternion ([`mat4_from_trs`] without translation or scale).
pub fn mat4_from_quat(q: Quat) -> Mat4 {
    mat4_from_trs([0.0; 3], q, [1.0; 3])
}

/// Column-major 4x4 matrix from Translation, Rotation quaternion, and Scale.
pub fn mat4_from_trs(t: [f32; 3], q: Quat, s: [f32; 3]) -> Mat4 {
    let [x, y, z, w] = quat_normalize(q);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);

    [
        [(1.0 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0.0],
        [(xy - wz) * s[1], (1.0 - (xx + zz)) * s[1], (yz + wx) * s[1], 0.0],
        [(xz + wy) * s[2], (yz - wx) * s[2], (1.0 - (xx + yy)) * s[2], 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

/// Column-major `a * b`.
pub fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] =
                a[0][row] * b[col][0] + a[1][row] * b[col][1] + a[2][row] * b[col][2] + a[3][row] * b[col][3];
        }
    }
    out
}

pub fn mat4_transform_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

pub fn mat4_transform_dir(m: &Mat4, d: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * d[0] + m[1][0] * d[1] + m[2][0] * d[2],
        m[0][1] * d[0] + m[1][1] * d[1] + m[2][1] * d[2],
        m[0][2] * d[0] + m[1][2] * d[1] + m[2][2] * d[2],
    ]
}

pub fn pack_rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

pub fn pack_rgba_f32(c: [f32; 4]) -> u32 {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    pack_rgba8(to_u8(c[0]), to_u8(c[1]), to_u8(c[2]), to_u8(c[3]))
}

pub fn unpack_rgba8(p: u32) -> [f32; 4] {
    [
        (p & 0xFF) as f32 / 255.0,
        ((p >> 8) & 0xFF) as f32 / 255.0,
        ((p >> 16) & 0xFF) as f32 / 255.0,
        ((p >> 24) & 0xFF) as f32 / 255.0,
    ]
}

pub fn pack_rough_emit(rough: f32, emit: f32) -> u32 {
    let r = (rough.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let e = ((emit.clamp(0.0, 4.0) / 4.0) * 65535.0).round() as u32;
    (r & 0xFFFF) | ((e & 0xFFFF) << 16)
}

pub fn unpack_rough_emit(p: u32) -> (f32, f32) {
    let r = (p & 0xFFFF) as f32 / 65535.0;
    let e = ((p >> 16) & 0xFFFF) as f32 / 65535.0 * 4.0;
    (r, e)
}

/// Exact sRGB transfer function (IEC 61966-2-1): linear `0..1` to encoded `0..1`.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// Inverse of [`linear_to_srgb`]. For bytes use [`srgb_u8_to_linear`], which is a table lookup.
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.040_45 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// sRGB byte to linear `0..1` through a 256-entry table: the same value as
/// `srgb_to_linear(b as f32 / 255.0)` without a `powf` per call. Use it in per-texel loops.
pub fn srgb_u8_to_linear(b: u8) -> f32 {
    crate::mesh_texture::decode_lut()[b as usize]
}

/// Linear `0..1` (clamped; NaN gives 0) to the nearest sRGB byte by a search of 255 thresholds:
/// the inverse of [`srgb_u8_to_linear`] and the same byte as rounding `linear_to_srgb(v) * 255.0`
/// (away from exact ties), without a `powf` per call.
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    crate::mesh_texture::encode_srgb(v)
}

/// `v.round() as i32` (halves away from zero, `0` for `NaN`) for `|v| < 2^23`, without the call
/// into the C runtime that `f32::round` is on targets without a rounding instruction. Posing packs
/// two of these per vertex and two per triangle.
#[inline]
pub fn round_to_i32(v: f32) -> i32 {
    let i = v as i32;
    // Exact: `v` and `i` are less than `2^23` apart from zero, so their difference has no rounding.
    let f = v - i as f32;
    i + i32::from(f >= 0.5) - i32::from(f <= -0.5)
}

/// Per-triangle material word of a GPU mesh triangle: metallic (`0..1`, 8 bits) in bits 0..8 and
/// the alpha-cutout threshold (`0..1`, 8 bits, `0` = opaque) in bits 8..16.
pub fn pack_tri_material(metallic: f32, alpha_cutoff: f32) -> u32 {
    let q = |v: f32| round_to_i32(v.clamp(0.0, 1.0) * 255.0) as u32;
    q(metallic) | (q(alpha_cutoff) << 8)
}

/// Inverse of [`pack_tri_material`]: `(metallic, alpha_cutoff)`.
pub fn unpack_tri_material(p: u32) -> (f32, f32) {
    ((p & 0xFF) as f32 / 255.0, ((p >> 8) & 0xFF) as f32 / 255.0)
}

pub fn pack_uv_u16x2(uv: [f32; 2]) -> u32 {
    let u = (uv[0].rem_euclid(1.0) * 65535.0).round() as u32;
    let v = (uv[1].rem_euclid(1.0) * 65535.0).round() as u32;
    (u & 0xFFFF) | ((v & 0xFFFF) << 16)
}

pub fn unpack_uv_u16x2(p: u32) -> [f32; 2] {
    [(p & 0xFFFF) as f32 / 65535.0, ((p >> 16) & 0xFFFF) as f32 / 65535.0]
}

pub fn oct_encode_snorm16(n: [f32; 3]) -> u32 {
    let n = normalize3(n);
    let inv_l1 = 1.0 / (n[0].abs() + n[1].abs() + n[2].abs()).max(1.0e-8);
    let (mut ox, mut oy) = (n[0] * inv_l1, n[1] * inv_l1);
    if n[2] < 0.0 {
        let nx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ny = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = nx;
        oy = ny;
    }
    let sx = round_to_i32(ox.clamp(-1.0, 1.0) * 32767.0) as i16 as u16 as u32;
    let sy = round_to_i32(oy.clamp(-1.0, 1.0) * 32767.0) as i16 as u16 as u32;
    sx | (sy << 16)
}

pub fn oct_decode_snorm16(p: u32) -> [f32; 3] {
    let sx = (p & 0xFFFF) as u16 as i16 as f32 / 32767.0;
    let sy = ((p >> 16) & 0xFFFF) as u16 as i16 as f32 / 32767.0;
    let sz = 1.0 - sx.abs() - sy.abs();
    let (ox, oy) = if sz < 0.0 {
        ((1.0 - sy.abs()) * if sx >= 0.0 { 1.0 } else { -1.0 }, (1.0 - sx.abs()) * if sy >= 0.0 { 1.0 } else { -1.0 })
    } else {
        (sx, sy)
    };
    normalize3([ox, oy, sz])
}
