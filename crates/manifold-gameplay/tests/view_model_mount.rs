//! View-model mounts with their own angles stay fixed relative to the view at any camera pitch,
//! roll and mirror state.

use manifold_assets::mesh_axes;
use manifold_core::view::Camera;
use manifold_gameplay::{MeshTilt, ViewModelMount};

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The model's axes `[forward, left, up]` as the viewer sees them: components along the camera's
/// forward, screen-left and screen-up directions.
fn axes_on_screen(mount: &ViewModelMount, cam: &Camera) -> [[f32; 3]; 3] {
    let (pose, _, tilt) = mount.place(cam);
    assert_eq!(pose.mirror, cam.mirror);
    assert_eq!(pose.cell, cam.cell);
    let (f, r, u) = cam.basis();
    let screen_left = [-r[0], -r[1], -r[2]];
    mesh_axes(pose.yaw, tilt, pose.mirror).map(|a| [dot(a, f), dot(a, screen_left), dot(a, u)])
}

fn max_diff(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> f32 {
    let mut d = 0.0f32;
    for i in 0..3 {
        for k in 0..3 {
            d = d.max((a[i][k] - b[i][k]).abs());
        }
    }
    d
}

fn camera(yaw: f32, pitch: f32, roll: f32, mirror: bool) -> Camera {
    Camera { cell: 3, pos: [0.4, 0.6, 0.8], yaw, pitch, roll, mirror, ..Camera::default() }
}

#[test]
fn mount_angles_stay_fixed_relative_to_the_view_at_any_camera_pitch_roll_and_mirror() {
    let mounts = [
        ViewModelMount { yaw: 0.3, pitch: 0.2, ..ViewModelMount::default() },
        ViewModelMount { yaw: -0.25, pitch: -0.15, roll: 0.4, ..ViewModelMount::default() },
        ViewModelMount { yaw: 0.0, pitch: 0.0, roll: -0.35, ..ViewModelMount::default() },
    ];
    let cameras = [
        camera(0.0, 0.0, 0.0, false),
        camera(0.7, 1.2, 0.0, false),   // looking steeply up
        camera(-2.1, -1.3, 0.0, false), // looking steeply down
        camera(1.1, 0.0, 0.3, false),   // wall-run lean
        camera(2.4, 0.9, -0.3, false),
        camera(0.7, 1.2, 0.0, true), // the same in a mirrored chart
        camera(-0.4, -0.8, 0.3, true),
        camera(3.0, 1.45, 0.25, true),
    ];
    for m in &mounts {
        // In an unpitched, unrolled view the model shows its mount angles.
        let want = mesh_axes(m.yaw, MeshTilt::new(m.pitch, m.roll), false);
        for cam in &cameras {
            let got = axes_on_screen(m, cam);
            let d = max_diff(got, want);
            assert!(d < 1e-4, "mount {m:?} at camera {cam:?}: model turns on screen (axis error {d})");
        }
    }
}

#[test]
fn a_mount_without_angles_copies_the_camera_angles_exactly() {
    let m = ViewModelMount::default();
    for cam in [
        camera(0.7, 1.2, 0.3, false),
        camera(-2.0, -0.4, -0.2, true),
        camera(7.5, 0.1, 0.0, false),
    ] {
        let (pose, _, tilt) = m.place(&cam);
        assert_eq!((pose.yaw, tilt), (cam.yaw, MeshTilt::new(cam.pitch, cam.roll)));
    }
}
