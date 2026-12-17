//! Issue 138: mesh recipe nodes have a rest rotation and scale, and a recipe can hold several
//! named, keyframed clips (`[[clips]]`), so a character with idle / walk / attack is a recipe.

use manifold_assets::math::{quat_from_euler_deg, quat_mul, quat_rotate_vec3};
use manifold_assets::{
    GpuMeshTri, MeshAsset, MeshClipRecipe, MeshNodeRecipe, MeshPartRecipe, MeshRecipe, MeshTrackRecipe,
    build_mesh_recipe, load_gltf_bytes_with_options,
};

fn parse(body: &str) -> MeshRecipe {
    let src = format!("id = \"figure\"\nscale = 1.0\nkeep_origin = true\n{body}\n");
    toml::from_str(&src).unwrap_or_else(|e| panic!("recipe does not parse: {e}\n{src}"))
}

fn compile(body: &str) -> MeshAsset {
    parse(body).compile().unwrap_or_else(|e| panic!("recipe does not compile: {e}\n{body}"))
}

fn err(body: &str) -> String {
    match parse(body).compile() {
        Ok(_) => panic!("recipe compiles, an error was expected:\n{body}"),
        Err(e) => e,
    }
}

fn corners(t: &GpuMeshTri) -> [[f32; 3]; 3] {
    let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    [t.v0, add(t.v0, t.e1), add(t.v0, t.e2)]
}

fn bounds(tris: &[GpuMeshTri]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in tris.iter().flat_map(corners) {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    (lo, hi)
}

fn near(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
    (0..3).all(|i| (a[i] - b[i]).abs() <= eps)
}

fn assert_bounds(tris: &[GpuMeshTri], lo: [f32; 3], hi: [f32; 3]) {
    let (l, h) = bounds(tris);
    assert!(near(l, lo, 1e-5) && near(h, hi, 1e-5), "bounds {l:?}..{h:?}, expected {lo:?}..{hi:?}");
}

fn assert_same_pose(a: &[GpuMeshTri], b: &[GpuMeshTri], eps: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (x, y) in a.iter().zip(b) {
        for (p, q) in corners(x).iter().zip(corners(y)) {
            assert!(near(*p, q, eps), "{what}: {p:?} vs {q:?}");
        }
    }
}

/// A leg hanging from a hip joint at `(0, 0, 1)`: a box from the joint down to the ground.
const LEG: &str = "[[nodes]]\nname = \"leg\"\nposition = [0.0, 0.0, 1.0]\n\n[[parts]]\nshape = \"box\"\nnode = \"leg\"\nmin = [-0.05, -0.05, -1.0]\nmax = [0.05, 0.05, 0.0]\n";

/// Bounds of the leg box with its node turned by Euler degrees `e` about the hip.
fn leg_bounds(e: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let q = quat_from_euler_deg(e);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for x in [-0.05f32, 0.05] {
        for y in [-0.05f32, 0.05] {
            for z in [-1.0f32, 0.0] {
                let p = quat_rotate_vec3(q, [x, y, z]);
                let p = [p[0], p[1], p[2] + 1.0];
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
        }
    }
    (lo, hi)
}

#[test]
fn a_node_has_a_rest_rotation_and_scale() {
    // An arm at (1, 0, 0) turned 90 degrees about Z: its local +X is the model's +Y. A hand node
    // at the arm's local (1, 0, 0) therefore sits at (1, 1, 0).
    let m = compile(
        "[[nodes]]\nname = \"arm\"\nposition = [1.0, 0.0, 0.0]\nrotation = [0.0, 0.0, 90.0]\n\n\
         [[nodes]]\nname = \"hand\"\nparent = \"arm\"\nposition = [1.0, 0.0, 0.0]\n\n\
         [[parts]]\nshape = \"box\"\nnode = \"arm\"\nmin = [0.0, 0.0, 0.0]\nmax = [1.0, 0.2, 0.2]\n\n\
         [[parts]]\nshape = \"box\"\nnode = \"hand\"\nmin = [-0.1, -0.1, -0.1]\nmax = [0.1, 0.1, 0.1]\n",
    );
    assert!(!m.is_animated() && m.clip_count() == 0);
    let tris = m.rest_triangles();
    assert_bounds(&tris[..12], [0.8, 0.0, 0.0], [1.0, 1.0, 0.2]);
    assert_bounds(&tris[12..], [0.9, 0.9, -0.1], [1.1, 1.1, 0.1]);

    // The same turn as a quaternion.
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let q = compile(&format!(
        "[[nodes]]\nname = \"arm\"\nposition = [1.0, 0.0, 0.0]\nrotation_quat = [0.0, 0.0, {h}, {h}]\n\n\
         [[parts]]\nshape = \"box\"\nnode = \"arm\"\nmin = [0.0, 0.0, 0.0]\nmax = [1.0, 0.2, 0.2]\n"
    ));
    assert_bounds(&q.rest_triangles(), [0.8, 0.0, 0.0], [1.0, 1.0, 0.2]);

    // Scale stretches the node's parts and its children's positions, about the node's origin.
    let s = compile(
        "[[nodes]]\nname = \"arm\"\nposition = [1.0, 0.0, 0.0]\nscale = [2.0, 1.0, 0.5]\n\n\
         [[nodes]]\nname = \"hand\"\nparent = \"arm\"\nposition = [1.0, 0.0, 0.0]\n\n\
         [[parts]]\nshape = \"box\"\nnode = \"arm\"\nmin = [0.0, 0.0, 0.0]\nmax = [1.0, 0.2, 0.2]\n\n\
         [[parts]]\nshape = \"box\"\nnode = \"hand\"\nmin = [-0.1, -0.1, -0.1]\nmax = [0.1, 0.1, 0.1]\n",
    );
    let tris = s.rest_triangles();
    assert_bounds(&tris[..12], [1.0, 0.0, 0.0], [3.0, 0.2, 0.1]);
    assert_bounds(&tris[12..], [2.8, -0.1, -0.05], [3.2, 0.1, 0.05]);

    // Bad rest transforms are errors that name the node.
    let node =
        |extra: &str| format!("[[nodes]]\nname = \"arm\"\n{extra}\n\n[[parts]]\nshape = \"box\"\nnode = \"arm\"\n");
    let both = err(&node("rotation = [0.0, 0.0, 90.0]\nrotation_quat = [0.0, 0.0, 0.0, 1.0]"));
    assert!(both.contains("node 'arm'") && both.contains("both"), "{both}");
    let zero = err(&node("rotation_quat = [0.0, 0.0, 0.0, 0.0]"));
    assert!(zero.contains("node 'arm'") && zero.contains("zero quaternion"), "{zero}");
    let nan = err(&node("rotation = [nan, 0.0, 0.0]"));
    assert!(nan.contains("node 'arm'") && nan.contains("finite"), "{nan}");
    for bad in ["scale = [1.0, 0.0, 1.0]", "scale = [1.0, inf, 1.0]", "scale = [nan, 1.0, 1.0]"] {
        let e = err(&node(bad));
        assert!(e.contains("node 'arm'") && e.contains("scale"), "{e}");
    }
}

/// A two-legged figure with three clips.
fn figure() -> String {
    format!(
        "{LEG}\n[[nodes]]\nname = \"arm\"\nposition = [0.0, 0.3, 1.4]\nrotation = [0.0, 0.0, 90.0]\n\n\
         [[parts]]\nshape = \"box\"\nnode = \"arm\"\nmin = [0.0, -0.04, -0.04]\nmax = [0.6, 0.04, 0.04]\n\n\
         [[clips]]\nname = \"idle\"\nduration = 2.0\n\
         [[clips.tracks]]\nnode = \"arm\"\ntimes = [0.0, 1.0, 2.0]\nrotation = [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]]\nrelative = true\n\n\
         [[clips]]\nname = \"walk\"\n\
         [[clips.tracks]]\nnode = \"leg\"\ntimes = [0.0, 0.5, 1.0]\nrotation = [[30.0, 0.0, 0.0], [-30.0, 0.0, 0.0], [30.0, 0.0, 0.0]]\n\n\
         [[clips]]\nname = \"attack\"\n\
         [[clips.tracks]]\nnode = \"arm\"\ntimes = [0.0, 0.2, 0.6]\nrotation = [[0.0, 0.0, 90.0], [0.0, -80.0, 90.0], [0.0, 0.0, 90.0]]\ninterpolation = \"step\"\n\
         [[clips.tracks]]\nnode = \"leg\"\ntimes = [0.0, 0.6]\nposition = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]\nscale = [[1.0, 1.0, 1.0], [1.0, 1.0, 0.5]]\n"
    )
}

#[test]
fn a_recipe_holds_several_named_keyframed_clips() {
    let m = compile(&figure());
    assert!(m.is_animated());
    assert_eq!(m.clip_count(), 3);
    assert_eq!([m.clip_name(0), m.clip_name(1), m.clip_name(2)], [Some("idle"), Some("walk"), Some("attack")]);
    // The lookup actors, NPCs and avatars use.
    assert_eq!((m.clip_index("idle"), m.clip_index("walk"), m.clip_index("attack")), (Some(0), Some(1), Some(2)));
    assert_eq!(m.clip_index("run"), None);
    assert!((m.clip_duration(0) - 2.0).abs() < 1e-6, "an explicit duration");
    assert!((m.clip_duration(1) - 1.0).abs() < 1e-6, "the last key time");
    assert!((m.clip_duration(2) - 0.6).abs() < 1e-6);

    // Walk: the leg swings about the hip, from +30 through 0 to -30 degrees about X.
    let leg = |t: f32| m.posed_triangles(1, t)[..12].to_vec();
    for (t, deg) in [(0.0, 30.0), (0.125, 15.0), (0.25, 0.0), (0.5, -30.0), (0.75, 0.0)] {
        let (lo, hi) = leg_bounds([deg, 0.0, 0.0]);
        let (l, h) = bounds(&leg(t));
        assert!(near(l, lo, 2e-4) && near(h, hi, 2e-4), "t={t}: {l:?}..{h:?}, expected {lo:?}..{hi:?}");
    }
    // A clip leaves nodes it has no track for at rest: the arm does not move while walking.
    assert_same_pose(&m.posed_triangles(1, 0.3)[12..], &m.rest_triangles()[12..], 1e-6, "arm during walk");
    // And the rest pose is none of the clips.
    assert_bounds(&m.rest_triangles()[..12], [-0.05, -0.05, 0.0], [0.05, 0.05, 1.0]);

    // Attack: step keys hold until the next key; the leg squashes to half height by the end.
    let arm = |t: f32| m.posed_triangles(2, t)[12..].to_vec();
    assert_same_pose(&arm(0.1), &arm(0.0), 1e-6, "step holds the first key");
    assert_same_pose(&arm(0.3), &arm(0.2), 1e-6, "step holds the second key");
    assert!(bounds(&arm(0.3)).1[2] > bounds(&arm(0.1)).1[2] + 0.4, "the arm is raised after 0.2 s");
    let (lo, _) = bounds(&m.posed_triangles(2, 0.3)[..12]);
    assert!((lo[2] - 0.25).abs() < 1e-4, "leg scaled to 0.75 at half time: {lo:?}");
}

#[test]
fn relative_tracks_are_offsets_from_the_rest_pose() {
    // The arm rests turned 90 degrees about Z at (0, 0.3, 1.4), scaled by 2 along its length.
    let base = "[[nodes]]\nname = \"arm\"\nposition = [0.0, 0.3, 1.4]\nrotation = [0.0, 0.0, 90.0]\nscale = [2.0, 1.0, 1.0]\n\n\
                [[parts]]\nshape = \"box\"\nnode = \"arm\"\nmin = [0.0, -0.04, -0.04]\nmax = [0.6, 0.04, 0.04]\n\n";
    let relative = compile(&format!(
        "{base}[[clips]]\nname = \"wave\"\n[[clips.tracks]]\nnode = \"arm\"\ntimes = [0.0, 1.0]\nrelative = true\n\
         position = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]]\nrotation = [[0.0, 0.0, 0.0], [0.0, -40.0, 0.0]]\nscale = [[1.0, 1.0, 1.0], [0.5, 1.0, 1.0]]\n"
    ));
    // The same clip with absolute values: rest + offset, rest * key, rest scale * key.
    let rest = quat_from_euler_deg([0.0, 0.0, 90.0]);
    let key = quat_mul(rest, quat_from_euler_deg([0.0, -40.0, 0.0]));
    let absolute = compile(&format!(
        "{base}[[clips]]\nname = \"wave\"\n[[clips.tracks]]\nnode = \"arm\"\ntimes = [0.0, 1.0]\n\
         position = [[0.0, 0.3, 1.4], [0.0, 0.3, 1.6]]\nrotation_quat = [{rest:?}, {key:?}]\nscale = [[2.0, 1.0, 1.0], [1.0, 1.0, 1.0]]\n"
    ));
    for t in [0.0, 0.25, 0.5, 0.9] {
        assert_same_pose(&relative.posed_triangles(0, t), &absolute.posed_triangles(0, t), 1e-5, &format!("t={t}"));
    }
    // A relative clip starts from the rest pose; an absolute track that left the rest position out
    // moves the arm to its parent's origin (it keeps its turn and scale, which have no track).
    assert_same_pose(&relative.posed_triangles(0, 0.0), &relative.rest_triangles(), 1e-6, "relative t=0");
    let naive = compile(&format!(
        "{base}[[clips]]\nname = \"wave\"\n[[clips.tracks]]\nnode = \"arm\"\ntimes = [0.0, 1.0]\n\
         position = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]]\n"
    ));
    let (lo, _) = bounds(&naive.posed_triangles(0, 0.0));
    assert!(near(lo, [-0.04, 0.0, -0.04], 1e-5), "absolute keys replace the rest position: {lo:?}");
}

#[test]
fn presets_start_from_the_rest_transform_and_keep_clip_zero() {
    // A rotor whose axle (its local Z) is laid along the model's -Y by a rest rotation about X.
    let rotor = |extra: &str| {
        format!(
            "[[nodes]]\nname = \"rotor\"\nposition = [0.0, 0.0, 1.0]\n{extra}\n\n\
             [[parts]]\nshape = \"box\"\nnode = \"rotor\"\nmin = [0.0, -0.05, -0.05]\nmax = [1.0, 0.05, 0.05]\n"
        )
    };
    let spinning = compile(&rotor("rotation = [90.0, 0.0, 0.0]\nanim = \"spin_z\"\nanim_duration = 4.0"));
    assert_eq!((spinning.clip_count(), spinning.clip_name(0)), (1, Some("default")));
    // At the start of the cycle the node is at its rest rotation.
    assert_same_pose(&spinning.posed_triangles(0, 0.0), &spinning.rest_triangles(), 1e-6, "t=0");
    // A quarter cycle later it has turned 90 degrees about its own (turned) Z axis.
    let q = quat_mul(quat_from_euler_deg([90.0, 0.0, 0.0]), quat_from_euler_deg([0.0, 0.0, 90.0]));
    let quarter = compile(&rotor(&format!("rotation_quat = {q:?}")));
    assert_same_pose(&spinning.posed_triangles(0, 1.0), &quarter.rest_triangles(), 1e-5, "quarter turn");
    // The blade stays in the plane across the axle (the XZ plane), never leaving y = 0.
    for t in [0.3, 1.7, 2.9] {
        let (lo, hi) = bounds(&spinning.posed_triangles(0, t));
        assert!(lo[1] > -0.051 && hi[1] < 0.051, "t={t}: {lo:?}..{hi:?}");
    }
    // Without a rest rotation the preset is what it always was.
    let plain = compile(&rotor("anim = \"spin_z\"\nanim_duration = 4.0"));
    let (lo, hi) = bounds(&plain.posed_triangles(0, 1.0));
    assert!(near(lo, [-0.05, 0.0, 0.95], 1e-5) && near(hi, [0.05, 1.0, 1.05], 1e-5), "{lo:?}..{hi:?}");

    // Presets form the clip "default" at index 0; `[[clips]]` follow in file order.
    let clip = "[[clips]]\nname = \"burst\"\n[[clips.tracks]]\nnode = \"rotor\"\ntimes = [0.0, 0.5]\nscale = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]\n";
    let both = compile(&format!("{}\n{clip}", rotor("anim = \"spin_z\"")));
    assert_eq!([both.clip_name(0), both.clip_name(1)], [Some("default"), Some("burst")]);
    assert_eq!(both.clip_index("burst"), Some(1));
    // The name "default" is free when no node has a preset, and taken when one has.
    let named_default = clip.replace("burst", "default");
    assert_eq!(compile(&format!("{}\n{named_default}", rotor(""))).clip_name(0), Some("default"));
    let e = err(&format!("{}\n{named_default}", rotor("anim = \"spin_z\"")));
    assert!(e.contains("clip 'default'") && e.contains("anim"), "{e}");
}

#[test]
fn bad_clips_are_errors_that_name_the_clip_and_track() {
    let with = |clips: &str| format!("{LEG}\n{clips}");
    let track = |body: &str| with(&format!("[[clips]]\nname = \"walk\"\n[[clips.tracks]]\nnode = \"leg\"\n{body}\n"));
    let cases: &[(String, &[&str])] = &[
        (
            with(
                "[[clips]]\nname = \"\"\n[[clips.tracks]]\ntimes = [0.0, 1.0]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]\n",
            ),
            &["clip #0", "no name"],
        ),
        (with("[[clips]]\nname = \"walk\"\n"), &["clip 'walk'", "no [[clips.tracks]]"]),
        (
            with(
                "[[clips]]\nname = \"walk\"\n[[clips.tracks]]\nnode = \"leg\"\ntimes = [0.0, 1.0]\nscale = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]\n\n[[clips]]\nname = \"walk\"\n[[clips.tracks]]\nnode = \"leg\"\ntimes = [0.0, 1.0]\nscale = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]\n",
            ),
            &["clip 'walk'", "twice"],
        ),
        (
            with(
                "[[clips]]\nname = \"walk\"\n[[clips.tracks]]\nnode = \"knee\"\ntimes = [0.0, 1.0]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]\n",
            ),
            &["clip 'walk'", "track #0", "'knee'", "unknown node", "root, leg"],
        ),
        (track("times = []\nposition = []"), &["clip 'walk'", "track #0", "`times` is empty"]),
        (track("position = [[0.0, 0.0, 0.0]]"), &["track #0", "`times` is empty"]),
        (
            track("times = [0.0, 0.5, 0.5]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]"),
            &["track #0", "times must increase"],
        ),
        (track("times = [0.5, 0.2]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]"), &["times must increase"]),
        (track("times = [-1.0, 0.2]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]"), &["time 0", "-1"]),
        (track("times = [0.0, nan]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]"), &["time 1"]),
        (track("times = [0.0, 1.0]\nposition = [[0.0, 0.0, 0.0]]"), &["`position` has 1 values for 2 times"]),
        (
            track("times = [0.0, 1.0]\nrotation = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]"),
            &["`rotation` has 3 values for 2 times"],
        ),
        (
            track("times = [0.0, 1.0]\nrotation_quat = [[0.0, 0.0, 0.0, 1.0]]"),
            &["`rotation_quat` has 1 values for 2 times"],
        ),
        (track("times = [0.0, 1.0]\nscale = []"), &["`scale` has 0 values for 2 times"]),
        (
            track(
                "times = [0.0, 1.0]\nrotation = [[0.0, 0.0, 0.0], [0.0, 0.0, 9.0]]\nrotation_quat = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]",
            ),
            &["track #0", "both"],
        ),
        (track("times = [0.0, 1.0]"), &["track #0", "no values"]),
        (track("times = [0.0, 1.0]\nposition = [[0.0, 0.0, 0.0], [0.0, nan, 0.0]]"), &["position", "key 1", "finite"]),
        (track("times = [0.0, 1.0]\nrotation = [[0.0, 0.0, 0.0], [inf, 0.0, 0.0]]"), &["rotation key 1", "finite"]),
        (
            track("times = [0.0, 1.0]\nrotation_quat = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]]"),
            &["rotation_quat key 1", "zero quaternion"],
        ),
        (track("times = [0.0, 1.0]\nscale = [[1.0, 1.0, 1.0], [1.0, inf, 1.0]]"), &["scale", "key 1"]),
        (
            track("times = [0.0, 1.0]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]\ninterpolation = \"cubic\""),
            &["interpolation", "'cubic'", "linear, step"],
        ),
        (
            track(
                "times = [0.0, 1.0]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]\n[[clips.tracks]]\nnode = \"leg\"\ntimes = [0.0, 0.5]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]",
            ),
            &["track #1", "already has a position track"],
        ),
        (track("times = [0.0]\nposition = [[0.0, 0.0, 1.0]]"), &["clip 'walk'", "no length", "duration"]),
    ];
    for (body, needles) in cases {
        let e = err(body);
        for needle in *needles {
            assert!(e.contains(needle), "error `{e}` does not mention `{needle}` for:\n{body}");
        }
    }
    // Durations.
    let timed = |d: &str| {
        with(&format!(
            "[[clips]]\nname = \"walk\"\nduration = {d}\n[[clips.tracks]]\nnode = \"leg\"\ntimes = [0.0, 1.0]\nposition = [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]\n"
        ))
    };
    for bad in ["0.0", "-2.0", "nan", "inf"] {
        let e = err(&timed(bad));
        assert!(e.contains("clip 'walk'") && e.contains("duration must be a positive number"), "{e}");
    }
    let short = err(&timed("0.5"));
    assert!(short.contains("shorter than its last key time"), "{short}");
    assert!((compile(&timed("3.0")).clip_duration(0) - 3.0).abs() < 1e-6);
    // A pose held for a set time: one key and a duration.
    let held = compile(&with(
        "[[clips]]\nname = \"crouch\"\nduration = 1.0\n[[clips.tracks]]\nnode = \"leg\"\ntimes = [0.0]\nscale = [[1.0, 1.0, 0.5]]\n",
    ));
    assert_bounds(&held.posed_triangles(0, 0.7), [-0.05, -0.05, 0.5], [0.05, 0.05, 1.0]);
    // `root` can be animated too.
    let root = compile(&with(
        "[[clips]]\nname = \"hop\"\n[[clips.tracks]]\ntimes = [0.0, 0.5, 1.0]\nposition = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.4], [0.0, 0.0, 0.0]]\n",
    ));
    assert_bounds(&root.posed_triangles(0, 0.5), [-0.05, -0.05, 0.4], [0.05, 0.05, 1.4]);
}

#[test]
fn rotation_keys_take_the_short_way() {
    // 170 and -170 degrees about Z are 20 degrees apart: halfway between them is 180, not 0.
    let m = compile(
        "[[nodes]]\nname = \"arm\"\n\n[[parts]]\nshape = \"box\"\nnode = \"arm\"\nmin = [0.0, -0.05, -0.05]\nmax = [1.0, 0.05, 0.05]\n\n\
         [[clips]]\nname = \"turn\"\n[[clips.tracks]]\nnode = \"arm\"\ntimes = [0.0, 1.0]\nrotation = [[0.0, 0.0, 170.0], [0.0, 0.0, -170.0]]\n",
    );
    let (lo, hi) = bounds(&m.posed_triangles(0, 0.5));
    assert!(near(lo, [-1.0, -0.05, -0.05], 1e-4) && near(hi, [0.0, 0.05, 0.05], 1e-4), "{lo:?}..{hi:?}");
}

#[test]
fn clips_round_trip_through_toml_and_the_written_glb() {
    let recipe = parse(&figure());
    let m = recipe.compile().unwrap();

    // TOML: what `manifold asset build` writes back reads as the same recipe.
    let written = toml::to_string_pretty(&recipe).unwrap();
    assert!(written.contains("[[clips]]") && written.contains("[[clips.tracks]]"), "{written}");
    assert!(written.contains("relative = true") && written.contains("interpolation = \"step\""));
    let back: MeshRecipe = toml::from_str(&written).unwrap();
    let again = back.compile().unwrap();
    for clip in 0..3 {
        for t in [0.0, 0.15, 0.45] {
            assert_eq!(m.posed_triangles(clip, t), again.posed_triangles(clip, t), "clip {clip} t={t}");
        }
    }
    // A recipe without clips or node transforms writes none of the new keys.
    let plain = toml::to_string(&parse(LEG)).unwrap();
    for key in ["clips", "rotation", "rings", "caps", "smooth", "pivot"] {
        assert!(!plain.contains(key), "an unset `{key}` is written:\n{plain}");
    }
    assert_eq!(plain.matches("scale").count(), 1, "only the recipe's own `scale` is written:\n{plain}");

    // The `.glb` written by the forge keeps every clip by name, with the same poses.
    let dir = std::env::temp_dir().join(format!("manifold_issue_138_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (recipe_path, glb_path, built) = build_mesh_recipe(&dir, &recipe).unwrap();
    assert!(recipe_path.exists());
    let bytes = std::fs::read(&glb_path).unwrap();
    let loaded = load_gltf_bytes_with_options("figure", &bytes, &built.import).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(loaded.clip_count(), 3);
    for (i, name) in ["idle", "walk", "attack"].iter().enumerate() {
        assert_eq!(loaded.clip_name(i), Some(*name));
        assert_eq!(loaded.clip_index(name), Some(i));
        assert!((loaded.clip_duration(i) - m.clip_duration(i)).abs() < 1e-5, "{name}");
        for t in [0.0, 0.1, 0.3, 0.55] {
            assert_same_pose(&m.posed_triangles(i, t), &loaded.posed_triangles(i, t), 1e-4, &format!("{name} t={t}"));
        }
    }
    assert_same_pose(&m.rest_triangles(), &loaded.rest_triangles(), 1e-4, "rest pose");
}

#[test]
fn recipes_with_clips_can_be_built_in_code() {
    let node = MeshNodeRecipe { name: "leg".into(), position: [0.0, 0.0, 1.0], ..Default::default() };
    assert_eq!((node.anim.as_str(), node.parent.as_deref()), ("none", None));
    assert!(node.rotation.is_none() && node.rotation_quat.is_none() && node.scale.is_none());
    let part = MeshPartRecipe {
        node: "leg".into(),
        min: Some([-0.05, -0.05, -1.0]),
        max: Some([0.05, 0.05, 0.0]),
        ..Default::default()
    };
    let track = MeshTrackRecipe {
        node: "leg".into(),
        times: vec![0.0, 0.5, 1.0],
        rotation: Some(vec![[30.0, 0.0, 0.0], [-30.0, 0.0, 0.0], [30.0, 0.0, 0.0]]),
        ..Default::default()
    };
    assert_eq!(
        (MeshTrackRecipe::default().node.as_str(), MeshTrackRecipe::default().interpolation.as_str()),
        ("root", "linear")
    );
    let clip = MeshClipRecipe { name: "walk".into(), tracks: vec![track], ..Default::default() };
    let recipe = MeshRecipe {
        id: "code_figure".into(),
        scale: Some(1.0),
        keep_origin: true,
        nodes: vec![node],
        parts: vec![part],
        clips: vec![clip],
        ..MeshRecipe::default()
    };
    let m = recipe.compile().unwrap();
    assert_eq!(m.clip_index("walk"), Some(0));
    let (lo, hi) = leg_bounds([-30.0, 0.0, 0.0]);
    let (l, h) = bounds(&m.posed_triangles(0, 0.5));
    assert!(near(l, lo, 2e-4) && near(h, hi, 2e-4));
    assert!(MeshRecipe::default().clips.is_empty());
    assert!(manifold_assets::MESH_INTERPOLATIONS.contains(&"step"));
}
