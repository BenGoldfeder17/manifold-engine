//! The CPU reference tracer mixes the layers of a floor splat (issue #100) by the weights
//! `World::floor_material_weights` reports, as the GPU does. CPU only.

use manifold_core::builder::WorldBuilder;
use manifold_core::consts::mat;
use manifold_core::view::Camera;
use manifold_core::world::{FloorSplat, LevelMeta};
use manifold_render::reference::{
    PixelFilter, RefCamera, RefConfig, RefConstMaterial, RefCrop, RefEnvironment, RefScene, RefSky, RefSun,
    render_reference,
};
use std::f32::consts::FRAC_PI_2;

#[test]
fn reference_mixes_splat_layers_by_the_query_weights() {
    let mut b = WorldBuilder::new();
    let p = b.euclidean_room(3, 3, 0.0, 4.0, mat::CONCRETE, mat::PLASTER, mat::SKY, false, 0);
    b.open_boundary(&p);
    let centre = p.at(1, 1);
    b.cell_mut(p.at(2, 1)).floor_mat = mat::ASPHALT;
    // A soft layer rising to the east and a second, hard layer over the north-east corner.
    b.cell_mut(centre).floor_splat = Some(
        FloorSplat::new(mat::GRASS_TURF, [255, 255, 0, 0])
            .with_second(mat::ASPHALT, [0, 255, 0, 0])
            .with_border(0.3, 0.5),
    );
    let world = b.finish(LevelMeta::default());

    // Three grey levels, lit by an overhead sun: radiance is proportional to the mixed albedo.
    let albedo = [(mat::CONCRETE, 0.1f32), (mat::GRASS_TURF, 0.5), (mat::ASPHALT, 0.9)];
    let mut scene = RefScene::new(&world).with_all_materials(RefConstMaterial::lambert(0.0));
    let sun = RefSun::from_illuminance([0.0, 0.0, 1.0], 0.00465, 100_000.0, [1.0; 3]);
    scene.sky = RefSky { sun: Some(sun), environment: RefEnvironment::Black };
    for (m, a) in albedo {
        scene.cell_materials[m as usize] = Some(RefConstMaterial::physical([a; 3], 1.0, 0.0));
    }
    let cfg =
        RefConfig { spp: 4, max_bounces: 0, pixel_filter: PixelFilter::Centre, threads: 4, ..RefConfig::default() };
    let radiance = |cell: u32, x: f32, y: f32| {
        let cam = RefCamera::new(
            Camera {
                cell,
                pos: [x, y, 1.0],
                yaw: FRAC_PI_2,
                pitch: -FRAC_PI_2,
                fov_y: 0.2_f32.to_radians(),
                ..Camera::default()
            },
            2,
            2,
        );
        let img = render_reference(&scene, &cam, RefCrop::full(2, 2), &cfg).expect("render splat");
        assert_eq!(img.stats.nonfinite_samples, 0);
        img.radiance.iter().map(|p| p[0]).sum::<f32>() / img.radiance.len() as f32
    };
    // Radiance is `gain * albedo + offset` (the offset is the dielectric's specular share):
    // calibrate both on two plain cells, concrete (0.1) and asphalt (0.9).
    let (dark, light) = (radiance(p.at(0, 1), 0.5, 0.5), radiance(p.at(2, 1), 0.5, 0.5));
    let gain = (light - dark) / 0.8;
    let offset = dark - 0.1 * gain;
    assert!(gain > 0.0);
    let (mut mixed, mut second) = (0, 0);
    for (x, y) in [
        (0.1, 0.2),
        (0.35, 0.3),
        (0.5, 0.2),
        (0.65, 0.4),
        (0.9, 0.15),
        (0.6, 0.6),
        (0.85, 0.9),
        (0.3, 0.9),
    ] {
        let lw = world.floor_material_weights(centre, [x, y]).unwrap();
        let want: f32 = lw.iter().map(|&(m, w)| w * albedo.iter().find(|a| a.0 == m).unwrap().1).sum();
        let got = (radiance(centre, x, y) - offset) / gain;
        assert!((got - want).abs() < 0.02, "at ({x}, {y}): albedo {got}, the weights {lw:?} give {want}");
        mixed += lw.iter().filter(|e| e.1 > 0.02).count().min(2) - 1;
        second += (lw[2].1 > 0.5) as usize;
    }
    assert!(mixed >= 3 && second >= 1, "the sample points do not cover a mix ({mixed}) and the top layer ({second})");
}
