//! Issue 118 follow-up: a sharpening default written for one shading model does not stay on the
//! other model's frames when code switches models by assigning `RenderConfig::shading`.

use manifold_render::{PHYSICAL_RCAS_SHARPNESS, RenderConfig, STYLISED_RCAS_SHARPNESS, ShadingModel};

fn effective(cfg: &RenderConfig) -> f32 {
    cfg.effective_rcas_sharpness(cfg.shading)
}

#[test]
fn a_model_switch_by_assignment_takes_the_new_models_default() {
    // What `--shading physical` leaves in the app's config.
    let before = RenderConfig::for_shading(ShadingModel::Physical);
    assert_eq!(before.rcas_sharpness, PHYSICAL_RCAS_SHARPNESS);

    // A dual-model game switches to stylised in `adjust_render_config` by assignment.
    let mut after = before;
    after.shading = ShadingModel::Stylised;
    // Without the carry, the stylised frame would be sharpened at the physical 0.15.
    assert_eq!(effective(&after), PHYSICAL_RCAS_SHARPNESS);
    after.follow_shading_change(&before);
    assert_eq!(after.rcas_sharpness, STYLISED_RCAS_SHARPNESS);
    assert_eq!(effective(&after), STYLISED_RCAS_SHARPNESS);

    // And back again.
    let mut back = after;
    back.shading = ShadingModel::Physical;
    back.follow_shading_change(&after);
    assert_eq!((back.rcas_sharpness, effective(&back)), (PHYSICAL_RCAS_SHARPNESS, PHYSICAL_RCAS_SHARPNESS));

    // The stylised default config switched to physical: 0.45 becomes 0.15 (it already read so).
    let base = RenderConfig::default();
    let mut phys = base;
    phys.shading = ShadingModel::Physical;
    phys.follow_shading_change(&base);
    assert_eq!(phys.rcas_sharpness, PHYSICAL_RCAS_SHARPNESS);
}

#[test]
fn a_sharpness_the_code_chose_is_kept() {
    let before = RenderConfig::for_shading(ShadingModel::Physical);
    // Changed together with the model: the code's value wins, even a model default.
    for own in [0.3_f32, 0.0, PHYSICAL_RCAS_SHARPNESS + 0.01] {
        let mut after = before;
        after.shading = ShadingModel::Stylised;
        after.rcas_sharpness = own;
        after.follow_shading_change(&before);
        assert_eq!(after.rcas_sharpness, own);
    }
    // Set by hand earlier (not a default of either model): kept across the switch.
    let before = RenderConfig { rcas_sharpness: 0.3, ..RenderConfig::for_shading(ShadingModel::Physical) };
    let mut after = before;
    after.shading = ShadingModel::Stylised;
    after.follow_shading_change(&before);
    assert_eq!(after.rcas_sharpness, 0.3);

    // No switch: nothing changes, whatever the value.
    let before = RenderConfig { rcas_sharpness: PHYSICAL_RCAS_SHARPNESS, ..RenderConfig::default() };
    let mut same = before;
    same.follow_shading_change(&before);
    assert_eq!(same, before);
}
