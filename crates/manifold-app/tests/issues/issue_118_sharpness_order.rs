//! Issue 118 follow-up: a `--sharpness` the user gave is kept whichever side of `--shading` it
//! is on. It used to be overwritten when it happened to equal the other model's default
//! (`--sharpness 0.15 --shading stylised` became 0.45).

use manifold_app::AppOptions;
use manifold_render::{PHYSICAL_RCAS_SHARPNESS, STYLISED_RCAS_SHARPNESS, ShadingModel};

fn parse(list: &[&str]) -> AppOptions {
    let args: Vec<String> = list.iter().map(|s| s.to_string()).collect();
    AppOptions::from_args(&args)
}

#[test]
fn an_explicit_sharpness_survives_shading_in_either_order() {
    for (a, b) in [
        (["--sharpness", "0.15"], ["--shading", "stylised"]),
        (["--shading", "stylised"], ["--sharpness", "0.15"]),
    ] {
        let o = parse(&[a[0], a[1], b[0], b[1]]);
        assert_eq!(o.render_config.shading, ShadingModel::Stylised);
        assert_eq!(o.render_config.rcas_sharpness, 0.15, "{a:?} {b:?}");
        assert_eq!(o.render_config.effective_rcas_sharpness(ShadingModel::Stylised), 0.15);
    }
    // The other model's default value, given by hand for the model it belongs to, is kept too.
    let o = parse(&["--sharpness", "0.15", "--shading", "physical"]);
    assert_eq!(o.render_config.rcas_sharpness, PHYSICAL_RCAS_SHARPNESS);
    // Any other value is kept on both models.
    for shading in ["stylised", "physical"] {
        let before = parse(&["--sharpness", "0.3", "--shading", shading]);
        let after = parse(&["--shading", shading, "--sharpness", "0.3"]);
        assert_eq!(before.render_config.rcas_sharpness, 0.3, "{shading}");
        assert_eq!(after.render_config.rcas_sharpness, 0.3, "{shading}");
    }
}

#[test]
fn an_unset_sharpness_still_follows_the_shading_model() {
    assert_eq!(parse(&[]).render_config.rcas_sharpness, STYLISED_RCAS_SHARPNESS);
    assert_eq!(parse(&["--shading", "physical"]).render_config.rcas_sharpness, PHYSICAL_RCAS_SHARPNESS);
    assert_eq!(
        parse(&["--shading", "physical", "--shading", "stylised"]).render_config.rcas_sharpness,
        STYLISED_RCAS_SHARPNESS
    );
    // A rejected value is not an explicit one.
    assert_eq!(
        parse(&["--sharpness", "7", "--shading", "physical"]).render_config.rcas_sharpness,
        PHYSICAL_RCAS_SHARPNESS
    );
}
