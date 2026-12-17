//! Issue 118 follow-up: a `--sharpness` the user gave is the sharpness the frame uses, whichever
//! side of `--shading` it is on and whether or not it equals a shading model's default. It used
//! to be replaced when it happened to equal a default (`--sharpness 0.15 --shading stylised`
//! became 0.45, `--sharpness 0.45 --shading physical` became 0.15 on the frame).

use manifold_app::AppOptions;
use manifold_render::{PHYSICAL_RCAS_SHARPNESS, STYLISED_RCAS_SHARPNESS, ShadingModel};

fn parse(list: &[&str]) -> AppOptions {
    let args: Vec<String> = list.iter().map(|s| s.to_string()).collect();
    AppOptions::from_args(&args)
}

/// The sharpening the frame is given for the options' own shading model.
fn used(o: &AppOptions) -> f32 {
    o.render_config.effective_rcas_sharpness(o.render_config.shading)
}

#[test]
fn an_explicit_sharpness_is_the_one_used_in_either_order_and_for_every_value() {
    // Every explicit value, the two defaults included, on both models, `--sharpness` first and last.
    for shading in ["stylised", "physical"] {
        for value in ["0.0", "0.15", "0.3", "0.45", "1.0"] {
            let want: f32 = value.parse().unwrap();
            for order in [
                ["--sharpness", value, "--shading", shading],
                ["--shading", shading, "--sharpness", value],
            ] {
                let o = parse(&order);
                assert_eq!(o.render_config.shading, ShadingModel::from_name(shading).unwrap());
                assert_eq!(o.render_config.rcas_sharpness, want, "{order:?}");
                assert_eq!(used(&o), want, "{order:?} is replaced on the frame");
            }
        }
    }
    // Without `--shading` too.
    for value in ["0.15", "0.45"] {
        assert_eq!(used(&parse(&["--sharpness", value])), value.parse::<f32>().unwrap());
    }
}

#[test]
fn an_unset_sharpness_follows_the_shading_model() {
    assert_eq!(used(&parse(&[])), STYLISED_RCAS_SHARPNESS);
    assert_eq!(used(&parse(&["--shading", "stylised"])), STYLISED_RCAS_SHARPNESS);
    assert_eq!(used(&parse(&["--shading", "physical"])), PHYSICAL_RCAS_SHARPNESS);
    assert_eq!(used(&parse(&["--shading", "physical", "--shading", "stylised"])), STYLISED_RCAS_SHARPNESS);
    assert_eq!(used(&parse(&["--shading", "stylised", "--shading", "physical"])), PHYSICAL_RCAS_SHARPNESS);
    // A rejected value is not an explicit one.
    let o = parse(&["--sharpness", "7", "--shading", "physical"]);
    assert!(!o.render_config.rcas_sharpness_explicit);
    assert_eq!(used(&o), PHYSICAL_RCAS_SHARPNESS);
}
