//! App-flag tests for `--shading` (R3a).

use manifold_app::{AppOptions, is_known_app_flag};
use manifold_render::ShadingModel;

#[test]
fn shading_flag_sets_the_render_config() {
    assert!(is_known_app_flag("--shading"));

    let args = vec!["--shading".to_string(), "physical".to_string()];
    let opts = AppOptions::from_args(&args);
    assert_eq!(opts.render_config.shading, ShadingModel::Physical);
    assert!(opts.unknown_flags.is_empty());

    let bad = vec!["--shading".to_string(), "fancy".to_string()];
    let opts_bad = AppOptions::from_args(&bad);
    assert_eq!(opts_bad.render_config.shading, ShadingModel::Stylised);
    assert!(opts_bad.unknown_flags.is_empty());
}
