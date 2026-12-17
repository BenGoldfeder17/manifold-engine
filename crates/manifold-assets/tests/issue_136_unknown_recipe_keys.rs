//! Issue 136 follow-up: a misspelled key in a mesh recipe is an error that names the key and
//! lists the valid ones (`rotaton = [0, 90, 0]` used to compile as an unrotated part).

use manifold_assets::forge::MESH_TEMPLATES;
use manifold_assets::{MeshRecipe, asset_schema_example, mesh_recipe_from_template};

fn parse_err(src: &str) -> String {
    match toml::from_str::<MeshRecipe>(src) {
        Ok(_) => panic!("the recipe parses, an error was expected:\n{src}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_misspelled_key_is_an_error_at_every_level() {
    let cases = [
        ("id = \"k\"\ntarget_hieght = 1.0\n[[parts]]\nshape = \"box\"\n", "target_hieght", "target_height"),
        ("id = \"k\"\n[[parts]]\nshape = \"cone\"\nrotaton = [0.0, 90.0, 0.0]\n", "rotaton", "rotation"),
        (
            "id = \"k\"\n[[nodes]]\nname = \"a\"\nrotation_quaternion = [0.0, 0.0, 0.0, 1.0]\n",
            "rotation_quaternion",
            "rotation_quat",
        ),
        ("id = \"k\"\n[[clips]]\nname = \"walk\"\nlength = 1.0\n", "length", "duration"),
        (
            "id = \"k\"\n[[clips]]\nname = \"walk\"\n[[clips.tracks]]\nnode = \"root\"\ntimes = [0.0]\ntranslation = [[0.0, 0.0, 0.0]]\n",
            "translation",
            "position",
        ),
    ];
    for (src, bad, good) in cases {
        let e = parse_err(src);
        assert!(e.contains("unknown field") && e.contains(&format!("`{bad}`")), "{bad}: {e}");
        assert!(e.contains(&format!("`{good}`")), "the error for `{bad}` does not list `{good}`: {e}");
    }
}

#[test]
fn everything_the_engine_writes_still_parses() {
    // The schema example, and every template after a TOML round trip.
    toml::from_str::<MeshRecipe>(asset_schema_example("mesh")).expect("schema example parses");
    for template in MESH_TEMPLATES {
        let recipe = mesh_recipe_from_template("t", template, "#808080", "#ff8800", None, None).expect("template");
        let written = toml::to_string(&recipe).expect("template serialises");
        let back: MeshRecipe = toml::from_str(&written).unwrap_or_else(|e| panic!("{template}: {e}\n{written}"));
        assert_eq!(back.parts.len(), recipe.parts.len(), "{template}");
    }
}
