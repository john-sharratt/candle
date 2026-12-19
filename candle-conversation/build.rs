//! Refuses sources that reach the CUDA legacy null stream — see
//! `lints/null_stream.rs` for the rule and why it holds here.

use std::path::Path;

include!("../lints/null_stream.rs");

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../lints/null_stream.rs");
    forbid_null_stream(&[
        Path::new("src"),
        Path::new("tests"),
        Path::new("examples"),
        Path::new("benches"),
    ]);
}
