//! Refuses sources that reach the CUDA legacy null stream — see
//! `lints/null_stream.rs` for the rule and why it holds here — and embeds the
//! reading adapters `reading_adapters/` holds (`docs/kv_reading_adapter.md`
//! §9), one `<trunk>.safetensors` per trunk, as `BOLT_ONS`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

include!("../lints/null_stream.rs");

/// Where the fitted adapters are kept, beside this file.
const ADAPTER_DIR: &str = "reading_adapters";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../lints/null_stream.rs");
    forbid_null_stream(&[
        Path::new("src"),
        Path::new("tests"),
        Path::new("examples"),
        Path::new("benches"),
    ]);
    embed_reading_adapters();
}

/// Write `$OUT_DIR/reading_adapters.rs`: `BOLT_ONS`, each adapter file of
/// `reading_adapters/` by name, its bytes included. An empty folder, or none,
/// embeds none.
fn embed_reading_adapters() {
    println!("cargo:rerun-if-changed={ADAPTER_DIR}");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let dir = manifest.join(ADAPTER_DIR);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|read| {
            read.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    let mut out = String::from(
        "/// The reading adapters `reading_adapters/` holds, by file name.\n\
         pub const BOLT_ONS: &[(&str, &[u8])] = &[\n",
    );
    for path in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("an adapter file's name is UTF-8");
        let _ = writeln!(
            out,
            "    ({name:?}, include_bytes!({:?})),",
            path.display().to_string()
        );
    }
    out.push_str("];\n");
    let target =
        PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("reading_adapters.rs");
    std::fs::write(&target, out).expect("writing the embedded adapters");
}
