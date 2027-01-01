//! Gives the executable's main thread 8 MB of stack on Windows, as Linux gives
//! it: the linker's default there is 1 MB, and both daemons open on that
//! thread, one inside the other (`host::run`). An unoptimised build passed the
//! 1 MB at startup.

use std::env;

/// 8 MB, in bytes.
const MAIN_STACK: u32 = 8 * 1024 * 1024;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let of = |name: &str| env::var(name).unwrap_or_default();
    if of("CARGO_CFG_TARGET_OS") == "windows" && of("CARGO_CFG_TARGET_ENV") == "msvc" {
        println!("cargo:rustc-link-arg-bins=/STACK:{MAIN_STACK}");
    }
}
