//! Windows MIDI Services' API implementation, `Windows.Devices.Midi2.dll`:
//! not yet part of Windows on BlackWorld's build, so zenj keeps Microsoft's
//! own copy in its data folder — taken once from the API's published
//! package (`microsoft/MIDI`, In-box Preview 11, the release whose metadata
//! is `midi2/`), checked against its known digest — and tells the loader to
//! look there. The API's classes are not registered, so `windows-core`
//! finds each by loading the DLL named after its namespace.

use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use zip::ZipArchive;

/// The published package holding the implementation.
pub const PACKAGE: &str = "https://github.com/microsoft/MIDI/releases/download/inbox-preview-11/Windows.Devices.Midi2.0.99.92-preview.11.nupkg";
/// The implementation's path in the package.
pub const IN_PACKAGE: &str = "runtimes/win-x64/native/Windows.Devices.Midi2.dll";
/// What the loader looks for.
pub const DLL: &str = "Windows.Devices.Midi2.dll";
/// The implementation's SHA-256: the copy the metadata in `midi2/` is for.
pub const DIGEST: &str = "db3544cac751f174da338fb43e754974a067432ce30ece9845cfcf3b3daa4cdc";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Whether `bytes` are the implementation whose digest is `digest`.
pub fn is(bytes: &[u8], digest: &str) -> bool {
    hex(&Sha256::digest(bytes)) == digest
}

/// The file `name` in the zip archive `package`.
pub fn extract(package: &[u8], name: &str) -> Result<Vec<u8>, String> {
    let mut zip = ZipArchive::new(Cursor::new(package)).map_err(|e| e.to_string())?;
    let mut file = zip
        .by_name(name)
        .map_err(|e| format!("{name} is not in the package: {e}"))?;
    let mut out = Vec::new();
    file.read_to_end(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

/// Put the implementation from `package` into `dir`, checked against
/// `digest`; where it is.
pub fn install(package: &[u8], dir: &Path, digest: &str) -> Result<PathBuf, String> {
    let dll = extract(package, IN_PACKAGE)?;
    if !is(&dll, digest) {
        return Err(format!(
            "the package's {DLL} is not the one zenj was built for"
        ));
    }
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(DLL);
    let part = dir.join(format!("{DLL}.part"));
    fs::write(&part, &dll).map_err(|e| format!("{}: {e}", part.display()))?;
    fs::rename(&part, &path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Whether `dir` holds the implementation already.
pub fn installed(dir: &Path) -> bool {
    fs::read(dir.join(DLL)).is_ok_and(|b| is(&b, DIGEST))
}

/// The implementation in `dir`, taken from the published package first if
/// it is not there.
pub async fn ensure(dir: &Path) -> Result<(), String> {
    if installed(dir) {
        return Ok(());
    }
    tracing::info!("taking Windows MIDI Services' API from {PACKAGE}");
    let package = reqwest::get(PACKAGE)
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("{PACKAGE}: {e}"))?
        .bytes()
        .await
        .map_err(|e| format!("{PACKAGE}: {e}"))?;
    install(&package, dir, DIGEST).map(|_| ())
}

/// Tell the loader to look in `dir` for the API's implementation.
#[cfg(windows)]
pub fn look_in(dir: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;

    use windows_sys::Win32::System::LibraryLoader::AddDllDirectory;

    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `wide` is a NUL-terminated path that outlives the call.
    let cookie = unsafe { AddDllDirectory(wide.as_ptr()) };
    if cookie.is_null() {
        return Err(format!(
            "{}: {}",
            dir.display(),
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    use super::*;

    fn package(dll: &[u8]) -> Vec<u8> {
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        zip.start_file("README.md", SimpleFileOptions::default())
            .unwrap();
        zip.write_all(b"readme").unwrap();
        zip.start_file(IN_PACKAGE, SimpleFileOptions::default())
            .unwrap();
        zip.write_all(dll).unwrap();
        zip.finish().unwrap().into_inner()
    }

    /// **The implementation is taken from its package only if it is the
    /// one built for**, and then it is installed where the loader looks.
    #[test]
    fn the_implementation_is_installed_only_when_it_is_the_one_built_for() {
        let dir = tempfile::tempdir().unwrap();
        let digest = "0a852575f6aeb43c391bdba33627c846b3bf4e32809849fcd10db44497121bff";
        assert!(is(b"the dll", digest));
        let path = install(&package(b"the dll"), dir.path(), digest).unwrap();
        assert_eq!(path, dir.path().join(DLL));
        assert_eq!(fs::read(path).unwrap(), b"the dll");
        assert_eq!(
            install(&package(b"another"), dir.path(), digest).unwrap_err(),
            "the package's Windows.Devices.Midi2.dll is not the one zenj was built for"
        );
        assert_eq!(
            extract(&package(b"x"), "nope")
                .unwrap_err()
                .split(':')
                .next(),
            Some("nope is not in the package")
        );
    }
}
