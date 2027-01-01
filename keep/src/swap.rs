//! A service's binary and its companions (`companions`) put in as one, and
//! taken out as one.
//!
//! Every file is put in the way `place` puts in a stable file: the installed
//! one set aside beside itself, the staged one's bytes in its place. A trial
//! that proves itself lets everything set aside go; one that does not puts all
//! of it back. A companion that had nothing installed before it is removed
//! again.
//!
//! **A record of the swap lies on disk while companions are in question**, so a
//! keep stopped in the middle — by a crash, a power cut — leaves the next one
//! able to finish: back out, or, once the record says the trial was proven,
//! through. Without companions there is no record: the set-aside stable file
//! says by itself that a trial was cut short (`place::previous_of`).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::companions::Companion;
use crate::place::{
    discard_previous, install, keep_previous_as_last, previous_of, restore, set_aside,
};

/// What is on disk of a swap with companions: every file of it, the stable one
/// last.
#[derive(Debug, Serialize, Deserialize)]
struct Record {
    /// The trial proved itself: what is set aside is only to be let go.
    proven: bool,
    files: Vec<Placed>,
}

/// Where a file of the swap goes in, and whether one stood there before.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Placed {
    installed: PathBuf,
    had: bool,
}

/// How far putting the files in got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reached {
    Nothing,
    /// No companions, and the stable file is set aside.
    Stable,
    /// The record is written: it tells what to put back.
    Record,
}

/// One swap of a service's files.
pub struct Swap<'a> {
    trial: &'a Path,
    stable: &'a Path,
    companions: &'a [Companion],
    /// Where its record lies ([`record_of`]).
    record: &'a Path,
}

/// Where service `name`'s swap is recorded, under keep's state.
pub fn record_of(state: &Path, name: &str) -> PathBuf {
    state.join(format!("{name}.swap.json"))
}

impl<'a> Swap<'a> {
    pub fn new(
        trial: &'a Path,
        stable: &'a Path,
        companions: &'a [Companion],
        record: &'a Path,
    ) -> Swap<'a> {
        Swap {
            trial,
            stable,
            companions,
            record,
        }
    }

    pub fn stable(&self) -> &Path {
        self.stable
    }

    /// Put every file in, the companions first. Nothing is left in when one
    /// could not be, and why is said.
    pub fn put_in(&self) -> Result<(), String> {
        let mut at = Reached::Nothing;
        self.place(&mut at).map_err(|why| match self.undo(at) {
            Ok(()) => why,
            Err(e) => format!("{why}; and what was set aside was not put back: {e}"),
        })
    }

    fn place(&self, at: &mut Reached) -> Result<(), String> {
        if !self.companions.is_empty() {
            let files = self
                .companions
                .iter()
                .map(|c| c.installed.as_path())
                .chain([self.stable])
                .map(|installed| Placed {
                    installed: installed.to_path_buf(),
                    had: installed.exists(),
                })
                .collect();
            let record = Record {
                proven: false,
                files,
            };
            write(self.record, &record).map_err(|e| format!("the swap was not recorded: {e}"))?;
            *at = Reached::Record;
        }
        for c in self.companions {
            set_aside(&c.installed)
                .map_err(|e| format!("{} was not set aside: {e}", c.installed.display()))?;
            install(&c.staged, &c.installed)
                .map_err(|e| format!("{} was not installed: {e}", c.installed.display()))?;
        }
        set_aside(self.stable).map_err(|e| format!("the stable file was not set aside: {e}"))?;
        if *at == Reached::Nothing {
            *at = Reached::Stable;
        }
        install(self.trial, self.stable).map_err(|e| format!("the trial was not installed: {e}"))
    }

    /// Put back everything that was set aside; what the files ran has exited.
    pub fn take_out(&self) -> io::Result<()> {
        self.undo(match self.companions.is_empty() {
            true => Reached::Stable,
            false => Reached::Record,
        })
    }

    fn undo(&self, at: Reached) -> io::Result<()> {
        match at {
            Reached::Nothing => Ok(()),
            Reached::Stable => restore(self.stable),
            Reached::Record => finish(self.record),
        }
    }

    /// The trial is the service: let what was set aside go.
    pub fn settle(&self) -> io::Result<()> {
        if self.companions.is_empty() {
            return discard_previous(self.stable);
        }
        self.mark_proven()?;
        finish(self.record)
    }

    /// The new files are the service with no trial: each file they replaced is
    /// kept as its last, for a rollback by hand.
    pub fn accept(&self) -> io::Result<()> {
        self.mark_proven()?;
        keep_previous_as_last(self.stable)?;
        for c in self.companions {
            keep_previous_as_last(&c.installed)?;
        }
        finish(self.record)
    }

    fn mark_proven(&self) -> io::Result<()> {
        match read(self.record)? {
            Some(record) => write(
                self.record,
                &Record {
                    proven: true,
                    ..record
                },
            ),
            None => Ok(()),
        }
    }
}

/// Whether a swap of the service whose stable file is `stable` was cut short.
pub fn cut_short(stable: &Path, record: &Path) -> bool {
    previous_of(stable).exists() || record.exists()
}

/// End a swap that was cut short, the process its files ran stopped: a proven
/// one's set-aside files are let go, any other's are put back.
pub fn recover(stable: &Path, record: &Path) -> io::Result<()> {
    if record.exists() {
        return finish(record);
    }
    restore(stable)
}

/// End the swap `record` tells of, and remove the record last. No record is a
/// swap of a binary alone, which has nothing left to end here.
fn finish(record: &Path) -> io::Result<()> {
    let Some(swap) = read(record)? else {
        return Ok(());
    };
    for file in &swap.files {
        // One with nothing set aside that had a file before is that file: the
        // swap never reached it.
        let reached = !file.had || previous_of(&file.installed).exists();
        if swap.proven {
            discard_previous(&file.installed)?;
        } else if reached {
            restore(&file.installed)?;
        }
    }
    fs::remove_file(record)
}

fn read(record: &Path) -> io::Result<Option<Record>> {
    match fs::read(record) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Written beside itself and moved into place, so it is never read half
/// written.
fn write(path: &Path, record: &Record) -> io::Result<()> {
    let next = path.with_extension("next");
    fs::write(&next, serde_json::to_vec(record)?)?;
    fs::rename(&next, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::place::last_of;
    use crate::scratch::scratch;

    /// A server with a client beside it, and a packed folder that is new.
    struct Bed {
        dir: PathBuf,
        trial: PathBuf,
        stable: PathBuf,
        companions: Vec<Companion>,
        record: PathBuf,
    }

    impl Bed {
        fn new() -> Bed {
            let dir = scratch("swap");
            for folder in ["set", "live"] {
                fs::create_dir_all(dir.join(folder)).unwrap();
            }
            let at = |folder: &str, name: &str| dir.join(folder).join(name);
            for (folder, name, bytes) in [
                ("set", "server", "new server"),
                ("set", "client", "new client"),
                ("set", "packed", "new packed"),
                ("live", "server", "old server"),
                ("live", "client", "old client"),
            ] {
                fs::write(at(folder, name), bytes).unwrap();
            }
            let companions = ["client", "packed"]
                .map(|name| Companion {
                    staged: at("set", name),
                    installed: at("live", name),
                })
                .to_vec();
            Bed {
                trial: at("set", "server"),
                stable: at("live", "server"),
                companions,
                record: record_of(&dir, "game"),
                dir,
            }
        }

        fn swap(&self) -> Swap<'_> {
            Swap::new(&self.trial, &self.stable, &self.companions, &self.record)
        }

        /// What stands in the live folder, by name.
        fn live(&self) -> Vec<(String, String)> {
            let mut files: Vec<(String, String)> = fs::read_dir(self.dir.join("live"))
                .unwrap()
                .map(|e| e.unwrap())
                .map(|e| {
                    (
                        e.file_name().to_string_lossy().into_owned(),
                        fs::read_to_string(e.path()).unwrap(),
                    )
                })
                .collect();
            files.sort();
            files
        }

        fn is_old(&self) -> bool {
            self.live() == pairs(&[("client", "old client"), ("server", "old server")])
                && !self.record.exists()
        }

        fn is_new(&self) -> bool {
            self.live()
                == pairs(&[
                    ("client", "new client"),
                    ("packed", "new packed"),
                    ("server", "new server"),
                ])
                && !self.record.exists()
        }
    }

    impl Drop for Bed {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn pairs(files: &[(&str, &str)]) -> Vec<(String, String)> {
        files
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    /// **A proven swap leaves every new file and nothing beside them.**
    #[test]
    fn a_proven_swap_leaves_the_whole_set_in() {
        let bed = Bed::new();
        bed.swap().put_in().unwrap();
        assert!(cut_short(&bed.stable, &bed.record), "until it is settled");
        bed.swap().settle().unwrap();
        assert!(bed.is_new(), "{:?}", bed.live());
    }

    /// **A failed one brings all of them back together**, the file that was
    /// new to the folder gone again.
    #[test]
    fn a_failed_swap_brings_the_whole_set_back() {
        let bed = Bed::new();
        bed.swap().put_in().unwrap();
        bed.swap().take_out().unwrap();
        assert!(bed.is_old(), "{:?}", bed.live());
    }

    /// **A file that cannot go in leaves none of them in.**
    #[test]
    fn a_set_that_goes_in_only_in_part_comes_out() {
        for missing in ["server", "packed"] {
            let bed = Bed::new();
            fs::remove_file(bed.dir.join("set").join(missing)).unwrap();
            let why = bed.swap().put_in().unwrap_err();
            assert!(why.contains("was not installed"), "{why}");
            assert!(bed.is_old(), "without {missing}: {:?}", bed.live());
        }
    }

    /// **A keep stopped before the proof puts the set back, wherever it was
    /// stopped**: with everything in, and before the binary was reached.
    #[test]
    fn a_swap_cut_short_is_backed_out() {
        let bed = Bed::new();
        bed.swap().put_in().unwrap();
        recover(&bed.stable, &bed.record).unwrap();
        assert!(bed.is_old(), "{:?}", bed.live());

        let bed = Bed::new();
        bed.swap().put_in().unwrap();
        restore(&bed.stable).unwrap();
        assert!(cut_short(&bed.stable, &bed.record));
        recover(&bed.stable, &bed.record).unwrap();
        assert!(bed.is_old(), "{:?}", bed.live());
    }

    /// **One stopped after the proof is finished**, never backed out in part.
    #[test]
    fn a_proven_swap_cut_short_is_finished() {
        let bed = Bed::new();
        bed.swap().put_in().unwrap();
        bed.swap().mark_proven().unwrap();
        discard_previous(&bed.companions[0].installed).unwrap();
        recover(&bed.stable, &bed.record).unwrap();
        assert!(bed.is_new(), "{:?}", bed.live());
    }

    /// **Companions that cannot go in never touch a stable file that holds the
    /// trial's own bytes**: the same build put in again beside a broken set.
    #[test]
    fn a_stable_file_never_reached_is_left_alone() {
        let bed = Bed::new();
        fs::copy(&bed.trial, &bed.stable).unwrap();
        fs::remove_file(bed.dir.join("set/packed")).unwrap();
        bed.swap().put_in().unwrap_err();
        assert_eq!(fs::read_to_string(&bed.stable).unwrap(), "new server");
    }

    /// A binary alone leaves no record, and a first one rolled back leaves no
    /// stable file.
    #[test]
    fn a_binary_alone_needs_no_record() {
        let bed = Bed::new();
        let alone = Swap::new(&bed.trial, &bed.stable, &[], &bed.record);
        alone.put_in().unwrap();
        assert!(!bed.record.exists());
        alone.take_out().unwrap();
        assert!(bed.is_old(), "{:?}", bed.live());

        fs::remove_file(&bed.stable).unwrap();
        alone.put_in().unwrap();
        alone.take_out().unwrap();
        assert!(!bed.stable.exists());
    }

    /// **An accepted set keeps what it replaced as the last.**
    #[test]
    fn an_accepted_set_keeps_what_it_replaced() {
        let bed = Bed::new();
        bed.swap().put_in().unwrap();
        bed.swap().accept().unwrap();
        assert_eq!(
            bed.live(),
            pairs(&[
                ("client", "new client"),
                ("client.last", "old client"),
                ("packed", "new packed"),
                ("server", "new server"),
                ("server.last", "old server"),
            ])
        );
        assert!(last_of(&bed.stable).exists() && !bed.record.exists());
    }
}
