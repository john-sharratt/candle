//! `zenj-watch` — the logon task's launcher (`docs/zenj.md` §3.2): keep's
//! stable `zenj`, run in the console session and run again whenever it stops.
//!
//!   zenj\target\release\zenj-watch.exe --exe keep/stable/zenj.exe
//!       --log keep/state/zenj.trial.log --config zenj/zenj.yaml

use zenj::launcher::Launch;

fn main() {
    match Launch::parse(std::env::args().skip(1)) {
        Ok(launch) => launch.run(),
        Err(usage) => {
            eprintln!("usage: {usage}");
            std::process::exit(2);
        }
    }
}
