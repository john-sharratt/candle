//! The syncing line a supervisor restarts its trial limit on.
//!
//! A member that joins the cluster catches up on what the group wrote while it
//! was away before it serves (`docs/replicated_substrate.md` §7.6), and that
//! catch-up is as long as the backlog. `keep` rolls back a trial that does not
//! prove itself within its limit, so a build that was merely behind would be
//! rolled back for it. Each time a tenant's catch-up receives more, the process
//! prints a [`SYNCING`] line, and `keep` restarts the limit there: a catch-up
//! that keeps receiving is waited out, and one that stalls prints nothing and
//! runs the limit down.
//!
//! A repository's first pull from origin is sync data of the same kind: a
//! member with a new substrate takes every pack of a large repository before
//! it serves, and on 2026-10-25 a fresh `.5` was rolled back ten minutes into
//! pulling candle's history, answer by answer, with nothing wrong but its size.
//!
//! So is calibration's backlog. Every exemplar the store lacks is prefilled
//! before the member serves, and that runs as long as the exemplars are new,
//! not as the build: while an ingest backlog commits units faster than boots
//! calibrate them, a boot found 1,011 to run at ~0.7 a second, and keep rolled
//! back a sound build for it (BlackWorld, 2026-11-07). A calibration that keeps
//! sealing exemplars is waited out like a catch-up that keeps receiving.
//!
//! So is the tool sections' prefill. Every boot prefills zend's tool catalog
//! into its base conversation, and that runs as fast as the card prefills, not
//! as the build: WhiteWorld's 3090 prefills it at ~50 tokens a second, in about
//! seven minutes, and its boot of 4892 finished the catalog seven seconds
//! after keep's limit and was rolled back with nothing wrong (2026-11-11). A
//! prefill that keeps ingesting sections is waited out like the rest.
//!
//! So is opening the substrate. Its records are read before anything else, and
//! that runs as long as the log is, not as the build: WhiteWorld's 788,431
//! records took eight minutes after four of the model, every trial of the day
//! was rolled back at ten before it reached its catch-up, and the old build
//! came back each time with nothing wrong in the new one (2026-12-23). An open
//! that keeps reading records is waited out like the rest.
//!
//! Each step counts its own unit — records, packs, sections — so what a tenant
//! has received is kept per step: a step starting over from zero is new
//! progress, not a fall from where the last step ended.

use cluster::upgrade::switch::SYNCING;

use crate::loading::LoadingView;

/// The step ids whose progress is a backlog worked through: the substrate's
/// open and load, the catch-up both tenants give, a repository pull's packs,
/// the tool sections' prefill, and calibration's exemplars.
const SYNC_STEPS: [&str; 7] = [
    "opening",
    "substrate",
    "catchup",
    "pulling_repositories",
    "repositories",
    "sections",
    "calibrating_sections",
];

/// What one tenant had received at the previous look: the step it was on and
/// how far that step had come.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Received {
    step: Option<&'static str>,
    progressed: u64,
}

/// The syncing line to print for one tenant's newest load, or `None`.
///
/// `last` is what the tenant had received at the previous look, kept here for
/// the next one. A line is due only when the count has risen since, on the
/// same step or from zero on a new one: a sync standing still says nothing,
/// which is what lets a stalled one time out.
pub fn next_syncing_line(
    tenant: usize,
    view: Option<&LoadingView>,
    last: &mut Received,
) -> Option<String> {
    let view = view.filter(|v| SYNC_STEPS.contains(&v.current))?;
    let from = match last.step == Some(view.current) {
        true => last.progressed,
        false => 0,
    };
    let risen = view.progressed > from;
    *last = Received {
        step: Some(view.current),
        progressed: view.progressed,
    };
    risen.then(|| {
        format!(
            "{SYNCING} tenant {tenant} {}/{} {}",
            view.progressed, view.total, view.unit
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use cluster::upgrade::switch::is_syncing;

    const CATCH_UP: &str = "catchup";

    fn view(current: &'static str, progressed: u64) -> LoadingView {
        LoadingView {
            current,
            label: "",
            progress: 0.0,
            completed: Vec::new(),
            completed_labels: Vec::new(),
            progressed,
            total: 5_000,
            unit: "records".into(),
            detail: String::new(),
            elapsed_ms: 0,
            prefill_tokens: 0,
            prefill_tps: None,
            waiting_for: Vec::new(),
        }
    }

    /// **Received data prints a line; standing still prints none.** The line
    /// is one `keep` recognises, and it names what arrived.
    #[test]
    fn a_line_is_due_only_when_the_catch_up_has_received_more() {
        let mut last = Received::default();
        let line = next_syncing_line(0, Some(&view(CATCH_UP, 1_200)), &mut last).unwrap();
        assert_eq!(line, "INFO syncing tenant 0 1200/5000 records");
        assert!(is_syncing(&line));
        assert_eq!(
            next_syncing_line(0, Some(&view(CATCH_UP, 1_200)), &mut last),
            None
        );
        assert!(next_syncing_line(0, Some(&view(CATCH_UP, 1_201)), &mut last).is_some());
    }

    /// Another step's progress, a tenant already loaded, and a catch-up at
    /// nothing received yet say nothing: only sync data restarts the limit.
    #[test]
    fn nothing_but_received_sync_data_prints_a_line() {
        let mut last = Received::default();
        assert_eq!(
            next_syncing_line(0, Some(&view("model", 900)), &mut last),
            None
        );
        assert_eq!(next_syncing_line(0, None, &mut last), None);
        assert_eq!(
            next_syncing_line(0, Some(&view(CATCH_UP, 0)), &mut last),
            None
        );
    }

    /// A repository pull's packs are received data too, in either step.
    #[test]
    fn a_repository_pull_that_takes_packs_prints_a_line() {
        let mut last = Received::default();
        let line = next_syncing_line(0, Some(&view("pulling_repositories", 3)), &mut last).unwrap();
        assert_eq!(line, "INFO syncing tenant 0 3/5000 records");
        assert!(next_syncing_line(0, Some(&view("repositories", 4)), &mut last).is_some());
        assert_eq!(
            next_syncing_line(0, Some(&view("repositories", 4)), &mut last),
            None
        );
    }

    /// **Calibration that seals more exemplars prints a line**, and one that
    /// stands still prints none, so a stalled calibration still times out.
    #[test]
    fn a_calibration_that_seals_more_exemplars_prints_a_line() {
        let mut last = Received::default();
        let line =
            next_syncing_line(0, Some(&view("calibrating_sections", 3_355)), &mut last).unwrap();
        assert_eq!(line, "INFO syncing tenant 0 3355/5000 records");
        assert_eq!(
            next_syncing_line(0, Some(&view("calibrating_sections", 3_355)), &mut last),
            None
        );
        assert!(
            next_syncing_line(0, Some(&view("calibrating_sections", 3_356)), &mut last).is_some()
        );
    }

    /// **A tool-section prefill that ingests more prints a line**, and one
    /// that stands still prints none, so a stalled prefill still times out.
    #[test]
    fn a_section_prefill_that_ingests_more_prints_a_line() {
        let mut last = Received::default();
        let line = next_syncing_line(0, Some(&view("sections", 1_250)), &mut last).unwrap();
        assert_eq!(line, "INFO syncing tenant 0 1250/5000 records");
        assert_eq!(
            next_syncing_line(0, Some(&view("sections", 1_250)), &mut last),
            None
        );
        assert!(next_syncing_line(0, Some(&view("sections", 1_251)), &mut last).is_some());
    }

    /// A count that falls — a catch-up round that started over — is the new
    /// floor, and the next rise above it prints.
    #[test]
    fn a_catch_up_that_starts_over_is_counted_from_where_it_stands() {
        let mut last = Received::default();
        next_syncing_line(1, Some(&view(CATCH_UP, 4_000)), &mut last);
        assert_eq!(
            next_syncing_line(1, Some(&view(CATCH_UP, 10)), &mut last),
            None
        );
        assert!(next_syncing_line(1, Some(&view(CATCH_UP, 11)), &mut last).is_some());
    }

    /// **Opening the substrate that keeps reading prints a line**, as its
    /// load does after it.
    #[test]
    fn an_open_that_reads_more_records_prints_a_line() {
        let mut last = Received::default();
        let line = next_syncing_line(0, Some(&view("opening", 196_556)), &mut last).unwrap();
        assert_eq!(line, "INFO syncing tenant 0 196556/5000 records");
        assert_eq!(
            next_syncing_line(0, Some(&view("opening", 196_556)), &mut last),
            None
        );
        assert!(next_syncing_line(0, Some(&view("substrate", 2)), &mut last).is_some());
    }

    /// **A new step counts from zero**: the repositories' first packs after
    /// an open of 788,431 records are progress, though fewer.
    #[test]
    fn a_new_step_counts_from_zero() {
        let mut last = Received::default();
        next_syncing_line(0, Some(&view("opening", 788_431)), &mut last);
        assert!(next_syncing_line(0, Some(&view("repositories", 184)), &mut last).is_some());
        assert_eq!(
            next_syncing_line(0, Some(&view("repositories", 184)), &mut last),
            None
        );
        assert_eq!(
            next_syncing_line(0, Some(&view(CATCH_UP, 0)), &mut last),
            None,
            "a step at nothing has received nothing"
        );
    }
}
