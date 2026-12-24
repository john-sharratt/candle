//! Decks heard together: never more than two; two only in tempo and in
//! phase with each other, in the same time or half or double it; never both
//! basslines up for long; never two keys that clash.

use super::episode::{Episode, Span};
use super::failure::{Failure, Rule};
use super::moment::{in_time, Moment, Seen};
use super::Check;
use crate::music::KeyFit;

/// A deck's level over which it counts in a blend.
pub const IN_BLEND: f32 = 0.2;
/// The widest tempo gap two decks heard together may have.
pub const BPM_GAP: f32 = 0.5;
/// The widest beat gap, as a share of a beat.
pub const PHASE_GAP: f64 = 0.05;
/// A deck's bass in the master over which it is a bassline.
pub const BASS: f32 = 0.6;
/// A deck's level over which its key is heard.
pub const KEYED: f32 = 0.3;
/// Beats each fault may last before it is one: a herd or a trainwreck a
/// beat, two basses or two keys two bars.
pub const HERD_BEATS: f64 = 1.0;
pub const WRECK_BEATS: f64 = 1.0;
pub const CLASH_BEATS: f64 = 8.0;

#[derive(Default)]
pub struct Herd {
    herd: Episode,
    most: usize,
    wreck: Episode,
    wreck_pair: (u8, u8),
    worst: (f32, f64),
    bass: Episode,
    bass_pair: (u8, u8),
    key: Episode,
    key_pair: (u8, u8),
    keys: String,
}

fn pair_of(a: &Seen, b: &Seen) -> (u8, u8) {
    (a.number.min(b.number), a.number.max(b.number))
}

fn at(s: &Span, rule: Rule, what: String) -> Failure {
    Failure {
        at: s.from,
        phase: s.phase,
        rule,
        what,
    }
}

impl Herd {
    fn tell(&mut self, which: Rule, s: Option<Span>, out: &mut Vec<Failure>) {
        let Some(s) = s else { return };
        let secs = s.ms / 1000.0;
        let f = match which {
            Rule::Herd => at(
                &s,
                which,
                format!("{} decks heard at once for {secs:.1} s", self.most),
            ),
            Rule::Trainwreck => at(
                &s,
                which,
                format!(
                    "decks {} and {} apart by {:.2} BPM and {:.3} of a beat for {secs:.1} s",
                    self.wreck_pair.0, self.wreck_pair.1, self.worst.0, self.worst.1
                ),
            ),
            Rule::BassClash => at(
                &s,
                which,
                format!(
                    "both basslines up on decks {} and {} for {secs:.1} s",
                    self.bass_pair.0, self.bass_pair.1
                ),
            ),
            _ => at(
                &s,
                which,
                format!(
                    "{} heard together on decks {} and {} for {secs:.1} s",
                    self.keys, self.key_pair.0, self.key_pair.1
                ),
            ),
        };
        out.push(f);
    }

    fn close(&mut self, out: &mut Vec<Failure>, beat_ms: f64) {
        let s = self.herd.close(HERD_BEATS * beat_ms);
        self.tell(Rule::Herd, s, out);
        let s = self.wreck.close(WRECK_BEATS * beat_ms);
        self.tell(Rule::Trainwreck, s, out);
        let s = self.bass.close(CLASH_BEATS * beat_ms);
        self.tell(Rule::BassClash, s, out);
        let s = self.key.close(CLASH_BEATS * beat_ms);
        self.tell(Rule::KeyClash, s, out);
    }
}

impl Check for Herd {
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        let beat = m.beat_ms();
        let (at_, phase, step) = (m.at, m.phase, m.step_ms);

        let heard = m.heard().count();
        if !self.herd.running() {
            self.most = 0;
        }
        self.most = self.most.max(heard);
        let s = self
            .herd
            .step(heard > 2, at_, phase, step, HERD_BEATS * beat);
        self.tell(Rule::Herd, s, out);

        let pair = m.pair();
        // Each fault is of one pair: another pair is another fault.
        let p = pair.map(|(a, b)| pair_of(a, b));
        if p.is_some_and(|p| p != self.wreck_pair) {
            let s = self.wreck.close(WRECK_BEATS * beat);
            self.tell(Rule::Trainwreck, s, out);
            let s = self.bass.close(CLASH_BEATS * beat);
            self.tell(Rule::BassClash, s, out);
            let s = self.key.close(CLASH_BEATS * beat);
            self.tell(Rule::KeyClash, s, out);
        }

        let wreck = pair.filter(|(a, b)| a.level > IN_BLEND && b.level > IN_BLEND);
        let gaps = wreck.map(|(a, b)| in_time(a, b));
        let wrecked = gaps.is_some_and(|(bpm, ph)| bpm > BPM_GAP || ph > PHASE_GAP);
        if !self.wreck.running() {
            self.worst = (0.0, 0.0);
        }
        if let (true, Some((bpm, ph))) = (wrecked, gaps) {
            self.worst = (self.worst.0.max(bpm), self.worst.1.max(ph));
        }
        let s = self
            .wreck
            .step(wrecked, at_, phase, step, WRECK_BEATS * beat);
        self.tell(Rule::Trainwreck, s, out);

        let basses = pair.filter(|(a, b)| a.low > BASS && b.low > BASS);
        let s = self
            .bass
            .step(basses.is_some(), at_, phase, step, CLASH_BEATS * beat);
        self.tell(Rule::BassClash, s, out);

        let clash = pair
            .filter(|(a, b)| a.level > KEYED && b.level > KEYED && !a.drums && !b.drums)
            .and_then(|(a, b)| {
                let (ka, kb) = (a.key?, b.key?);
                (ka.fit(kb) == KeyFit::Clash).then(|| format!("{ka} and {kb}"))
            });
        if let Some(k) = &clash {
            self.keys = k.clone();
        }
        let s = self
            .key
            .step(clash.is_some(), at_, phase, step, CLASH_BEATS * beat);
        self.tell(Rule::KeyClash, s, out);

        if let Some(p) = p {
            self.wreck_pair = p;
            self.bass_pair = p;
            self.key_pair = p;
        }
    }

    fn finish(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        self.close(out, m.beat_ms());
    }
}

#[cfg(test)]
mod tests {
    use crate::music::track::fixture::club;
    use crate::sim::judge::tests::{at, Rig};

    fn told(r: Rig) -> Vec<String> {
        r.verdict()
            .failures
            .iter()
            .filter(|f| {
                matches!(
                    f.rule,
                    super::Rule::Herd
                        | super::Rule::Trainwreck
                        | super::Rule::BassClash
                        | super::Rule::KeyClash
                )
            })
            .map(|f| f.to_string())
            .collect()
    }

    fn rig(keys: [&str; 3], bpm: [f32; 3]) -> Rig {
        let mut r = Rig::new(
            vec![
                club("a", bpm[0], keys[0], 0.5),
                club("b", bpm[1], keys[1], 0.5),
                club("c", bpm[2], keys[2], 0.5),
            ],
            at(22, 0),
        );
        r.play(1, "a");
        r.run(16_000.0);
        r
    }

    /// **A blend in tempo and phase, the incoming's bass cut until the swap,
    /// is clean.**
    #[test]
    fn a_clean_blend() {
        let mut r = rig(["8A", "9A", "8A"], [120.0; 3]);
        r.play(2, "b");
        r.rb.decks[1].eq[2] = 0.0;
        r.rb.decks[1].fader = 0.6;
        r.run(8_000.0);
        r.rb.decks[0].eq[2] = 0.0;
        r.rb.decks[1].eq[2] = 0.5;
        r.run(8_000.0);
        r.rb.decks[0].playing = false;
        r.run(1_000.0);
        assert!(told(r).is_empty());
    }

    /// **A key is judged as it is heard**: a clash shifted a semitone to a
    /// key that mixes is none.
    #[test]
    fn a_shifted_key_is_judged_as_heard() {
        let mut r = rig(["8A", "3B", "8A"], [120.0; 3]);
        r.play(2, "b");
        r.rb.decks[1].eq[2] = 0.0;
        r.rb.decks[1].fader = 1.0;
        r.rb.decks[1].shift = -1;
        r.run(14_000.0);
        assert_eq!(told(r), Vec::<String>::new());
    }

    /// **Drums have no key**: a next whose keys clash is no clash while its
    /// mids are out, and one once they are back.
    #[test]
    fn a_deck_on_its_drums_has_no_key() {
        let mut r = rig(["8A", "2B", "8A"], [120.0; 3]);
        r.play(2, "b");
        r.rb.decks[1].eq[2] = 0.0;
        r.rb.decks[1].fader = 1.0;
        r.rb.decks[1].eq[1] = 0.0;
        r.run(8_000.0);
        r.rb.decks[1].eq[1] = 0.5;
        r.run(6_000.0);
        r.rb.decks[0].playing = false;
        r.run(1_000.0);
        assert_eq!(
            told(r),
            ["22:00:24.005 [the party] key clash: 8A and 2B heard together on decks 1 and 2 for 6.0 s"]
        );
    }

    /// **Started half a beat late at 2 BPM over: a trainwreck; both basses
    /// up and keys apart: a bass clash and a key clash; a third deck: a
    /// herd.**
    #[test]
    fn a_trainwreck_two_basses_two_keys_and_a_herd() {
        let mut r = rig(["8A", "2B", "8A"], [120.0, 122.0, 120.0]);
        r.play(2, "b");
        r.rb.decks[1].position_ms = 250.0;
        r.rb.decks[1].fader = 0.8;
        r.run(6_000.0);
        r.rb.decks[1].playing = false;
        r.run(1_000.0);
        r.play(3, "c");
        r.rb.decks[2].position_ms = r.rb.decks[0].position_ms;
        r.play(2, "b");
        r.rb.decks[1].bpm = 120.0;
        let beat = r.rb.decks[0].beat();
        r.rb.decks[1].phase_to(beat);
        r.run(2_000.0);
        r.rb.decks[2].playing = false;
        r.rb.decks[1].playing = false;
        r.run(1_000.0);
        assert_eq!(
            told(r),
            [
                "22:00:16.005 [the party] trainwreck: decks 1 and 2 apart by 2.00 BPM and 0.491 of a beat for 6.0 s",
                "22:00:16.005 [the party] bass clash: both basslines up on decks 1 and 2 for 6.0 s",
                "22:00:16.005 [the party] key clash: 8A and 2B heard together on decks 1 and 2 for 6.0 s",
                "22:00:23.005 [the party] thundering herd: 3 decks heard at once for 2.0 s",
            ]
        );
    }
}
