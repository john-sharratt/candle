//! A probe on the wire: base64 of a signature history (`encode_history`),
//! written from a probe's records and read back as the probe rows a scan
//! scores — the stored rows of each record (`docs/provenance_selection_v2.md`
//! §3.2).
//!
//! A history signed under parameters other than this process's is refused,
//! as the substrate's read paths refuse one.

use base64::engine::general_purpose::STANDARD;
use base64::Engine;

use candle_conversation::provenance::sig_v2::stored_probe;
use candle_conversation::provenance::{
    active_params, decode_history_for_scoring, encode_history, ProbeRows, SigRecord,
};

/// `sigs` on the wire: base64 of their history under this process's
/// parameters; empty when no model has published any.
pub fn encode_probe(sigs: &[SigRecord]) -> String {
    active_params()
        .map(|p| STANDARD.encode(encode_history(p, sigs)))
        .unwrap_or_default()
}

/// Each probe's rows, from base64 of its history; a probe that is not base64,
/// or not a history this process reads, is refused by index.
pub fn decode_probes(probes: &[String]) -> Result<Vec<Vec<ProbeRows>>, String> {
    probes
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let bytes = STANDARD
                .decode(p)
                .map_err(|e| format!("probe {i} is not base64: {e}"))?;
            let records = decode_history_for_scoring(&bytes)
                .ok_or_else(|| format!("probe {i} holds no signatures"))?;
            Ok(stored_probe(&records))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::provenance::sig_v2::fixtures::{activate, history, seeded_record};

    /// **A probe goes in as base64 of its history and comes out as its
    /// records' stored rows**; text that is not base64, or bytes that are no
    /// history, are refused by index.
    #[test]
    fn probes_decode_from_base64_and_bad_ones_are_named() {
        activate();
        let sigs = vec![seeded_record(1), seeded_record(2)];
        let wire = STANDARD.encode(history(&sigs));
        assert_eq!(encode_probe(&sigs), wire, "the wire form is the history's");
        assert_eq!(decode_probes(&[wire]).unwrap(), vec![stored_probe(&sigs)]);
        assert!(decode_probes(&["@@".into()])
            .unwrap_err()
            .starts_with("probe 0 is not base64"));
        assert_eq!(
            decode_probes(&[STANDARD.encode([1u8, 2, 3])]).unwrap_err(),
            "probe 0 holds no signatures"
        );
    }
}
