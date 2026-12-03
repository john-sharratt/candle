//! The emulated Discord feed: a recording handed on as the voice transport
//! hands on what it hears (`docs/npcd_discord_voice.md` §5.1) — the mix of
//! the channel, 24 kHz mono, in 20 ms packets, one per Opus frame Discord
//! sends. Everything after the transport reads these packets alike, so a
//! recording stands in for a call wherever the network is not the thing being
//! tested.

use std::iter;

/// The mix's rate.
pub const SAMPLE_RATE: usize = 24_000;
/// One packet: 20 ms.
pub const PACKET_SAMPLES: usize = 480;

/// 16-bit little-endian samples as F32 in `[-1, 1)`.
pub fn from_s16le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| i16::from_le_bytes(b) as f32 / 32768.0)
        .collect()
}

/// `pcm` as packets, the last filled out with silence.
pub fn packets(pcm: &[f32]) -> impl Iterator<Item = Vec<f32>> + '_ {
    pcm.chunks(PACKET_SAMPLES).map(|c| {
        let mut p = c.to_vec();
        p.resize(PACKET_SAMPLES, 0.0);
        p
    })
}

/// `seconds` of silence, as packets.
pub fn silence(seconds: f32) -> impl Iterator<Item = Vec<f32>> {
    let n = (seconds * SAMPLE_RATE as f32 / PACKET_SAMPLES as f32).ceil() as usize;
    iter::repeat_n(vec![0.0; PACKET_SAMPLES], n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Samples read as the codec reads them: `i16 / 32768`.
    #[test]
    fn samples_read_as_signed_sixteen_bit() {
        let bytes = [0x00, 0x40, 0x00, 0xc0, 0xff, 0x7f, 0x01, 0x00];
        assert_eq!(
            from_s16le(&bytes),
            [0.5, -0.5, 32767.0 / 32768.0, 1.0 / 32768.0]
        );
    }

    /// 1000 samples are three packets, the last of them 40 samples of the
    /// recording and 440 of silence; a second of silence is 50 packets.
    #[test]
    fn a_recording_is_whole_packets() {
        let pcm: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let p: Vec<Vec<f32>> = packets(&pcm).collect();
        assert_eq!(p.len(), 3);
        assert!(p.iter().all(|x| x.len() == PACKET_SAMPLES));
        assert_eq!(p[2][..40], pcm[960..]);
        assert!(p[2][40..].iter().all(|&v| v == 0.0));
        assert_eq!(silence(1.0).count(), 50);
    }
}
