//! The transport's 20 ms packets into the parasite's 80 ms frames: four
//! packets a frame, nothing dropped, nothing waiting longer than the frame it
//! belongs to.

use candle_conversation::guest::realtime::FRAME_SAMPLES;

/// The samples of a frame not yet whole.
#[derive(Debug, Default)]
pub struct Framer {
    pending: Vec<f32>,
}

impl Framer {
    /// Take a packet; the frame it makes whole, if it does.
    pub fn push(&mut self, packet: &[f32]) -> Option<Vec<f32>> {
        self.pending.extend_from_slice(packet);
        if self.pending.len() < FRAME_SAMPLES {
            return None;
        }
        let rest = self.pending.split_off(FRAME_SAMPLES);
        Some(std::mem::replace(&mut self.pending, rest))
    }
}

/// A frame's loudness: the root mean square of its samples.
pub fn rms(frame: &[f32]) -> f32 {
    (frame.iter().map(|&v| v * v).sum::<f32>() / frame.len().max(1) as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discord::voice::feed::PACKET_SAMPLES;

    /// Four packets make a frame, in order; a fifth starts the next.
    #[test]
    fn four_packets_are_a_frame() {
        let mut f = Framer::default();
        let packet = |v: f32| vec![v; PACKET_SAMPLES];
        assert_eq!(f.push(&packet(1.0)), None);
        assert_eq!(f.push(&packet(2.0)), None);
        assert_eq!(f.push(&packet(3.0)), None);
        let frame = f.push(&packet(4.0)).unwrap();
        assert_eq!(frame.len(), FRAME_SAMPLES);
        assert_eq!(
            (frame[0], frame[480], frame[960], frame[1919]),
            (1.0, 2.0, 3.0, 4.0)
        );
        assert_eq!(f.push(&packet(5.0)), None);
    }

    /// `[3, 4]` has a root mean square of √12.5.
    #[test]
    fn loudness_is_the_root_mean_square() {
        assert_eq!(rms(&[3.0, 4.0]), 12.5f32.sqrt());
        assert_eq!(rms(&[]), 0.0);
    }
}
