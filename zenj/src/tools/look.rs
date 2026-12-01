//! `zenj_look`: a picture of rekordbox's window as it is now
//! (`rekordbox::shot`) — what the decks, the browser and any dialog show,
//! for seeing what the memory does not say.

use serde_json::{json, Value};
use tokio::task;

use super::{Answer, Dj, Tool};
use crate::rekordbox::shot::capture;

/// How wide the picture is by default, in pixels.
pub const WIDTH: usize = 1600;
/// The widest asked for.
const WIDEST: usize = 3840;

pub struct Look;

impl Tool for Look {
    const NAME: &'static str = "zenj_look";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "A picture of rekordbox's window on BlackWorld as it is now: the decks, the waveforms, the browser and any dialog it shows. Taking it draws the window once, which takes a moment but does not touch rekordbox.",
            "annotations": {"readOnlyHint": true},
            "inputSchema": {"type": "object", "properties": {
                "width": {"type": "integer", "description": "The widest the picture is, in pixels (default 1600): smaller for a glance, up to 3840 to read small text."}
            }},
        })
    }
}

pub async fn call(dj: &Dj, args: &Value) -> Answer {
    let width = args
        .get("width")
        .and_then(Value::as_u64)
        .map_or(WIDTH, |w| (w as usize).clamp(320, WIDEST));
    let exe = dj.rekordbox.exe.clone();
    let taken = task::spawn_blocking(move || {
        let shot = capture(&exe)?;
        let small = shot.shrink(width);
        let png = small.png()?;
        Ok::<_, String>((shot.width, shot.height, small.width, small.height, png))
    })
    .await;
    match taken {
        Ok(Ok((w, h, sw, sh, png))) => Answer::picture(
            format!("rekordbox's window, {w}×{h}, shown at {sw}×{sh}"),
            png,
        ),
        Ok(Err(why)) => Answer::error(why),
        Err(e) => Answer::error(format!("the picture could not be taken: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::fixture::dj;

    /// **No rekordbox, no picture**: the fixture's process is never running.
    #[tokio::test]
    async fn no_rekordbox_no_picture() {
        let (dj, _) = dj();
        assert_eq!(
            call(&dj, &json!({})).await,
            Answer::error("rekordbox is not running")
        );
    }

    /// **A picture goes after the text as a PNG image block**.
    #[test]
    fn a_picture_is_an_image_block() {
        let r = Answer::picture("seen", vec![1, 2, 3]).result();
        assert_eq!(
            r,
            json!({
                "content": [
                    {"type": "text", "text": "seen"},
                    {"type": "image", "data": "AQID", "mimeType": "image/png"}
                ],
                "isError": false,
            })
        );
    }
}
