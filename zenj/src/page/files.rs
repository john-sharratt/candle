//! The page's own files, compiled in from `zenj/web/`: one page of HTML
//! whatever its address, its scripts, its style and Zen's globe.

use axum::extract::Path;
use axum::http::header::{CACHE_CONTROL, CONTENT_SECURITY_POLICY, CONTENT_TYPE};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

const HTML: &str = include_str!("../../web/index.html");

/// Only the page's own scripts run, and it talks to nothing but its server;
/// a song's artwork is a picture on its service's address.
const POLICY: &str = "default-src 'self'; img-src 'self' https: data:; \
style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'";

/// How long a browser keeps a file: a minute, so a new build is seen.
const KEEP: &str = "public, max-age=60";

const JS: &str = "text/javascript; charset=utf-8";

/// Each file by its name: its type and its bytes.
const FILES: &[(&str, &str, &[u8])] = &[
    (
        "dj.css",
        "text/css; charset=utf-8",
        include_bytes!("../../web/dj.css"),
    ),
    ("app.js", JS, include_bytes!("../../web/app.js")),
    ("clock.js", JS, include_bytes!("../../web/clock.js")),
    ("dom.js", JS, include_bytes!("../../web/dom.js")),
    ("home.js", JS, include_bytes!("../../web/home.js")),
    ("decks.js", JS, include_bytes!("../../web/decks.js")),
    ("mix.js", JS, include_bytes!("../../web/mix.js")),
    ("lights.js", JS, include_bytes!("../../web/lights.js")),
    ("visuals.js", JS, include_bytes!("../../web/visuals.js")),
    ("scenes.js", JS, include_bytes!("../../web/scenes.js")),
    ("requests.js", JS, include_bytes!("../../web/requests.js")),
    ("set.js", JS, include_bytes!("../../web/set.js")),
    ("listen.js", JS, include_bytes!("../../web/listen.js")),
    ("mixes.js", JS, include_bytes!("../../web/mixes.js")),
    ("stereo.js", JS, include_bytes!("../../web/stereo.js")),
    ("tv.js", JS, include_bytes!("../../web/tv.js")),
    ("people.js", JS, include_bytes!("../../web/people.js")),
    (
        "zen.png",
        PNG,
        include_bytes!("../../../web/content/common/brand/zen.png"),
    ),
];

/// The site switcher, as every page of the estate loads it.
const SHARED: &[(&str, &str, &[u8])] = &[
    (
        "estate.js",
        JS,
        include_bytes!("../../../web/content/common/lib/estate.js"),
    ),
    (
        "estate.css",
        "text/css; charset=utf-8",
        include_bytes!("../../../web/content/common/lib/estate.css"),
    ),
];

const PNG: &str = "image/png";
const SVG: &str = "image/svg+xml";

/// The mark of each site the switcher names.
const MARKS: &[(&str, &str, &[u8])] = &[
    (
        "tokera.png",
        PNG,
        include_bytes!("../../../web/content/common/brand/tokera.png"),
    ),
    (
        "zen.png",
        PNG,
        include_bytes!("../../../web/content/common/brand/zen.png"),
    ),
    (
        "npcd.svg",
        SVG,
        include_bytes!("../../../web/content/common/brand/npcd.svg"),
    ),
    (
        "zenj.svg",
        SVG,
        include_bytes!("../../../web/content/common/brand/zenj.svg"),
    ),
    (
        "battlecities.png",
        PNG,
        include_bytes!("../../../web/content/common/brand/battlecities.png"),
    ),
    (
        "yenbot.svg",
        SVG,
        include_bytes!("../../../web/content/common/brand/yenbot.svg"),
    ),
];

pub async fn page() -> Response {
    (
        [
            (CONTENT_TYPE, "text/html; charset=utf-8"),
            (CACHE_CONTROL, "no-cache"),
            (CONTENT_SECURITY_POLICY, POLICY),
        ],
        HTML,
    )
        .into_response()
}

pub async fn file(Path(name): Path<String>) -> Response {
    one_of(FILES, &name)
}

pub async fn shared(Path(name): Path<String>) -> Response {
    one_of(SHARED, &name)
}

pub async fn mark(Path(name): Path<String>) -> Response {
    one_of(MARKS, &name)
}

fn one_of(files: &'static [(&str, &str, &[u8])], name: &str) -> Response {
    match files.iter().find(|(n, _, _)| *n == name) {
        Some((_, kind, bytes)) => {
            ([(CONTENT_TYPE, *kind), (CACHE_CONTROL, KEEP)], *bytes).into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use web::site::tokera::page::ESTATE;

    use super::MARKS;

    /// **The switcher shows a mark for every site it names**, ZenJ's own among
    /// them.
    #[test]
    fn every_site_named_has_its_mark() {
        let named: Vec<String> = ESTATE
            .iter()
            .map(|(_, _, _, icon)| icon.to_string())
            .collect();
        let held: Vec<String> = MARKS
            .iter()
            .map(|(n, _, _)| format!("/brand/{n}"))
            .collect();
        assert_eq!(held, named);
        assert!(ESTATE.iter().any(|(id, ..)| *id == "zenj"));
    }
}
