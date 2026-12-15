//! Requests no site of the estate ever needs, refused before routing: an
//! unknown method, an oversized target or header set, and a path that climbs
//! out of itself or smuggles a byte a router would read differently.

use axum::http::{HeaderMap, Method, Uri};

/// The longest request target (path and query) answered.
pub const MAX_TARGET: usize = 8 * 1024;
/// The most headers a request may carry, and their total size.
pub const MAX_HEADERS: usize = 100;
pub const MAX_HEADER_BYTES: usize = 32 * 1024;

/// Why a request was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unfit {
    Method,
    TargetTooLong,
    TooManyHeaders,
    HeadersTooLarge,
    Traversal,
    NullByte,
    Backslash,
}

impl Unfit {
    pub fn says(self) -> &'static str {
        match self {
            Unfit::Method => "method not allowed",
            Unfit::TargetTooLong => "request target too long",
            Unfit::TooManyHeaders => "too many headers",
            Unfit::HeadersTooLarge => "headers too large",
            Unfit::Traversal => "path traversal",
            Unfit::NullByte => "null byte",
            Unfit::Backslash => "backslash in path",
        }
    }
}

/// Whether a request is fit to route.
pub fn check(method: &Method, uri: &Uri, headers: &HeaderMap) -> Result<(), Unfit> {
    let allowed = [
        Method::GET,
        Method::HEAD,
        Method::POST,
        Method::PUT,
        Method::PATCH,
        Method::DELETE,
        Method::OPTIONS,
    ];
    if !allowed.contains(method) {
        return Err(Unfit::Method);
    }
    let target = uri.path_and_query().map_or(uri.path(), |pq| pq.as_str());
    if target.len() > MAX_TARGET {
        return Err(Unfit::TargetTooLong);
    }
    if headers.len() > MAX_HEADERS {
        return Err(Unfit::TooManyHeaders);
    }
    let bytes: usize = headers
        .iter()
        .map(|(k, v)| k.as_str().len() + v.len())
        .sum();
    if bytes > MAX_HEADER_BYTES {
        return Err(Unfit::HeadersTooLarge);
    }
    path_fit(uri.path())
}

/// The path checks, on the path as sent and as decoded once and twice — a
/// `%252e%252e` is a `..` to a router that decodes twice.
pub fn path_fit(path: &str) -> Result<(), Unfit> {
    let once = percent_decode(path);
    let twice = percent_decode(&once);
    for p in [path, once.as_str(), twice.as_str()] {
        if p.contains('\0') {
            return Err(Unfit::NullByte);
        }
        if p.contains('\\') {
            return Err(Unfit::Backslash);
        }
        if p.split('/').any(|seg| seg == "..") {
            return Err(Unfit::Traversal);
        }
    }
    Ok(())
}

/// `s` with each `%XX` replaced by its byte, read back as UTF-8 lossily; a `%`
/// not followed by two hex digits stays as it is.
pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderName, HeaderValue};

    fn uri(s: &str) -> Uri {
        s.parse().unwrap()
    }

    #[test]
    fn an_ordinary_request_is_fit() {
        let h = HeaderMap::new();
        for m in [Method::GET, Method::POST, Method::OPTIONS, Method::DELETE] {
            assert_eq!(check(&m, &uri("/papers/one-card-v2?x=1"), &h), Ok(()));
        }
        assert_eq!(check(&Method::GET, &uri("/a/b.c/..d/e"), &h), Ok(()));
    }

    #[test]
    fn methods_no_site_answers_are_refused() {
        let h = HeaderMap::new();
        assert_eq!(check(&Method::TRACE, &uri("/"), &h), Err(Unfit::Method));
        assert_eq!(check(&Method::CONNECT, &uri("/"), &h), Err(Unfit::Method));
        let propfind = Method::from_bytes(b"PROPFIND").unwrap();
        assert_eq!(check(&propfind, &uri("/"), &h), Err(Unfit::Method));
    }

    #[test]
    fn a_path_that_climbs_out_is_refused_however_it_is_spelled() {
        assert_eq!(path_fit("/a/../etc/passwd"), Err(Unfit::Traversal));
        assert_eq!(path_fit("/a/%2e%2e/etc"), Err(Unfit::Traversal));
        assert_eq!(path_fit("/a/%252e%252e/etc"), Err(Unfit::Traversal));
        assert_eq!(path_fit("/a/%2E%2E"), Err(Unfit::Traversal));
        assert_eq!(path_fit("/a%00.png"), Err(Unfit::NullByte));
        assert_eq!(path_fit("/a%5c..%5cwin.ini"), Err(Unfit::Backslash));
    }

    #[test]
    fn oversized_targets_and_header_sets_are_refused() {
        let long = format!("/{}", "a".repeat(MAX_TARGET));
        assert_eq!(
            check(&Method::GET, &uri(&long), &HeaderMap::new()),
            Err(Unfit::TargetTooLong)
        );
        let mut many = HeaderMap::new();
        for i in 0..=MAX_HEADERS {
            many.insert(
                HeaderName::from_bytes(format!("x-h{i}").as_bytes()).unwrap(),
                HeaderValue::from_static("1"),
            );
        }
        assert_eq!(
            check(&Method::GET, &uri("/"), &many),
            Err(Unfit::TooManyHeaders)
        );
        let mut big = HeaderMap::new();
        big.insert(
            "x-big",
            HeaderValue::from_str(&"a".repeat(MAX_HEADER_BYTES)).unwrap(),
        );
        assert_eq!(
            check(&Method::GET, &uri("/"), &big),
            Err(Unfit::HeadersTooLarge)
        );
    }

    #[test]
    fn decoding_reads_bytes_and_leaves_stray_percents() {
        assert_eq!(percent_decode("/a%20b%2Fc"), "/a b/c");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%zz%4"), "%zz%4");
    }
}
