//! JA4H: an HTTP client's fingerprint, read from its request (FoxIO's JA4+
//! family) — the one fingerprint every request carries, through Cloudflare or
//! not.
//!
//! `ge11cr12enus_a1b2c3d4e5f6_c3d4e5f6a1b2_000000000000` reads as: GET, HTTP/1.1,
//! cookies sent, a referer sent, twelve other headers, `Accept-Language`
//! `en-us`; then the first twelve hex digits of the SHA-256 of the header names
//! in the order received, and of the cookie names sorted.
//!
//! **The fourth part, the hash of the cookies' values, is left as zeros.** The
//! values are the session itself, and a stable hash of a session in every
//! access line would name it to whoever reads the log.

use std::iter::repeat;

use axum::http::{header, HeaderMap, Method, Version};

use super::ja4::hash12;

/// A request's HTTP fingerprint.
pub fn ja4h(method: &Method, version: Version, headers: &HeaderMap) -> String {
    let m: String = method
        .as_str()
        .to_ascii_lowercase()
        .chars()
        .chain(repeat('0'))
        .take(2)
        .collect();
    let v = match version {
        Version::HTTP_09 => "09",
        Version::HTTP_10 => "10",
        Version::HTTP_11 => "11",
        Version::HTTP_2 => "20",
        Version::HTTP_3 => "30",
        _ => "00",
    };
    let cookie = if headers.contains_key(header::COOKIE) {
        'c'
    } else {
        'n'
    };
    let referer = if headers.contains_key(header::REFERER) {
        'r'
    } else {
        'n'
    };
    let names: Vec<&str> = headers
        .keys()
        .map(|k| k.as_str())
        .filter(|k| *k != "cookie" && *k != "referer")
        .collect();
    let lang: String = headers
        .get(header::ACCEPT_LANGUAGE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .chain(repeat('0'))
        .take(4)
        .collect();
    let mut cookies: Vec<String> = headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|c| c.split('=').next())
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .collect();
    cookies.sort();
    format!(
        "{m}{v}{cookie}{referer}{:02}{lang}_{}_{}_000000000000",
        names.len().min(99),
        hash12(&names.join(",")),
        hash12(&cookies.join(","))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn headers(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(*k, HeaderValue::from_static(v));
        }
        h
    }

    #[test]
    fn a_browser_request() {
        let h = headers(&[
            ("host", "tokera.com"),
            ("user-agent", "Mozilla/5.0"),
            ("accept-language", "en-US,en;q=0.9"),
            ("cookie", "tokera_session=secret; theme=dark"),
            ("referer", "https://tokera.com/"),
        ]);
        let f = ja4h(&Method::GET, Version::HTTP_11, &h);
        assert_eq!(
            f,
            format!(
                "ge11cr03enus_{}_{}_000000000000",
                hash12("host,user-agent,accept-language"),
                hash12("theme,tokera_session")
            )
        );
        assert!(!f.contains("secret"));
    }

    #[test]
    fn a_bare_client() {
        let h = headers(&[("host", "x"), ("accept", "*/*")]);
        assert_eq!(
            ja4h(&Method::POST, Version::HTTP_2, &h),
            format!(
                "po20nn020000_{}_000000000000_000000000000",
                hash12("host,accept")
            )
        );
    }
}
