//! tokera.com — the home page, the blog, and the papers.
//!
//! This site has no daemon behind it. `web` is its backend, which is why the
//! router lives here rather than in a separate service: the whole of it is
//! reading markdown off disk and wrapping it in a shell, and a process to do
//! that would be a process to deploy, monitor and restart for no gain.
//!
//! Everything is server-rendered. Papers are long documents people deep-link
//! into, quote, print and read on bad connections; a page that needs a bundle
//! to execute before it shows a sentence fails all four.

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, State as AxState};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::Router;

use crate::asset::respond_typed;
use crate::config::Cache as Policy;
use crate::content::{Roots, Stamped};
use crate::markdown::{Cache, Post};

pub mod blog;
pub mod discovery;
pub mod home;
pub mod page;
pub mod papers;

use page::{Kind, Meta, Nav, Width};
use papers::Manifest;

/// The type every page is answered as.
pub const HTML: &str = "text/html; charset=utf-8";

pub struct State {
    pub roots: Roots,
    /// Where the manifested papers are read from. `None` when the site has no
    /// `papers:` directory configured — the section then says so rather than
    /// showing an empty list that looks like a content problem.
    pub papers_dir: Option<PathBuf>,
    /// The rendered documents, by their file.
    pub cache: Cache,
    /// How long a page may be reused — the server's age for its files.
    pub policy: Policy,
    /// Each post's front matter as last parsed, per version of its file:
    /// `None` for a draft or one that does not parse, so a broken file is not
    /// parsed again on every request.
    pub posts: Stamped<Option<Arc<Post>>>,
    /// The papers manifest as last parsed, per version of `papers.yaml`.
    pub manifest: Stamped<Arc<Manifest>>,
}

/// `html`, answered as a file is: tagged, gzipped where the client takes it,
/// `304` to a client already holding it, and kept for the short age. No page
/// reads a cookie or an identity — sign-in is filled in by `/lib/auth.js` —
/// so `public` is right for every one.
pub fn page_answer(state: &State, html: String, req: &HeaderMap) -> Response {
    respond_typed(HTML, Bytes::from(html), state.policy, req)
}

/// The site's routes. Mounted at the prefixes the site table gives them, so
/// this is the whole of tokera.com apart from its static assets.
pub fn router(roots: Roots, papers_dir: Option<PathBuf>, policy: Policy) -> Router {
    let state = Arc::new(State {
        roots,
        papers_dir,
        cache: Cache::new(),
        policy,
        posts: Stamped::default(),
        manifest: Stamped::default(),
    });

    Router::new()
        .route(
            "/",
            get(|AxState(s): AxState<Arc<State>>, headers: HeaderMap| async move {
                home::show(s.policy, &headers)
            }),
        )
        .route(
            "/blog",
            get(|AxState(s): AxState<Arc<State>>, headers: HeaderMap| async move {
                blog::index(s, &headers).await
            }),
        )
        .route(
            "/blog/:slug",
            get(
                |AxState(s): AxState<Arc<State>>,
                 Path(slug): Path<String>,
                 headers: HeaderMap| async move { blog::show(s, &slug, &headers).await },
            ),
        )
        .route(
            "/papers",
            get(|AxState(s): AxState<Arc<State>>| papers::index(s)),
        )
        .route(
            "/papers/:slug",
            get(
                |AxState(s): AxState<Arc<State>>,
                 Path(slug): Path<String>,
                 headers: HeaderMap| async move { papers::show(s, &slug, &headers).await },
            ),
        )
        // What a crawler and a feed reader ask for before a page — generated
        // from the same walk the index uses, so they cannot fall behind it.
        .route("/robots.txt", get(discovery::robots))
        .route(
            "/sitemap.xml",
            get(|AxState(s): AxState<Arc<State>>| discovery::sitemap(s)),
        )
        .route(
            "/blog/feed.xml",
            get(|AxState(s): AxState<Arc<State>>| discovery::feed(s)),
        )
        .fallback(|| async { not_found(Nav::Home, "There is nothing at that address.") })
        .with_state(state)
}

/// A 404 that is a page, because everything this site serves is a page.
pub fn not_found(nav: Nav, detail: &str) -> Response {
    (StatusCode::NOT_FOUND, message(nav, "Not found", detail)).into_response()
}

/// Something is wrong with the content rather than with the request — the
/// distinction matters, because one of these is the author's problem to fix.
pub fn oops(nav: Nav, detail: &str) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        message(nav, "That did not work", detail),
    )
        .into_response()
}

fn message(nav: Nav, heading: &str, detail: &str) -> Html<String> {
    let meta = Meta {
        heading,
        subtitle: None,
        byline: None,
        description: detail,
        nav,
        width: Width::Reading,
        // An error page has no address of its own — see [`Kind::Error`].
        path: "/",
        kind: Kind::Error,
        image: None,
        published: None,
        cited: None,
    };
    Html(format!(
        "{}{}<p class=\"empty\">{}</p>{}",
        page::head(&meta),
        page::title_block(&meta),
        page::esc(detail),
        page::foot()
    ))
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;
    use axum::body::Body;
    use axum::http::{header, Request};
    use flate2::read::GzDecoder;
    use sha2::{Digest, Sha256};
    use tower::ServiceExt;

    use crate::asset::tag_of;

    fn content_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("content")
    }

    fn site() -> Router {
        let roots = Roots::disk(&[content_root().join("tokera"), content_root().join("common")]);
        let docs = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("docs")
            .canonicalize()
            .expect("the repo's docs/ directory");
        router(roots, Some(docs), POLICY)
    }

    /// The shipped policy: a minute for pages and code.
    const POLICY: Policy = Policy {
        short_secs: 60,
        long_secs: 900,
    };

    async fn get(path: &str) -> (StatusCode, String) {
        let res = site()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = res.status();
        let bytes = axum::body::to_bytes(res.into_body(), 64 << 20)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    /// `GET`, following one redirect. `/papers` opens the top paper.
    async fn follow(path: &str) -> (StatusCode, String) {
        let (status, body) = get(path).await;
        if status != StatusCode::TEMPORARY_REDIRECT && status != StatusCode::FOUND {
            return (status, body);
        }
        let res = site()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let to = res
            .headers()
            .get(axum::http::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .expect("a redirect names a location")
            .to_string();
        get(&to).await
    }

    /// The post slugs the blog index lists, in its order.
    ///
    /// Read off the entry headings rather than off every `/blog/` link on the
    /// page: the `<head>` of every page also links the generated feed at
    /// `/blog/feed.xml`, and a scrape that takes any `href="/blog/` counts that
    /// as the first post.
    fn listed_slugs(index: &str) -> Vec<String> {
        index
            .split("<h2><a href=\"/blog/")
            .skip(1)
            .filter_map(|s| s.split('"').next())
            .map(str::to_owned)
            .collect()
    }

    #[tokio::test]
    async fn the_three_sections_render() {
        for path in ["/", "/blog", "/papers"] {
            let (status, html) = follow(path).await;
            assert_eq!(status, 200, "{path}");
            assert!(html.contains("<!doctype html>"), "{path}");
            assert!(html.contains("site-nav"), "{path} has no nav");
        }
    }

    #[tokio::test]
    async fn papers_opens_the_top_of_the_manifest_rather_than_a_chooser() {
        let manifest = papers::Manifest::parse(
            &std::fs::read_to_string(content_root().join("tokera").join("papers.yaml")).unwrap(),
        )
        .unwrap();
        let top = &manifest.papers[0];

        let res = site()
            .oneshot(
                Request::builder()
                    .uri("/papers")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        // Temporary, never permanent: the target moves when a paper is added to
        // the top of the manifest, and a 301 would be cached against that.
        assert_eq!(res.status(), StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(
            res.headers()
                .get(axum::http::header::LOCATION)
                .and_then(|v| v.to_str().ok()),
            Some(format!("/papers/{}", top.slug).as_str())
        );

        // And what you land on is that paper, already open.
        let (status, html) = follow("/papers").await;
        assert_eq!(status, 200);
        assert!(
            html.contains("<article class=\"prose paper\">"),
            "no document"
        );
        assert!(html.contains(&page::esc(&top.title)));
    }

    /// The index leads with the featured posts, in the order they name, and
    /// only then falls back to newest-first.
    ///
    /// This is an editorial decision rather than a mechanical one — which is
    /// exactly why it needs pinning. A mistyped `feature:` silently reorders the
    /// front of the site, and nothing about the page looks broken afterwards.
    #[tokio::test]
    async fn the_blog_leads_with_the_featured_posts_in_order() {
        let (status, html) = get("/blog").await;
        assert_eq!(status, 200);

        let seen = listed_slugs(&html);

        let expected = [
            "retrieved-is-not-read",
            "one-card-the-final-paper",
            "what-one-gpu-can-do",
            "waves-and-the-pcie-bottleneck",
            "palquant-per-block",
            "battle-cities-coming-soon",
            "one-card-unbounded-context",
        ];
        assert!(
            seen.len() > expected.len(),
            "the index listed almost nothing: {seen:?}"
        );
        assert_eq!(
            &seen[..expected.len()],
            &expected,
            "featured posts are not leading the index in order"
        );

        // And the tail is still date-descending, so opting out of `feature`
        // keeps the behaviour every other post relies on.
        let manifest_dates: Vec<String> = seen[expected.len()..]
            .iter()
            .map(|slug| {
                let path = content_root()
                    .join("tokera")
                    .join(blog::DIR)
                    .join(format!("{slug}.md"));
                let src = std::fs::read_to_string(&path).expect("a listed post exists on disk");
                let (post, _) =
                    crate::markdown::frontmatter::post(&src).expect("a listed post parses");
                post.date
            })
            .collect();
        let mut sorted = manifest_dates.clone();
        sorted.sort_by(|a, b| b.cmp(a));
        assert_eq!(
            manifest_dates, sorted,
            "the unfeatured tail is not newest-first"
        );
    }

    /// A paper carries the apparatus that makes it citable: the archived date,
    /// the DOI, and a citation a reader can lift.
    ///
    /// The date is the point of the test. It establishes priority, and it is
    /// only worth anything if it matches the deposit — a page that disagrees
    /// with the archive it is citing is worse than a page with no date at all.
    #[tokio::test]
    async fn a_paper_states_its_archived_date_and_doi() {
        let manifest = papers::Manifest::parse(
            &std::fs::read_to_string(content_root().join("tokera").join("papers.yaml")).unwrap(),
        )
        .expect("papers.yaml parses");
        for p in &manifest.papers {
            if p.doi.is_empty() {
                continue;
            }
            let (status, html) = get(&format!("/papers/{}", p.slug)).await;
            assert_eq!(status, 200, "{}", p.slug);

            assert!(
                html.contains(&format!("<time datetime=\"{}\">", p.published)),
                "{}: no machine-readable archived date",
                p.slug
            );
            assert!(
                html.contains(&format!("https://doi.org/{}", p.doi)),
                "{}: the DOI is not resolvable from the page",
                p.slug
            );
            // The citation has to carry the deposit year, not this year.
            // `get` rather than a slice: a paper with a DOI but a malformed
            // date should fail this assertion with something a reader can act
            // on, not panic inside the test harness.
            let year = p
                .published
                .get(..4)
                .unwrap_or_else(|| panic!("{}: `published` is not an ISO date", p.slug));
            assert!(
                html.contains(&format!("({year})")),
                "{}: citation is missing the deposit year {year}",
                p.slug
            );
            assert!(
                html.contains("data-act=\"print\"") && html.contains("data-act=\"copy\""),
                "{}: missing the print/copy controls",
                p.slug
            );
            if !p.pdf.is_empty() {
                assert!(
                    html.contains(&page::esc(&p.pdf)),
                    "{}: no download link to the deposited PDF",
                    p.slug
                );
            }
        }
    }

    /// A paper's figures are raw inline SVG, like a post's, and break the same
    /// way: a blank line inside one closes its HTML block, and the remainder is
    /// re-parsed as an escaped code block or as `<p>` paragraphs inside the
    /// `<svg>`. Every figure of every published paper must come through whole.
    #[tokio::test]
    async fn every_published_paper_keeps_its_figures_whole() {
        let manifest = papers::Manifest::parse(
            &std::fs::read_to_string(content_root().join("tokera").join("papers.yaml")).unwrap(),
        )
        .expect("papers.yaml parses");

        for paper in &manifest.papers {
            let (_, html) = get(&format!("/papers/{}", paper.slug)).await;
            for tag in [
                "&lt;svg",
                "&lt;rect",
                "&lt;path",
                "&lt;text",
                "&lt;circle",
                "&lt;g ",
            ] {
                assert!(
                    !html.contains(tag),
                    "{}: `{tag}` was escaped — a blank line closed a figure's HTML block",
                    paper.slug
                );
            }
            for figure in html.split("<svg").skip(1) {
                let body = figure.split("</svg>").next().unwrap_or_default();
                assert!(
                    !body.contains("<p>"),
                    "{}: a `<p>` is inside an `<svg>` — a figure's HTML block closed early",
                    paper.slug
                );
            }
        }
    }

    /// Every paper the manifest names, rendered from the working document in
    /// `docs/`. Driven off the manifest rather than a hard-coded list, so
    /// publishing a paper cannot skip this check.
    #[tokio::test]
    async fn every_published_paper_renders_from_its_working_document() {
        let manifest = papers::Manifest::parse(
            &std::fs::read_to_string(content_root().join("tokera").join("papers.yaml")).unwrap(),
        )
        .expect("papers.yaml parses");
        assert!(!manifest.papers.is_empty(), "nothing is published");

        for paper in &manifest.papers {
            let (status, html) = get(&format!("/papers/{}", paper.slug)).await;
            assert_eq!(status, 200, "{} did not render", paper.slug);
            assert!(
                html.contains(&page::esc(&paper.title)),
                "{}: no title",
                paper.slug
            );
            assert!(
                html.contains("<article class=\"prose paper\"><header class=\"paper-head\"><h1>"),
                "{}: the sheet does not open on the paper's title",
                paper.slug
            );
            assert!(html.contains("<table"), "{}: no tables", paper.slug);
            assert!(html.contains("<math"), "{}: no maths", paper.slug);
            // Linear: the document's own headings and prose, with no contents
            // apparatus and nothing injected between them.
            assert!(html.contains("<h2 id="), "{}: no headings", paper.slug);
            assert!(
                !html.contains("class=\"toc\"") && !html.contains("class=\"anchor\""),
                "{}: navigation furniture is back in the prose",
                paper.slug
            );
            // The marker `latex2mathml` leaves in its output when it meets a
            // construct it cannot convert. Publishing that would be visible to
            // every reader.
            assert!(
                !html.contains("PARSE ERROR"),
                "{}: an expression leaked a converter error",
                paper.slug
            );
            // Every expression in a published paper must actually typeset. The
            // fallback exists so one unconvertible expression cannot take the
            // page down — not so a paper's central definition can quietly
            // render as raw LaTeX, which is what `\mathcal` and `\big[` each
            // did until they were handled.
            let fell_back: Vec<&str> = html
                .split("math-raw\">")
                .skip(1)
                .filter_map(|tail| tail.split("</code>").next())
                .collect();
            assert!(
                fell_back.is_empty(),
                "{}: {} expressions rendered as literal LaTeX: {fell_back:?}",
                paper.slug,
                fell_back.len()
            );
        }
    }

    /// The tab icon is the Zen mark; the nav mark stays Tokera's own file, and
    /// each is really there. Nothing still reaches for the `favicon.svg`
    /// drawing the marks replaced.
    #[tokio::test]
    async fn the_tab_icon_is_the_zen_mark_and_the_nav_mark_stays_tokera() {
        let (_, page) = get("/").await;

        assert!(
            page.contains(r#"<link rel="icon" type="image/png" href="/brand/zen.png">"#),
            "the tab icon is not the Zen mark"
        );
        // The nav mark is the switcher's chip, drawn from the switcher's own
        // copy rather than from this site's favicon. They are the same drawing;
        // the copy exists because every site renders this menu and a site's
        // favicon is unreachable whenever that site is down. `page.rs` pins the
        // two byte for byte.
        let summary = page
            .split("<summary")
            .nth(1)
            .and_then(|s| s.split("</summary>").next())
            .expect("the switcher's summary");
        assert!(
            summary.contains("url('/brand/tokera.png')"),
            "the nav mark is not the brand mark: {summary}"
        );
        // Nothing paints a colour behind a mark. Tokera's is transparent, so a
        // tint sat *through* it and the chip read as a solid red square.
        assert!(
            !page.contains("estate-chip\" style=\"background-color"),
            "a colour is painted behind a switcher icon"
        );
        // Root-relative specifically. Other sites in the switcher legitimately
        // have `.svg` favicons, and their absolute URLs are not this site's
        // superseded drawing.
        for stale in [r#"href="/favicon.svg""#, "url('/favicon.svg')"] {
            assert!(
                !page.contains(stale),
                "something still points at the superseded drawing: {stale}"
            );
        }

        for mark in [
            content_root().join("tokera").join("favicon.png"),
            content_root().join("common").join("brand").join("zen.png"),
        ] {
            let bytes =
                std::fs::read(&mark).unwrap_or_else(|e| panic!("reading {}: {e}", mark.display()));
            assert!(
                bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
                "{} is not a PNG",
                mark.display()
            );
        }
    }

    #[tokio::test]
    async fn the_index_pane_lists_what_the_manifest_names() {
        let (_, html) = follow("/papers").await;
        assert!(html.contains("href=\"/papers/one-card\""), "{html}");
        assert!(html.contains("href=\"/papers/palquant\""), "{html}");
    }

    /// The two-pane reader: an index that stays put and a document that scrolls
    /// on its own. Every piece of this is load-bearing and none of it is
    /// visible in a unit test except as markup, so assert on the markup.
    #[tokio::test]
    async fn the_papers_section_is_a_two_pane_reader() {
        let manifest = papers::Manifest::parse(
            &std::fs::read_to_string(content_root().join("tokera").join("papers.yaml")).unwrap(),
        )
        .unwrap();

        for path in ["/papers", "/papers/one-card", "/papers/palquant"] {
            let (status, html) = follow(path).await;
            assert_eq!(status, 200, "{path}");

            // Pinned to the viewport, or the right pane cannot scroll alone.
            assert!(
                html.contains("class=\"doc pinned\""),
                "{path}: not pinned, so both panes would scroll together"
            );
            assert!(html.contains("<main class=\"split\">"), "{path}: no split");
            assert!(
                html.contains("<aside class=\"pane-index\">"),
                "{path}: no index pane"
            );
            assert!(
                html.contains("<section class=\"pane-view\">"),
                "{path}: no view pane"
            );

            // The index survives navigation — that is the point of two panes.
            for p in &manifest.papers {
                assert!(
                    html.contains(&format!("href=\"/papers/{}\"", p.slug)),
                    "{path}: {} missing from the index pane",
                    p.slug
                );
            }

            // The footer belongs inside the scrolling pane, not under both.
            let view_at = html.find("pane-view").unwrap();
            let foot_at = html.find("site-foot").unwrap();
            assert!(foot_at > view_at, "{path}: the footer escaped the pane");
        }
    }

    #[tokio::test]
    async fn the_open_paper_is_marked_in_the_index() {
        // Deliberately the paper that is NOT the default, so this cannot pass
        // by accident on whatever `/papers` happens to open.
        let (_, html) = get("/papers/one-card").await;
        assert!(
            html.contains("href=\"/papers/one-card\" aria-current=\"page\""),
            "the open paper is not marked"
        );
        assert_eq!(
            html.matches("aria-current=\"page\"").count(),
            3,
            "one nav item, and the paper in the index and in its version menu, should be current"
        );
    }

    /// Every post on the index, opened and checked. Driven off the index rather
    /// than a hard-coded list, so adding a post cannot skip this.
    #[tokio::test]
    async fn every_post_renders_with_its_figures_and_callouts() {
        let (_, index) = get("/blog").await;
        let slugs = listed_slugs(&index);
        assert!(slugs.len() >= 5, "only {} posts on the index", slugs.len());

        for slug in &slugs {
            let (status, html) = get(&format!("/blog/{slug}")).await;
            assert_eq!(status, 200, "{slug}");
            assert!(
                html.contains("<article class=\"prose\">"),
                "{slug}: no body"
            );
            // The front matter must never reach the page — the symptom is a
            // rule and a paragraph of YAML above the first sentence.
            assert!(!html.contains("summary:"), "{slug}: front matter leaked");
            // Each post carries a tint class, so it is coloured rather than grey.
            assert!(
                html.contains("class=\"tint-"),
                "{slug}: no tint, so the post renders in the default accent"
            );
        }
    }

    /// Posts embed diagrams as raw inline SVG. Markdown passes raw HTML through,
    /// but a fenced block must not — this checks both halves of that.
    #[tokio::test]
    async fn inline_svg_survives_markdown_but_fenced_code_does_not() {
        let (_, html) = get("/blog/one-card-unbounded-context").await;
        assert!(html.contains("<svg viewBox="), "the figure did not render");
        assert!(html.contains("<figcaption>"), "the caption did not render");
        assert!(html.contains("class=\"key\""), "the callout did not render");
        // The animation depends on this: without it the dash offset is measured
        // in user units against a path of unknown length.
        assert!(html.contains("pathLength=\"100\""), "curves will not draw");
    }

    /// **A blank line inside a raw HTML block ends the block** in CommonMark.
    /// Everything after it is re-parsed as markdown, and any line indented four
    /// spaces — which is most of an SVG — becomes an indented code block and
    /// renders as escaped text. It happened to two of these posts, it is
    /// invisible in the source, so the check has to be on the output.
    #[tokio::test]
    async fn no_post_leaks_escaped_markup_from_a_broken_html_block() {
        let (_, index) = get("/blog").await;
        let slugs = listed_slugs(&index);
        assert!(!slugs.is_empty(), "no posts to check");

        for slug in &slugs {
            let (_, html) = get(&format!("/blog/{slug}")).await;
            for tag in [
                "&lt;svg",
                "&lt;rect",
                "&lt;path",
                "&lt;text",
                "&lt;circle",
                "&lt;g ",
                "&lt;div",
            ] {
                assert!(
                    !html.contains(tag),
                    "{slug}: `{tag}` was escaped — a blank line inside a raw HTML block \
                     closed it early, and the rest became an indented code block"
                );
            }

            // The quieter half of the same bug. When the re-parsed remainder is
            // indented fewer than four spaces it is a paragraph of inline HTML,
            // not a code block: nothing is escaped, so the check above passes,
            // and a `<p>` lands inside the `<svg>` where no `<p>` may go. The
            // browser hoists it out and takes the rest of the figure with it.
            for figure in html.split("<svg").skip(1) {
                let body = figure.split("</svg>").next().unwrap_or_default();
                assert!(
                    !body.contains("<p>"),
                    "{slug}: a `<p>` is inside an `<svg>` — a blank line inside the \
                     figure closed its HTML block and the remainder was re-parsed \
                     as markdown paragraphs"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_post_renders_and_the_index_links_to_it() {
        let (_, index) = get("/blog").await;
        let slug = listed_slugs(&index)
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("the index lists no posts:\n{index}"));
        let (status, html) = get(&format!("/blog/{slug}")).await;
        assert_eq!(status, 200);
        assert!(html.contains("<article class=\"prose\">"), "{html}");
    }

    async fn get_with(path: &str, headers: &[(header::HeaderName, &str)]) -> Response {
        let mut req = Request::builder().uri(path);
        for (k, v) in headers {
            req = req.header(k, *v);
        }
        site()
            .oneshot(req.body(Body::empty()).unwrap())
            .await
            .unwrap()
    }

    async fn body_of(res: Response) -> Vec<u8> {
        axum::body::to_bytes(res.into_body(), 64 << 20)
            .await
            .unwrap()
            .to_vec()
    }

    /// **A page answers 304 to a client already holding it**: tagged with its
    /// own bytes' hash, kept for the short age, and gzipped — under its own
    /// tag — for a client that takes it. A missing page is a 404 with no tag.
    #[tokio::test]
    async fn a_page_is_tagged_and_revalidates_to_nothing() {
        let res = get_with("/blog", &[]).await;
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(res.headers()[header::CACHE_CONTROL], "public, max-age=60");
        assert_eq!(res.headers()[header::CONTENT_TYPE], HTML);
        let tag = res.headers()[header::ETAG].to_str().unwrap().to_owned();
        let plain = body_of(res).await;
        assert_eq!(tag, tag_of(&hex(&plain), false));

        let again = get_with("/blog", &[(header::IF_NONE_MATCH, &tag)]).await;
        assert_eq!(again.status(), StatusCode::NOT_MODIFIED);
        assert!(body_of(again).await.is_empty());

        let zipped = get_with("/blog", &[(header::ACCEPT_ENCODING, "gzip")]).await;
        let gz_tag = zipped.headers()[header::ETAG].to_str().unwrap().to_owned();
        assert!(gz_tag.ends_with("-gz\""), "{gz_tag}");
        let mut inflated = Vec::new();
        GzDecoder::new(&body_of(zipped).await[..])
            .read_to_end(&mut inflated)
            .unwrap();
        assert_eq!(inflated, plain);

        let missing = get_with("/blog/nope", &[]).await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        assert!(missing.headers().get(header::ETAG).is_none());
    }

    /// The `/papers` redirect may be reused for the short age.
    #[tokio::test]
    async fn the_papers_redirect_is_kept_for_the_short_age() {
        let res = get_with("/papers", &[]).await;
        assert_eq!(res.status(), StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(res.headers()[header::CACHE_CONTROL], "public, max-age=60");
    }

    /// The first sixteen hex characters of `bytes`' SHA-256.
    fn hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    #[tokio::test]
    async fn unknown_slugs_are_404_pages_rather_than_500s() {
        for path in ["/papers/nope", "/blog/nope", "/nothing-here"] {
            let (status, html) = get(path).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
            assert!(html.contains("<!doctype html>"), "{path} was not a page");
        }
    }

    #[tokio::test]
    async fn a_slug_cannot_reach_outside_the_content() {
        // `..%2f` decodes to `../` before routing, so this is the real shape of
        // the attack rather than a literal `..` that the router would reject.
        for path in ["/blog/..%2f..%2fCargo.toml", "/papers/..%2f..%2fCargo.toml"] {
            let (status, body) = get(path).await;
            assert_ne!(status, StatusCode::OK, "{path}");
            assert!(!body.contains("[package]"), "{path} escaped");
        }
    }
}
