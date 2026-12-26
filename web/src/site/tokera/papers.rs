//! The papers section.
//!
//! Papers are **not copied into the site**. Each one is a working document in
//! `docs/`, rendered live at read time, so the published version is never a
//! stale duplicate of the real one and publishing is not a step anybody has to
//! remember.
//!
//! What is published is decided by `papers.yaml` in the site's content, not by
//! what happens to be in the directory. That manifest is the difference between
//! "the two papers are online" and "the entire design directory is online",
//! and it is also where the title, authors and blurb live — metadata that has
//! no business inside a document that is still being edited.

use std::path::PathBuf;
use std::sync::Arc;

use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Redirect, Response};
use serde::Deserialize;

use super::page::{self, Cited, Kind, Meta, Nav, Width};
use super::{page_answer, State};

#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Paper {
    /// URL segment: `/papers/<slug>`. Fixed by hand rather than derived from
    /// the title, because a title can be revised and a shared link cannot.
    pub slug: String,
    pub title: String,
    #[serde(default)]
    pub subtitle: String,
    #[serde(default)]
    pub authors: String,
    #[serde(default)]
    pub date: String,
    /// ISO `YYYY-MM-DD` of the archived record, which is the date that
    /// establishes priority. It must match the deposit exactly — the whole
    /// value of a DOI is that a third party timestamped it, and a page that
    /// disagrees with the archive undermines the thing it is citing.
    #[serde(default)]
    pub published: String,
    /// Bare DOI, no `https://doi.org/` prefix — the prefix is presentation and
    /// belongs in the template, the identifier belongs here.
    #[serde(default)]
    pub doi: String,
    /// The archived record's landing page.
    #[serde(default)]
    pub zenodo: String,
    /// Direct link to the deposited PDF. That file is the citable artefact and
    /// this site's rendering is not — the document here tracks the working copy
    /// and will drift from the deposit by design.
    #[serde(default)]
    pub pdf: String,
    #[serde(default)]
    pub summary: String,
    /// File name inside the site's `papers:` directory. A bare name — no
    /// separators — so a manifest entry cannot reach out of it.
    pub source: String,
    #[serde(default)]
    pub status: String,
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    #[serde(default)]
    pub papers: Vec<Paper>,
}

impl Manifest {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let m: Manifest = serde_yaml::from_str(text)?;
        for p in &m.papers {
            if p.source.contains('/') || p.source.contains('\\') || p.source.contains("..") {
                anyhow::bail!(
                    "paper `{}`: source `{}` must be a plain file name in the papers directory",
                    p.slug,
                    p.source
                );
            }
        }
        Ok(m)
    }
}

/// The manifest, parsed once per version of `papers.yaml` and kept.
pub async fn manifest(state: &State) -> Arc<Manifest> {
    let Some(resolved) = state.roots.resolve(MANIFEST).await else {
        return Arc::default();
    };
    let key = resolved.key(MANIFEST);
    if let Some(kept) = state.manifest.get(&key, resolved.stamp()) {
        return kept;
    }
    let Some(bytes) = resolved.bytes().await else {
        return Arc::default();
    };
    let m = match std::str::from_utf8(&bytes)
        .map_err(anyhow::Error::from)
        .and_then(Manifest::parse)
    {
        Ok(m) => Arc::new(m),
        Err(e) => {
            // Loud, because the symptom otherwise is an empty papers page with
            // no indication that the manifest was the problem.
            tracing::error!(error = %e, "papers.yaml is not usable — the section will be empty");
            Arc::default()
        }
    };
    if resolved.unchanged().await {
        state
            .manifest
            .put(key, resolved.stamp(), Arc::clone(&m), bytes.len());
    }
    m
}

/// The manifest's name in the site's content.
const MANIFEST: &str = "papers.yaml";

/// The manifest's papers as works: the versions of one paper share its title,
/// and stand newest first, as the manifest lists them. A work stands where its
/// newest version does.
fn works(m: &Manifest) -> Vec<Vec<&Paper>> {
    let mut works: Vec<Vec<&Paper>> = Vec::new();
    for p in &m.papers {
        match works.iter_mut().find(|w| w[0].title == p.title) {
            Some(w) => w.push(p),
            None => works.push(vec![p]),
        }
    }
    works
}

/// A paper's date and status, as the pane's small line gives them.
fn dated(p: &Paper) -> String {
    [p.date.as_str(), p.status.as_str()]
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" · ")
}

/// The link's marks when it is the page being read.
fn marks(here: bool) -> (&'static str, &'static str) {
    if here {
        (" aria-current=\"page\"", "is-current")
    } else {
        ("", "")
    }
}

/// The left pane: every published paper once, with the one being read marked.
///
/// A paper with several versions is one entry that opens its newest, marked
/// `latest`, and its earlier versions fold away under it; the fold stands open
/// while one of them is being read. Every version keeps its own address.
///
/// Rendered on both routes so it survives navigation — that is the whole point
/// of the two panes. `current` is `None` on the index.
fn pane_index(m: &Manifest, current: Option<&str>) -> String {
    if m.papers.is_empty() {
        return "<p class=\"empty\">No papers are published yet.</p>".to_string();
    }
    let items = works(m)
        .iter()
        .map(|versions| {
            let newest = versions[0];
            let earlier = &versions[1..];
            let (aria, cls) = marks(current == Some(newest.slug.as_str()));
            let mut meta = dated(newest);
            if !earlier.is_empty() {
                meta.push_str(" · latest");
            }
            let fold = if earlier.is_empty() {
                String::new()
            } else {
                let open = earlier.iter().any(|p| current == Some(p.slug.as_str()));
                let links = earlier
                    .iter()
                    .map(|p| {
                        let (aria, cls) = marks(current == Some(p.slug.as_str()));
                        format!(
                            "<li><a href=\"/papers/{slug}\"{aria} class=\"{cls}\">\
                             <span class=\"m\">{meta}</span></a></li>",
                            slug = page::esc(&p.slug),
                            meta = page::esc(&dated(p)),
                        )
                    })
                    .collect::<String>();
                format!(
                    "<details class=\"pane-earlier\"{open}><summary>Earlier versions</summary>\
                     <ul>{links}</ul></details>",
                    open = if open { " open" } else { "" },
                )
            };
            format!(
                "<li><a href=\"/papers/{slug}\"{aria} class=\"{cls}\">\
                   <span class=\"t\">{title}</span>\
                   <span class=\"m\">{meta}</span>\
                 </a>{fold}</li>",
                slug = page::esc(&newest.slug),
                title = page::esc(&newest.title),
                meta = page::esc(&meta),
            )
        })
        .collect::<String>();

    format!("<p class=\"pane-title\">Papers</p><ul class=\"pane-list\">{items}</ul>")
}

/// The line above an earlier version, naming the newest and linking to it.
/// Empty for a paper that is its work's newest version.
fn superseded(m: &Manifest, paper: &Paper) -> String {
    let newest = works(m)
        .into_iter()
        .find(|w| w.iter().any(|p| p.slug == paper.slug))
        .map(|w| w[0]);
    match newest {
        Some(newest) if newest.slug != paper.slug => format!(
            "<p class=\"paper-earlier\">This is an earlier version ({this}). \
             The latest is <a href=\"/papers/{slug}\">{latest}</a>.</p>",
            this = page::esc(&dated(paper)),
            slug = page::esc(&newest.slug),
            latest = page::esc(&dated(newest)),
        ),
        _ => String::new(),
    }
}

/// `/papers` opens the paper at the top of the manifest.
///
/// A selection screen is a page whose only content is a decision, and the
/// decision is nearly always "the newest one". Redirecting rather than
/// rendering the paper here keeps one canonical URL per paper: the same
/// document does not exist at two addresses, and the index marks the right
/// entry without special-casing.
///
/// **307 (temporary), never 301.** The target changes the moment a paper is
/// added to the top of the manifest, and a permanent redirect would be cached
/// against that — so it is kept only for the short age a page is.
pub async fn index(state: Arc<State>) -> Response {
    let m = manifest(&state).await;
    match m.papers.first() {
        Some(top) => {
            let mut res = Redirect::temporary(&format!("/papers/{}", top.slug)).into_response();
            let age = format!("public, max-age={}", state.policy.short_secs);
            if let Ok(v) = HeaderValue::from_str(&age) {
                res.headers_mut().insert(header::CACHE_CONTROL, v);
            }
            res
        }
        None => super::not_found(Nav::Papers, "No papers are published yet."),
    }
}

pub async fn show(state: Arc<State>, slug: &str, req: &HeaderMap) -> Response {
    let m = manifest(&state).await;
    let Some(paper) = m.papers.iter().find(|p| p.slug == slug) else {
        return super::not_found(Nav::Papers, "No paper by that name.");
    };
    let Some(dir) = state.papers_dir.clone() else {
        return super::oops(
            Nav::Papers,
            "This site has no papers directory configured, so its papers cannot be read.",
        );
    };

    let path: PathBuf = dir.join(&paper.source);
    let doc = match state.cache.get(&path, |s| s.to_string()).await {
        Ok(d) => d,
        Err(e) => {
            tracing::error!(error = %e, path = %path.display(), "paper source unreadable");
            return super::oops(
                Nav::Papers,
                "That paper is listed but its source document could not be read.",
            );
        }
    };

    // The manifest's title wins over the document's own `# H1`: the document is
    // still a working file and its heading can be revised without anyone
    // meaning to rename a published paper.
    let byline = [paper.authors.as_str(), paper.date.as_str()]
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" · ");
    let path = format!("/papers/{slug}");
    let cited_title = full_title(paper);
    let meta = Meta {
        heading: &paper.title,
        subtitle: (!paper.subtitle.is_empty()).then_some(paper.subtitle.as_str()),
        byline: (!byline.is_empty()).then_some(byline.as_str()),
        description: &paper.summary,
        nav: Nav::Papers,
        width: Width::Split,
        path: &path,
        // `ScholarlyArticle`, not `BlogPosting` — see [`page::json_ld`]. It is
        // the vocabulary Google Scholar reads.
        kind: Kind::Paper,
        image: None,
        published: (!paper.published.is_empty()).then_some(paper.published.as_str()),
        cited: Some(Cited {
            title: &cited_title,
            authors: &paper.authors,
            published: &paper.published,
            doi: &paper.doi,
            pdf: &paper.pdf,
        }),
    };

    let html = page::split(
        &meta,
        &pane_index(&m, Some(slug)),
        &format!(
            "{title}{earlier}{sheet}<article class=\"prose paper\">{head}{body}</article>{cite}\
             <script type=\"module\" src=\"/lib/paper.js\"></script>",
            title = page::title_block(&meta),
            earlier = superseded(&m, paper),
            sheet = toolbar(paper, &version_menu(&m, paper)),
            head = sheet_head(
                &doc.title.clone().unwrap_or_else(|| full_title(paper)),
                &byline
            ),
            body = doc.html,
            cite = cite_block(paper),
        ),
    );
    page_answer(&state, html, req)
}

/// The top of the paper sheet: the document's own title, as it is printed, and
/// its byline. The page's heading above the sheet is the manifest's short
/// title; the sheet is the paper itself, so it opens the way the paper does.
fn sheet_head(title: &str, byline: &str) -> String {
    let by = if byline.is_empty() {
        String::new()
    } else {
        format!("<p class=\"paper-by\">{}</p>", page::esc(byline))
    };
    format!(
        "<header class=\"paper-head\"><h1>{}</h1>{by}</header>",
        page::esc(title)
    )
}

/// The manifest's title with its subtitle, for a document with no `# H1`.
fn full_title(p: &Paper) -> String {
    if p.subtitle.is_empty() {
        p.title.clone()
    } else {
        format!("{}: {}", p.title, p.subtitle)
    }
}

/// Plain-text citation, which is what a reader pastes. Deliberately not BibTeX:
/// the button has to produce something useful in an email and a slide as well
/// as a `.bib`, and a DOI carries enough for a manager to recover the rest.
fn citation(p: &Paper) -> String {
    let year = p.published.get(..4).unwrap_or("");
    let title = full_title(p);
    let mut s = String::new();
    if !p.authors.is_empty() {
        s.push_str(&p.authors);
        s.push_str(". ");
    }
    if !year.is_empty() {
        s.push_str(&format!("({year}). "));
    }
    s.push_str(&title);
    s.push('.');
    if p.doi.is_empty() {
        // Not deposited: the page is the only place it can be found.
        if !p.status.is_empty() {
            s.push_str(&format!(" {}.", p.status));
        }
        s.push_str(&format!(" https://tokera.com/papers/{}", p.slug));
    } else {
        s.push_str(&format!(" Zenodo. https://doi.org/{}", p.doi));
    }
    s
}

/// The drop-down in the reader's toolbar that changes the version being read:
/// it names this one, and opens on every version of the paper, newest first,
/// each at its own address. Empty for a paper with one version.
///
/// It is a `<details>`, so it opens with script disabled.
fn version_menu(m: &Manifest, paper: &Paper) -> String {
    let versions = works(m)
        .into_iter()
        .find(|w| w.iter().any(|p| p.slug == paper.slug))
        .unwrap_or_default();
    if versions.len() < 2 {
        return String::new();
    }
    let label = |p: &Paper| {
        let latest = if p.slug == versions[0].slug {
            " · latest"
        } else {
            ""
        };
        format!("{}{latest}", page::esc(&dated(p)))
    };
    let links = versions
        .iter()
        .map(|p| {
            let (aria, class) = marks(p.slug == paper.slug);
            format!(
                "<li><a href=\"/papers/{slug}\" class=\"{class}\"{aria}>{label}</a></li>",
                slug = page::esc(&p.slug),
                label = label(p),
            )
        })
        .collect::<String>();
    format!(
        "<details class=\"pt-versions\"><summary class=\"pt\">Version: {this}</summary>\
         <ul>{links}</ul></details>",
        this = label(paper),
    )
}

/// Version / read / print / download, above the document.
///
/// `print` and `copy` need script; `download` is a plain link, so the one
/// control that matters most to somebody archiving the paper still works with
/// script disabled.
fn toolbar(p: &Paper, versions: &str) -> String {
    let mut s = String::from("<div class=\"paper-tools\" data-citation=\"");
    s.push_str(&page::esc(&citation(p)));
    s.push_str("\">");
    s.push_str(versions);
    s.push_str("<button type=\"button\" class=\"pt\" data-act=\"copy\">Copy citation</button>");
    s.push_str("<button type=\"button\" class=\"pt\" data-act=\"print\">Print</button>");
    if !p.pdf.is_empty() {
        s.push_str(&format!(
            "<a class=\"pt\" href=\"{}\" target=\"_blank\" rel=\"noopener noreferrer\">Download PDF</a>",
            page::esc(&p.pdf)
        ));
    }
    if !p.doi.is_empty() {
        s.push_str(&format!(
            "<span class=\"pt-doi\">DOI <a href=\"https://doi.org/{doi}\" target=\"_blank\" rel=\"noopener noreferrer\">{doi}</a></span>",
            doi = page::esc(&p.doi)
        ));
    }
    s.push_str("</div>");
    s
}

/// The citation panel under the document.
///
/// It names the archived deposit rather than this page, and says so. The
/// rendering here follows the working document and will drift; the DOI resolves
/// to a fixed file with a third-party timestamp, and that is the thing worth
/// citing.
fn cite_block(p: &Paper) -> String {
    if p.doi.is_empty() && p.zenodo.is_empty() {
        return String::new();
    }
    let mut s = String::from("<section class=\"cite\"><h2>Cite this paper</h2>");
    s.push_str(&format!(
        "<p class=\"cite-text\">{}</p>",
        page::esc(&citation(p))
    ));
    s.push_str("<p class=\"cite-note\">");
    if !p.published.is_empty() {
        s.push_str(&format!(
            "Archived <time datetime=\"{iso}\">{shown}</time>. ",
            iso = page::esc(&p.published),
            shown = page::esc(if p.date.is_empty() {
                &p.published
            } else {
                &p.date
            }),
        ));
    }
    s.push_str(
        "The deposited PDF is the citable version of record. This page renders \
         the working document, which continues to move.",
    );
    if !p.zenodo.is_empty() {
        s.push_str(&format!(
            " <a href=\"{}\" target=\"_blank\" rel=\"noopener noreferrer\">View the record</a>.",
            page::esc(&p.zenodo)
        ));
    }
    s.push_str("</p></section>");
    s
}

pub fn bad_request(detail: &str) -> Response {
    (StatusCode::BAD_REQUEST, detail.to_string()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_parses() {
        let m = Manifest::parse(
            "papers:\n  - slug: one-card\n    title: One Card, One Stack\n    source: unbounded_agents.md\n",
        )
        .unwrap();
        assert_eq!(m.papers.len(), 1);
        assert_eq!(m.papers[0].slug, "one-card");
        assert_eq!(m.papers[0].source, "unbounded_agents.md");
    }

    #[test]
    fn a_source_cannot_escape_the_papers_directory() {
        // The manifest is the only thing standing between `papers: ../docs` and
        // the whole filesystem, so this is the check that matters most here.
        for bad in ["../secrets.md", "sub/dir.md", "..\\win.md"] {
            let y = format!("papers:\n  - slug: s\n    title: t\n    source: {bad}\n");
            assert!(Manifest::parse(&y).is_err(), "accepted {bad}");
        }
    }

    #[test]
    fn an_unknown_key_is_an_error_rather_than_a_silent_default() {
        assert!(Manifest::parse(
            "papers:\n  - slug: s\n    title: t\n    source: a.md\n    athors: x\n"
        )
        .is_err());
    }

    /// The sheet opens on the paper's title and byline, escaped, and drops the
    /// byline line when there is none.
    #[test]
    fn the_sheet_opens_on_the_papers_title_and_byline() {
        assert_eq!(
            sheet_head("A & B: <C>", "J. S. · 24 November 2026"),
            "<header class=\"paper-head\"><h1>A &amp; B: &lt;C&gt;</h1>\
             <p class=\"paper-by\">J. S. · 24 November 2026</p></header>"
        );
        assert_eq!(
            sheet_head("Title", ""),
            "<header class=\"paper-head\"><h1>Title</h1></header>"
        );
    }

    #[test]
    fn a_deposited_paper_cites_its_doi_and_a_draft_cites_its_page() {
        let m = Manifest::parse(
            "papers:\n  \
             - slug: one-card-v2\n    title: One Card\n    authors: A. Author\n    \
               status: v2 working draft\n    source: a.md\n  \
             - slug: one-card\n    title: One Card\n    authors: A. Author\n    \
               published: \"2026-05-13\"\n    doi: 10.5281/zenodo.1\n    \
               status: v1 technical report\n    source: b.md\n",
        )
        .unwrap();
        assert_eq!(
            citation(&m.papers[0]),
            "A. Author. One Card. v2 working draft. https://tokera.com/papers/one-card-v2"
        );
        assert_eq!(
            citation(&m.papers[1]),
            "A. Author. (2026). One Card. Zenodo. https://doi.org/10.5281/zenodo.1"
        );
    }

    /// Three versions of one paper and one other paper, newest first.
    fn versions() -> Manifest {
        Manifest::parse(
            "papers:\n  \
             - slug: one-v3\n    title: One Card\n    date: 26 December 2026\n    \
               status: v3\n    source: a.md\n  \
             - slug: one-v2\n    title: One Card\n    date: 25 November 2026\n    \
               status: v2\n    source: b.md\n  \
             - slug: pal\n    title: PalQuant\n    date: 16 May 2026\n    source: c.md\n  \
             - slug: one\n    title: One Card\n    date: 13 May 2026\n    \
               status: v1\n    source: d.md\n",
        )
        .unwrap()
    }

    /// **A paper's versions are one entry**: it opens the newest, marked
    /// latest, and the earlier ones fold under it at their own addresses. A
    /// paper with one version has no fold and no mark.
    #[test]
    fn the_versions_of_a_paper_are_one_entry_that_opens_its_newest() {
        assert_eq!(
            pane_index(&versions(), Some("one-v3")),
            "<p class=\"pane-title\">Papers</p><ul class=\"pane-list\">\
             <li><a href=\"/papers/one-v3\" aria-current=\"page\" class=\"is-current\">\
             <span class=\"t\">One Card</span>\
             <span class=\"m\">26 December 2026 · v3 · latest</span></a>\
             <details class=\"pane-earlier\"><summary>Earlier versions</summary><ul>\
             <li><a href=\"/papers/one-v2\" class=\"\">\
             <span class=\"m\">25 November 2026 · v2</span></a></li>\
             <li><a href=\"/papers/one\" class=\"\">\
             <span class=\"m\">13 May 2026 · v1</span></a></li>\
             </ul></details></li>\
             <li><a href=\"/papers/pal\" class=\"\">\
             <span class=\"t\">PalQuant</span>\
             <span class=\"m\">16 May 2026</span></a></li></ul>"
        );
    }

    /// **Reading an earlier version opens the fold on it**, and the newest is
    /// no longer the page marked.
    #[test]
    fn an_earlier_version_being_read_stands_open_and_marked() {
        let pane = pane_index(&versions(), Some("one-v2"));
        assert!(pane.contains("<a href=\"/papers/one-v3\" class=\"\">"));
        assert!(pane.contains(
            "<details class=\"pane-earlier\" open><summary>Earlier versions</summary><ul>\
             <li><a href=\"/papers/one-v2\" aria-current=\"page\" class=\"is-current\">"
        ));
    }

    /// **An earlier version says so and links to the newest**; the newest, and
    /// a paper with one version, say nothing.
    #[test]
    fn an_earlier_version_names_the_latest() {
        let m = versions();
        assert_eq!(
            superseded(&m, &m.papers[3]),
            "<p class=\"paper-earlier\">This is an earlier version (13 May 2026 · v1). \
             The latest is <a href=\"/papers/one-v3\">26 December 2026 · v3</a>.</p>"
        );
        assert_eq!(superseded(&m, &m.papers[0]), "");
        assert_eq!(superseded(&m, &m.papers[2]), "");
    }

    /// **The reader's toolbar changes the version**: it names the one being
    /// read and lists every version of the paper, newest first; a paper with
    /// one version has no menu.
    #[test]
    fn the_toolbar_lists_a_papers_versions_and_names_the_one_read() {
        let m = versions();
        assert_eq!(
            version_menu(&m, &m.papers[1]),
            "<details class=\"pt-versions\"><summary class=\"pt\">Version: 25 November 2026 · v2</summary>\
             <ul><li><a href=\"/papers/one-v3\" class=\"\">26 December 2026 · v3 · latest</a></li>\
             <li><a href=\"/papers/one-v2\" class=\"is-current\" aria-current=\"page\">25 November 2026 · v2</a></li>\
             <li><a href=\"/papers/one\" class=\"\">13 May 2026 · v1</a></li></ul></details>"
        );
        assert_eq!(version_menu(&m, &m.papers[2]), "");
        assert!(toolbar(&m.papers[0], &version_menu(&m, &m.papers[0]))
            .contains("\"><details class=\"pt-versions\"><summary class=\"pt\">Version: 26 December 2026 · v3 · latest</summary>"));
    }

    #[test]
    fn an_empty_manifest_is_valid() {
        assert_eq!(Manifest::parse("papers: []\n").unwrap().papers.len(), 0);
    }
}
