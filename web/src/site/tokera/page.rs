//! The page shell every tokera.com page is poured into.
//!
//! Server-rendered rather than an app: this is a site people read, and a paper
//! that needs JavaScript before it shows a word is worse in every way that
//! matters here — first paint, deep links, printing, search indexing, and
//! reading it on something old. The only script on the page is the few lines
//! that swap "Sign in" for your name, and the page is complete without it.

use std::sync::LazyLock;

pub struct Meta<'a> {
    /// The `<h1>`, and the first half of the `<title>`.
    ///
    /// This used to be the whole story: every page was titled `Tokera`, on the
    /// reasoning that a tab renaming itself as you click is restless. That is
    /// true of the tab and wrong about everything else — the `<title>` is the
    /// line a search engine prints as the result, and fifteen posts sharing one
    /// makes every one of them unfindable by its own name. So the tab reads
    /// `<heading> · Tokera` and the brand is still on it.
    pub heading: &'a str,
    pub subtitle: Option<&'a str>,
    /// Small text under the heading — a date, authors.
    pub byline: Option<&'a str>,
    pub description: &'a str,
    /// Which nav item is the current page.
    pub nav: Nav,
    /// Extra stylesheet beyond the shared base.
    pub width: Width,
    /// This page's absolute path on the site, for the canonical URL.
    ///
    /// One address per page, stated by the page. Without it the same document
    /// reached through a trailing slash, a query string a link carried, or one
    /// of the redirected domains is a *different* page to a search engine, and
    /// they divide the credit between them.
    pub path: &'a str,
    /// What this page is, for Open Graph and for the structured data below.
    pub kind: Kind,
    /// A representative image, as an absolute path on this site.
    ///
    /// Not authored: [`first_image`] takes the first one out of the rendered
    /// body, because every post already opens with one and a second place to
    /// name it is a second place for it to be wrong.
    pub image: Option<&'a str>,
    /// `YYYY-MM-DD`, for an article.
    pub published: Option<&'a str>,
    /// What cites this page's paper, for a [`Kind::Paper`]; `None` elsewhere.
    pub cited: Option<Cited<'a>>,
}

/// A paper as a citation index records it.
///
/// The fields are the deposit's, not the page's: an index matches this page to
/// the archived record by them. A field with no value is empty and is left out.
#[derive(Clone, Copy, Default)]
pub struct Cited<'a> {
    /// The full title, subtitle included.
    pub title: &'a str,
    /// Comma-separated, as the byline gives them.
    pub authors: &'a str,
    /// `YYYY-MM-DD` of the deposit.
    pub published: &'a str,
    /// Bare, with no `https://doi.org/`.
    pub doi: &'a str,
    pub pdf: &'a str,
}

impl<'a> Cited<'a> {
    fn authors(&self) -> impl Iterator<Item = &'a str> {
        self.authors
            .split(',')
            .map(str::trim)
            .filter(|a| !a.is_empty())
    }

    /// The `citation_*` tags Google Scholar and the reference managers read.
    fn tags(&self) -> String {
        let date = self.published.replace('-', "/");
        let mut tags = vec![("citation_title", self.title)];
        tags.extend(self.authors().map(|a| ("citation_author", a)));
        tags.extend([
            ("citation_publication_date", date.as_str()),
            ("citation_doi", self.doi),
            ("citation_pdf_url", self.pdf),
        ]);
        tags.iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(name, v)| format!("\n<meta name=\"{name}\" content=\"{}\">", esc(v)))
            .collect()
    }

    /// The members of the paper's JSON-LD that only a citation has: who wrote
    /// it, its DOI, and the PDF of record.
    fn json(&self) -> String {
        let mut s = String::new();
        let authors = self
            .authors()
            .map(|a| format!(r#"{{"@type":"Person","name":"{}"}}"#, json_str(a)))
            .collect::<Vec<_>>()
            .join(",");
        if !authors.is_empty() {
            s.push_str(&format!(r#","author":[{authors}]"#));
        }
        if !self.doi.is_empty() {
            let doi = json_str(self.doi);
            s.push_str(&format!(
                r#","identifier":{{"@type":"PropertyValue","propertyID":"DOI","value":"{doi}"}},"sameAs":"https://doi.org/{doi}""#
            ));
        }
        if !self.pdf.is_empty() {
            s.push_str(&format!(
                r#","encoding":{{"@type":"MediaObject","encodingFormat":"application/pdf","contentUrl":"{}"}}"#,
                json_str(self.pdf)
            ));
        }
        s
    }
}

/// What a page is, which decides its Open Graph type and its JSON-LD.
#[derive(PartialEq, Eq, Clone, Copy)]
pub enum Kind {
    /// The home page and the two index pages.
    Site,
    /// A blog post.
    Article,
    /// A paper.
    Paper,
    /// A 404 or a 500.
    ///
    /// Not indexable and, more importantly, **not canonical**. Giving an error
    /// page `canonical: /` would tell a search engine that every wrong address
    /// on the site is really the home page — which invites it to treat the home
    /// page as a soft duplicate of a hundred dead URLs. The status code already
    /// says what happened; this stops the markup contradicting it.
    Error,
}

/// This site's own origin, for absolute URLs.
///
/// Open Graph and JSON-LD both require them — a relative `og:image` is ignored
/// by most readers, which is how a shared link ends up as a grey box. It is a
/// constant rather than something read from the request's `Host`, because that
/// header is the client's: a crafted one would otherwise put an attacker's
/// domain into this site's own canonical tag, and a search engine reading it
/// would take that as this page's address.
pub const ORIGIN: &str = "https://tokera.com";

/// The card image for a page that has none of its own.
const DEFAULT_CARD: &str = "/img/blog/prr.jpg";

/// Cloudflare Web Analytics for tokera.com, on every page `doc_open` renders.
///
/// Cookieless — it stores nothing on the visitor's machine, which is why the
/// site needs no consent banner to carry it. The token is not a secret: it
/// names the Cloudflare analytics site the beacon reports to, and every page
/// publishes it.
///
/// The beacon is loaded only when the page is being read at `tokera.com`, so a
/// local run (`tokera.localhost`, `web --authoritative`) reports nothing. The
/// loader inserts the beacon asynchronously, so it never blocks the render of
/// a documents site built to work without scripts.
const ANALYTICS_BEACON: &str = r#"<script>(function(){if(location.hostname!=="tokera.com")return;var s=document.createElement("script");s.defer=true;s.src="https://static.cloudflareinsights.com/beacon.min.js";s.setAttribute("data-cf-beacon",'{"token": "d97ee514b3144213aa52da6f83e8af05"}');document.head.appendChild(s);})();</script>"#;

/// The first image in a rendered document, if it has one.
///
/// Used for the social card. Deliberately a scan of the output rather than a
/// frontmatter field: every post already opens with an illustration, and a
/// field beside it would be a second source of truth that silently drifts the
/// first time somebody changes the picture without changing the header.
pub fn first_image(html: &str) -> Option<&str> {
    let at = html.find("<img ")?;
    let rest = &html[at..];
    let src = rest.find("src=\"")? + 5;
    let tail = &rest[src..];
    let end = tail.find('"')?;
    let url = &tail[..end];
    url.starts_with('/').then_some(url)
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum Nav {
    Home,
    Blog,
    Papers,
    /// A page outside the public nav — the gateway's cluster page, an admin's:
    /// the bar is the site's, with no link marked current.
    Admin,
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum Width {
    /// Prose column — posts and other single documents.
    Reading,
    /// Full bleed — the home page lays out its own sections.
    Wide,
    /// Two panes: an index on the left, the document on the right, each
    /// scrolling on its own. See [`split`].
    Split,
}

impl Width {
    fn class(self) -> &'static str {
        match self {
            Width::Reading => "reading",
            Width::Wide => "wide",
            Width::Split => "split",
        }
    }

    /// A split page pins itself to the viewport so the right pane can scroll
    /// independently; everything else scrolls as an ordinary document. The
    /// class goes on `<html>` because both it and `<body>` have to be released
    /// or held together — releasing one alone leaves the other clipping it.
    fn root_class(self) -> &'static str {
        match self {
            Width::Split => "doc pinned",
            _ => "doc",
        }
    }
}

/// Pages on this site.
pub const LINKS: [(&str, &str, Nav); 3] = [
    ("/", "Home", Nav::Home),
    ("/blog", "Blog", Nav::Blog),
    ("/papers", "Papers", Nav::Papers),
];

/// Every site in the estate, in the order they are offered.
///
/// `(id, name, url, icon)`. The id is what marks the current one; the icon is
/// served by whichever site is showing the menu, from `content/common/brand/`.
///
/// It used to be each site's own favicon by absolute URL, which failed twice
/// over: zend's icon came from `code.tokera.com`, so it vanished exactly when
/// zend was down and you were most likely looking for a way elsewhere; and the
/// colour painted behind it as a fallback sat *through* Tokera's transparent
/// mark, leaving a red triskelion on a red square.
///
/// **This list exists twice** — here, and in `content/common/lib/estate.js` for
/// every page that renders the menu in JavaScript: zend's and npcd's, which the
/// host serves `content/common` to at `/common/` (`host::ui`). Two copies of
/// one list is exactly the thing that drifts, so
/// [`tests::the_estate_list_matches_the_shared_module`] compares this against
/// the JavaScript rather than trusting them to stay level.
pub const ESTATE: [(&str, &str, &str, &str); 6] = [
    (
        "tokera",
        "Tokera",
        "https://tokera.com/",
        "/brand/tokera.png",
    ),
    ("zend", "Zen", "https://code.tokera.com/", "/brand/zen.png"),
    ("npcd", "NPCs", "https://bot.tokera.com/", "/brand/npcd.svg"),
    (
        "zenj",
        "ZenJ",
        "https://zenj.tokera.com/",
        "/brand/zenj.svg",
    ),
    (
        "battlecities",
        "Battle Cities",
        "https://battlecities.net/",
        "/brand/battlecities.png",
    ),
    (
        "yenbot",
        "Yen Bots",
        "https://yenbot.com.au/",
        "/brand/yenbot.svg",
    ),
];

/// Which entry of [`ESTATE`] this site is.
const ME: &str = "tokera";

/// Everything from the doctype to the end of the nav bar.
fn doc_open(m: &Meta) -> String {
    let title = if m.kind == Kind::Site && m.path == "/" {
        "Tokera".to_string()
    } else {
        format!("{} · Tokera", esc(m.heading))
    };
    let canonical = format!("{ORIGIN}{}", m.path);
    let image = format!("{ORIGIN}{}", m.image.unwrap_or(DEFAULT_CARD));
    let og_type = match m.kind {
        Kind::Site | Kind::Error => "website",
        Kind::Article | Kind::Paper => "article",
    };
    // An error page states neither an address nor an indexing invitation.
    let (canonical_tag, robots) = if m.kind == Kind::Error {
        (String::new(), "noindex, follow")
    } else {
        (
            format!("\n<link rel=\"canonical\" href=\"{canonical}\">"),
            "index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1",
        )
    };
    // `article:published_time` only where there is one, rather than an empty
    // attribute a parser has to decide what to do with.
    let published = m
        .published
        .map(|d| {
            format!(
                "\n<meta property=\"article:published_time\" content=\"{}\">",
                esc(d)
            )
        })
        .unwrap_or_default();

    format!(
        r#"<!doctype html>
<html lang="en" class="{root}" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>{title}</title>
<meta name="description" content="{description}">{canonical_tag}{citation}
<meta name="robots" content="{robots}">
<meta property="og:site_name" content="Tokera">
<meta property="og:type" content="{og_type}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:url" content="{canonical}">
<meta property="og:image" content="{image}">
<meta property="og:locale" content="en">{published}
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{description}">
<meta name="twitter:image" content="{image}">
<link rel="icon" type="image/png" href="/brand/zen.png">
<link rel="alternate" type="application/rss+xml" title="Tokera — the blog" href="/blog/feed.xml">
<link rel="stylesheet" href="/base.css">
<link rel="stylesheet" href="/lib/estate.css">
<link rel="stylesheet" href="/site.css">
<script type="application/ld+json">{ld}</script>
{analytics}
</head>
<body class="tokera">
{nav}
"#,
        root = m.width.root_class(),
        description = esc(m.description),
        citation = m.cited.map(|c| c.tags()).unwrap_or_default(),
        nav = nav_bar(m.nav),
        ld = json_ld(m, &canonical, &image),
        analytics = ANALYTICS_BEACON,
    )
}

/// The structured data for this page.
///
/// Two things, always: the page itself, and the organisation that publishes it.
///
/// The organisation is the half that matters most here and is the least
/// obvious. `sameAs` is how a search engine learns that this domain, the GitHub
/// organisation, the crates.io packages and the LinkedIn page are **one
/// entity** — which is the whole problem when somebody else turns up using the
/// name. A thin site on another TLD can copy the word; it cannot produce a
/// corroborating trail of accounts that have used it since 2022.
fn json_ld(m: &Meta, canonical: &str, image: &str) -> String {
    let org = format!(
        r#"{{"@type":"Organization","@id":"{ORIGIN}/#org","name":"Tokera","url":"{ORIGIN}/",
"logo":"{ORIGIN}/favicon.png",
"sameAs":["https://github.com/tokera-xyz","https://crates.io/crates/tokera",
"https://wasmer.io/tokera","https://code.tokera.com/","https://bot.tokera.com/",
"https://battlecities.net/"]}}"#
    )
    .replace('\n', "");

    let page = match m.kind {
        // An error page describes nothing, so it claims to be nothing. The
        // organisation still goes out — it is true of the site whatever page
        // you landed on.
        Kind::Error => return format!(r#"{{"@context":"https://schema.org","@graph":[{org}]}}"#),
        Kind::Site => format!(
            r#"{{"@type":"WebSite","@id":"{ORIGIN}/#site","name":"Tokera","url":"{ORIGIN}/",
"description":"{desc}","publisher":{{"@id":"{ORIGIN}/#org"}}}}"#,
            desc = json_str(m.description),
        )
        .replace('\n', ""),
        // A paper is a `ScholarlyArticle`, which is not decoration: it is what
        // puts one in Google Scholar's vocabulary rather than a blog's.
        Kind::Article | Kind::Paper => {
            let ty = if m.kind == Kind::Paper {
                "ScholarlyArticle"
            } else {
                "BlogPosting"
            };
            let date = m
                .published
                .map(|d| format!(r#","datePublished":"{}""#, json_str(d)))
                .unwrap_or_default();
            // A paper names the people who wrote it; a post is the site's.
            let by = m
                .cited
                .map(|c| c.json())
                .unwrap_or_else(|| format!(r#","author":{{"@id":"{ORIGIN}/#org"}}"#));
            format!(
                r#"{{"@type":"{ty}","@id":"{canonical}#page","headline":"{head}",
"description":"{desc}","url":"{canonical}","image":"{image}"{date}{by},
"publisher":{{"@id":"{ORIGIN}/#org"}},
"mainEntityOfPage":"{canonical}"}}"#,
                head = json_str(m.heading),
                desc = json_str(m.description),
            )
            .replace('\n', "")
        }
    };

    format!(r#"{{"@context":"https://schema.org","@graph":[{org},{page}]}}"#)
}

/// A string safe to sit inside the JSON-LD block.
///
/// Two escapes at once, and both are needed. JSON's own — quotes, backslashes,
/// control characters — and `</`, because this JSON lives inside a `<script>`
/// element: a summary containing `</script>` would otherwise close the block
/// early and the rest of it would be parsed as markup.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' | '\r' => out.push(' '),
            '\t' => out.push(' '),
            '<' => out.push_str("\\u003C"),
            '>' => out.push_str("\\u003E"),
            '&' => out.push_str("\\u0026"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

pub fn head(m: &Meta) -> String {
    format!("{}<main class=\"{}\">\n", doc_open(m), m.width.class())
}

/// The bar for each [`Nav`], rendered once: it is made of constants.
static NAV_BARS: LazyLock<[String; 4]> =
    LazyLock::new(|| [Nav::Home, Nav::Blog, Nav::Papers, Nav::Admin].map(render_nav_bar));

/// The site's bar, with `current` marked.
pub fn nav_bar(current: Nav) -> &'static str {
    let i = match current {
        Nav::Home => 0,
        Nav::Blog => 1,
        Nav::Papers => 2,
        Nav::Admin => 3,
    };
    &NAV_BARS[i]
}

fn render_nav_bar(current: Nav) -> String {
    let links = LINKS
        .iter()
        .map(|(href, label, which)| {
            let aria = if *which == current {
                " aria-current=\"page\""
            } else {
                ""
            };
            format!("<a href=\"{href}\"{aria}>{label}</a>")
        })
        .collect::<Vec<_>>()
        .join("");

    // The other sites, as a row of icons-with-labels. Rendered here as well as
    // inside the switcher because the two answer different questions: this row
    // is "what else exists", visible without a click, and the switcher is
    // "where am I and how do I move".
    let elsewhere = ESTATE
        .iter()
        .filter(|(id, ..)| *id != ME)
        .map(|(_, name, url, icon)| {
            format!(
                "<a href=\"{url}\"><span class=\"estate-chip\" \
                 style=\"background-image:url('{icon}')\"></span>{name}</a>"
            )
        })
        .collect::<Vec<_>>()
        .join("");

    // The brand, opened out into every site. `<details>` rather than a scripted
    // popover: open, close, keyboard and Escape are the element's own
    // behaviour, so the control still works with scripts off — which matters on
    // a documents site whose whole point is that it renders without them.
    let rows = ESTATE
        .iter()
        .map(|(id, name, url, icon)| {
            let here = *id == ME;
            // The site you are on links to its own root: the switcher is also
            // the way home, which is what the brand did before it grew a menu.
            let href = if here { "/" } else { url };
            format!(
                "<a href=\"{href}\" class=\"estate-row{cls}\"{aria}>\
                 <span class=\"estate-chip\" style=\"background-image:url('{icon}')\"></span>\
                 <span class=\"estate-name\">{name}</span>{tag}</a>",
                cls = if here { " is-current" } else { "" },
                aria = if here { " aria-current=\"true\"" } else { "" },
                tag = if here {
                    "<span class=\"estate-here\">you are here</span>"
                } else {
                    ""
                },
            )
        })
        .collect::<Vec<_>>()
        .join("");

    // `hidden` until the script decides which of the two to show, so a reader
    // with JavaScript off sees neither a wrong state nor a flash of both.
    format!(
        r#"<header class="site-top">
  <details class="estate">
    <summary class="estate-current" aria-label="Switch site">
      <span class="estate-chip" style="background-image:url('/brand/tokera.png')"></span>
      <span class="estate-name">Tokera</span>
      <span class="estate-caret" aria-hidden="true">&#9662;</span>
    </summary>
    <nav class="estate-menu" aria-label="Sites">{rows}</nav>
  </details>
  <nav class="site-nav">{links}</nav>
  <nav class="site-away" aria-label="Other sites">{elsewhere}</nav>
  <div class="site-auth" id="site-auth" hidden></div>
</header>
<script type="module" src="/lib/auth.js"></script>
{DISMISS}
"#
    )
}

/// The one thing `<details>` will not do for itself: close when you click past
/// it. Without this the menu stays open behind whatever you clicked next, which
/// reads as stuck rather than as a menu.
///
/// Held out of the `format!` above because its braces would have to be doubled
/// there, and JavaScript that has been escaped for a format string is
/// JavaScript nobody wants to edit.
const DISMISS: &str = r#"<script type="module">
  document.addEventListener('click', (e) => {
    for (const d of document.querySelectorAll('details.estate[open]')) {
      if (!d.contains(e.target)) d.open = false;
    }
  });
</script>"#;

pub fn title_block(m: &Meta) -> String {
    let mut s = format!("<header class=\"doc-head\"><h1>{}</h1>", esc(m.heading));
    if let Some(sub) = m.subtitle {
        s.push_str(&format!("<p class=\"doc-sub\">{}</p>", esc(sub)));
    }
    if let Some(by) = m.byline {
        s.push_str(&format!("<p class=\"doc-by\">{}</p>", esc(by)));
    }
    s.push_str("</header>");
    s
}

/// The footer, rendered once: it is made of constants.
static FOOTER: LazyLock<String> = LazyLock::new(render_footer);

fn footer() -> &'static str {
    &FOOTER
}

fn render_footer() -> String {
    // Built from the same two lists the bar uses. The other-sites group is
    // hidden from the bar on a narrow screen, so the footer is where those
    // links have to survive — generating both from one source is what stops
    // that fallback quietly losing an entry.
    let pages = LINKS
        .iter()
        .map(|(href, label, _)| format!("<a href=\"{href}\">{label}</a>"))
        .collect::<String>();
    let away = ESTATE
        .iter()
        .filter(|(id, ..)| *id != ME)
        .map(|(_, name, url, ..)| format!("<a href=\"{url}\">{name}</a>"))
        .collect::<String>();

    format!(
        "<footer class=\"site-foot\">\
           <div>© Tokera</div>\
           <nav>{pages}<span class=\"foot-sep\" aria-hidden=\"true\"></span>{away}</nav>\
         </footer>"
    )
}

pub fn foot() -> String {
    format!("</main>\n{}\n</body>\n</html>\n", footer())
}

/// A two-pane page: an index that stays put, and a document that scrolls on its
/// own.
///
/// The footer goes **inside** the scrolling pane rather than under both. A
/// footer pinned below a pane that scrolls is a strip of dead space stealing
/// height from the thing you are reading; put it at the end of the document and
/// it arrives when the document does.
///
/// The index sits behind a fold that only a phone shows. Below the two-pane
/// width the index stacks above the document, and listing every entry there
/// pushes the document off the first screen — so it collapses to one control
/// that names what it opens. A checkbox and its label rather than `<details>`:
/// the same markup has to be open on a wide screen and closed on a narrow one,
/// which a stylesheet can do to a checkbox's siblings and cannot do to a
/// `<details>` without script.
pub fn split(m: &Meta, index: &str, view: &str) -> String {
    format!(
        "{open}<main class=\"split\">\n\
         <aside class=\"pane-index\">\
         <input type=\"checkbox\" id=\"pane-fold\" class=\"pane-fold-box\">\
         <label for=\"pane-fold\" class=\"pane-fold\">{fold}</label>\
         <div class=\"pane-body\">{index}</div>\
         </aside>\n\
         <section class=\"pane-view\"><div class=\"pane-inner\">{view}\n{footer}</div></section>\n\
         </main>\n</body>\n</html>\n",
        open = doc_open(m),
        fold = fold_label(m.nav),
        index = index,
        view = view,
        footer = footer(),
    )
}

/// What the folded index on a phone says it opens.
fn fold_label(nav: Nav) -> &'static str {
    match nav {
        Nav::Blog => "All posts",
        Nav::Papers => "All papers",
        Nav::Home | Nav::Admin => "Index",
    }
}

/// Escape for HTML text and for a double-quoted attribute value.
///
/// `crate::markdown::render` carries a private copy of this for its own output,
/// because the markdown layer must not depend on the page template. The two are
/// deliberate duplicates and must escape the same set — `& < > " '`. Anything
/// added here belongs there too.
pub fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    /// Every file under `dir`, depth first. Sorted, so a failure names the same
    /// file on every machine rather than whichever the filesystem yielded first.
    ///
    /// Hidden entries are skipped: they are not the framework. The daemon writes
    /// its own folder metadata (`.substrate.yaml`) into every folder it maps,
    /// and each copy names its own folder's path — comparing them reported
    /// drift between two copies of the framework that were identical.
    fn walk(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                if e.file_name().to_string_lossy().starts_with('.') {
                    continue;
                }
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    out.push(p);
                }
            }
        }
        out.sort();
        out
    }

    fn meta() -> Meta<'static> {
        Meta {
            heading: "H",
            subtitle: None,
            byline: None,
            description: "D",
            nav: Nav::Blog,
            width: Width::Reading,
            path: "/blog/h",
            kind: Kind::Article,
            image: None,
            published: Some("2026-01-02"),
            cited: None,
        }
    }

    /// **A paper page carries its citation**, in the tags an index reads and in
    /// its structured data; what the deposit lacks is left out, and a page that
    /// is not a paper has none.
    #[test]
    fn a_paper_carries_its_citation_tags() {
        let cited = Cited {
            title: "One Card: A \"Stack\"",
            authors: "A. Author, B. Author",
            published: "2026-12-26",
            doi: "10.5281/zenodo.1",
            pdf: "https://zenodo.org/records/1/files/a.pdf?download=1",
        };
        assert_eq!(
            cited.tags(),
            "\n<meta name=\"citation_title\" content=\"One Card: A &quot;Stack&quot;\">\
             \n<meta name=\"citation_author\" content=\"A. Author\">\
             \n<meta name=\"citation_author\" content=\"B. Author\">\
             \n<meta name=\"citation_publication_date\" content=\"2026/12/26\">\
             \n<meta name=\"citation_doi\" content=\"10.5281/zenodo.1\">\
             \n<meta name=\"citation_pdf_url\" content=\"https://zenodo.org/records/1/files/a.pdf?download=1\">"
        );
        let page = head(&Meta {
            kind: Kind::Paper,
            cited: Some(cited),
            ..meta()
        });
        let ld = page
            .split("application/ld+json\">")
            .nth(1)
            .and_then(|s| s.split("</script>").next())
            .expect("structured data");
        let ld: serde_json::Value = serde_json::from_str(ld).expect("valid JSON");
        let paper = &ld["@graph"][1];
        assert_eq!(paper["@type"], "ScholarlyArticle");
        assert_eq!(paper["author"][1]["name"], "B. Author");
        assert_eq!(paper["identifier"]["value"], "10.5281/zenodo.1");
        assert_eq!(paper["sameAs"], "https://doi.org/10.5281/zenodo.1");

        let undeposited = Cited {
            title: "T",
            ..Cited::default()
        };
        assert_eq!(
            undeposited.tags(),
            "\n<meta name=\"citation_title\" content=\"T\">"
        );
        assert!(!head(&meta()).contains("citation_"));
    }

    /// Every kind of page reports to the analytics site exactly once, inside
    /// `<head>` — error pages included, so a broken link shows up as traffic
    /// rather than disappearing.
    #[test]
    fn every_page_kind_carries_the_analytics_beacon_once() {
        let kinds = [
            ("site", Kind::Site),
            ("article", Kind::Article),
            ("paper", Kind::Paper),
            ("error", Kind::Error),
        ];
        for (name, kind) in kinds {
            let page = head(&Meta { kind, ..meta() });
            assert_eq!(
                page.matches("static.cloudflareinsights.com/beacon.min.js")
                    .count(),
                1,
                "{name}"
            );
            let beacon = page.find(ANALYTICS_BEACON).expect("beacon rendered");
            let head_end = page.find("</head>").expect("head closed");
            assert!(beacon < head_end, "{name}: beacon outside <head>");
            assert!(
                page.contains(r#""token": "d97ee514b3144213aa52da6f83e8af05""#),
                "{name}"
            );
            // Only the public host reports: a local run must not count itself.
            assert!(
                page.contains(r#"location.hostname!=="tokera.com")return;"#),
                "{name}: beacon is not gated on the public host"
            );
        }
    }

    /// On a phone the index folds behind one control instead of stacking every
    /// entry above the document, and the control names what it opens. The
    /// toggle precedes its label and the index, because the stylesheet opens
    /// the fold with sibling selectors from the toggle.
    #[test]
    fn a_split_page_folds_its_index_behind_one_labelled_control() {
        let blog = split(
            &Meta {
                width: Width::Split,
                ..meta()
            },
            "<ul class=\"pane-list\"></ul>",
            "<p>doc</p>",
        );
        let toggle = blog
            .find("<input type=\"checkbox\" id=\"pane-fold\" class=\"pane-fold-box\">")
            .expect("fold toggle");
        let label = blog
            .find("<label for=\"pane-fold\" class=\"pane-fold\">All posts</label>")
            .expect("fold label");
        let body = blog
            .find("<div class=\"pane-body\"><ul class=\"pane-list\"></ul></div>")
            .expect("index inside the fold");
        assert!(toggle < label && label < body, "{blog}");

        let papers = split(
            &Meta {
                nav: Nav::Papers,
                width: Width::Split,
                ..meta()
            },
            "",
            "",
        );
        assert!(
            papers.contains("<label for=\"pane-fold\" class=\"pane-fold\">All papers</label>"),
            "{papers}"
        );
    }

    #[test]
    fn the_current_page_is_marked_for_screen_readers_and_css() {
        let bar = nav_bar(Nav::Papers);
        assert!(
            bar.contains("href=\"/papers\" aria-current=\"page\""),
            "{bar}"
        );
        // `page` specifically: the switcher marks the current *site* with
        // `aria-current="true"`, which is a different claim about a different
        // thing, and counting both together would make this assertion drift
        // every time either nav changed.
        assert_eq!(bar.matches("aria-current=\"page\"").count(), 1);
    }

    #[test]
    fn the_other_sites_are_a_separate_group_from_this_site_s_pages() {
        let bar = nav_bar(Nav::Home);
        assert!(bar.contains("class=\"site-nav\""));
        assert!(bar.contains("class=\"site-away\""));
        for (id, name, url, ..) in ESTATE {
            if id == ME {
                continue;
            }
            assert!(bar.contains(url), "{name} missing from the bar");
            // Every one is an absolute URL to a different host — a relative
            // link here would silently resolve against this site.
            assert!(url.starts_with("https://"), "{url} is not absolute");
        }
    }

    /// The switcher names every site, marks exactly one as current, and sends
    /// that one home rather than to itself.
    #[test]
    fn the_switcher_lists_the_whole_estate_and_says_which_one_this_is() {
        let bar = nav_bar(Nav::Blog);

        assert!(bar.contains("<details class=\"estate\">"), "{bar}");
        for (_, name, ..) in ESTATE {
            assert!(bar.contains(name), "{name} is not in the switcher");
        }

        assert_eq!(
            bar.matches("estate-row").count(),
            ESTATE.len(),
            "the switcher does not have one row per site"
        );
        assert_eq!(bar.matches("is-current").count(), 1);
        assert_eq!(bar.matches("you are here").count(), 1);

        // The current site's row is the way home. Every other row leaves.
        assert!(
            bar.contains("<a href=\"/\" class=\"estate-row is-current\""),
            "the current site does not link home: {bar}"
        );
        assert!(
            !bar.contains("https://tokera.com/\" class=\"estate-row"),
            "the current site links to itself by absolute URL"
        );
    }

    /// The estate list exists twice and must say the same thing in both.
    ///
    /// Rust renders it here, and `content/common/lib/estate.js` renders it for
    /// zend's UI and the npcd console. Nothing forces them to agree, and a
    /// switcher that offers a different set of sites depending on which site
    /// you opened it from is worse than no switcher — so the two are compared
    /// rather than trusted.
    #[test]
    fn the_estate_list_matches_the_shared_module() {
        let shared = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("content")
            .join("common")
            .join("lib")
            .join("estate.js");
        let js = std::fs::read_to_string(&shared)
            .unwrap_or_else(|e| panic!("reading {}: {e}", shared.display()));

        for (id, name, url, icon) in ESTATE {
            for needle in [id, name, url, icon] {
                assert!(
                    js.contains(needle),
                    "`{needle}` is in the Rust list but not in {}",
                    shared.display()
                );
            }
        }

        // And nothing extra on the other side: count the entries rather than
        // only checking that ours are present, or a site added to the module
        // alone would never show up here.
        assert_eq!(
            js.matches("url: 'https://").count(),
            ESTATE.len(),
            "the shared module lists a different number of sites"
        );
    }

    /// Every switcher icon is the mark that site actually serves.
    ///
    /// They are copies, because the switcher is rendered by every site and
    /// a site's own favicon is unreachable exactly when that site is down —
    /// zend's row lost its mark the moment zend stopped, which is the one time
    /// somebody is looking for the way somewhere else. A copy is a second file
    /// to keep current, so it is compared against the original rather than
    /// trusted to have been updated alongside it.
    #[test]
    fn the_switcher_icons_are_the_marks_their_sites_serve() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let content = root.join("content");
        for (copy, original) in [
            ("tokera.png", content.join("tokera").join("favicon.png")),
            ("npcd.svg", content.join("npcd").join("favicon.svg")),
            (
                "battlecities.png",
                content.join("battlecities").join("favicon-32x32.png"),
            ),
            (
                "zen.png",
                root.join("..").join("zend").join("web").join("favicon.png"),
            ),
        ] {
            let mine = content.join("common").join("brand").join(copy);
            let a =
                std::fs::read(&mine).unwrap_or_else(|e| panic!("reading {}: {e}", mine.display()));
            let b = std::fs::read(&original)
                .unwrap_or_else(|e| panic!("reading {}: {e}", original.display()));
            assert_eq!(a, b, "brand/{copy} has drifted from {}", original.display());
        }
        // zend's `.ico` is the same PNG under the name browsers ask for.
        let zen = std::fs::read(content.join("common").join("brand").join("zen.png")).unwrap();
        let ico = std::fs::read(root.join("..").join("zend").join("web").join("favicon.ico"))
            .expect("zend/web/favicon.ico");
        assert_eq!(
            ico, zen,
            "zend/web/favicon.ico has drifted from brand/zen.png"
        );

        // And every icon the list names actually exists to be served.
        for (_, name, _, icon) in ESTATE {
            let file = content.join("common").join(
                icon.strip_prefix('/')
                    .expect("switcher icons are root-relative"),
            );
            assert!(file.is_file(), "{name} has no icon at {}", file.display());
        }
    }

    /// **The Zen mark is 256×256** — the size the MCP `serverInfo` icon
    /// declares (`mcp-server/src/protocol.rs`). Read from the PNG's `IHDR`:
    /// width at bytes 16–19, height at 20–23, big-endian.
    #[test]
    fn the_zen_mark_is_256_square() {
        let png = std::fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("content")
                .join("common")
                .join("brand")
                .join("zen.png"),
        )
        .unwrap();
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[16..24], [0, 0, 1, 0, 0, 0, 1, 0]);
    }

    /// Every asset zend's pages ask for exists where the host serves it from:
    /// `zend/web/`, or the shared front-end (`content/common/`) for a path
    /// under `common/`.
    ///
    /// zend cannot be compiled on every machine that touches this repo — it
    /// pulls in `candle-kernels`, which needs a CUDA toolchain — so its pages
    /// cannot be opened as part of an ordinary check. A mistyped import is then
    /// invisible: the module 404s, the page renders as a blank shell, and
    /// nothing says why. This is the cheapest thing that catches it.
    #[test]
    fn zends_pages_only_reference_files_it_ships() {
        let content = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("content");
        let web = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("zend")
            .join("web");

        let mut pages = 0;
        for page in walk(&web) {
            if page.extension().is_some_and(|e| e == "html") {
                let html = std::fs::read_to_string(&page).unwrap();
                let name = page.file_name().unwrap().to_string_lossy().into_owned();
                for reference in asset_refs(&html) {
                    // Relative references only. A root-relative path is a route
                    // the daemon serves — `/substrate` is a page, not a file —
                    // and an absolute URL belongs to somebody else entirely.
                    if reference.starts_with("http")
                        || reference.starts_with("//")
                        || reference.starts_with('/')
                    {
                        continue;
                    }
                    let rel = reference.trim_start_matches("./");
                    let target = match rel.strip_prefix("common/") {
                        Some(shared) => content.join("common").join(shared),
                        None => web.join(rel),
                    };
                    assert!(
                        target.is_file(),
                        "{name} references `{reference}`, which neither zend/web nor the \
                         shared front-end has"
                    );
                }
                pages += 1;
            }
        }
        assert!(pages >= 3, "only {pages} pages scanned — the walk is wrong");
    }

    /// The `src`, `href` and `import … from` targets in a page.
    fn asset_refs(html: &str) -> Vec<String> {
        let mut out = Vec::new();
        for (marker, close) in [("src=\"", '"'), ("href=\"", '"'), ("from '", '\'')] {
            let mut rest = html;
            while let Some(i) = rest.find(marker) {
                rest = &rest[i + marker.len()..];
                if let Some(end) = rest.find(close) {
                    let v = &rest[..end];
                    // A bare `/` is the site root, and `#…` is in-page.
                    if !v.is_empty() && v != "/" && !v.starts_with('#') {
                        out.push(v.to_owned());
                    }
                }
            }
        }
        out
    }

    /// Sign-in sends where to come back to as a whole URL, host included.
    ///
    /// The provider's registered redirect URI names one host for the estate, so
    /// the browser always returns there. A relative `next` resolves against that
    /// host rather than the one it was sent from — sign in from the npcd console
    /// and you land on tokera.com's home page, having asked to come back to the
    /// console. It reads as sign-in "moving" you and nothing errors.
    ///
    /// `safe_next` accepts an absolute URL under the cookie domain and refuses
    /// everything else, so this cannot become an open redirect.
    #[test]
    fn sign_in_comes_back_to_the_host_it_left() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            &["content", "npcd", "app.js"][..],
            &["content", "common", "lib", "auth.js"][..],
        ] {
            let path = rel.iter().fold(root.clone(), |p, s| p.join(s));
            let js = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));

            // Stated as "never assemble one without the host" rather than by
            // matching the call site, because either file may build it inline
            // or through a helper and both are fine. `location.pathname` is the
            // only way to get a host-less one, so its absence is the property.
            assert!(
                !js.contains("location.pathname"),
                "{} builds a return address without its host",
                path.display()
            );
            assert!(
                js.contains("location.href"),
                "{} has no whole-URL return address at all",
                path.display()
            );
            assert!(
                js.contains("/auth/login?next="),
                "{} does not send anyone to sign in",
                path.display()
            );
        }
    }

    /// Every shell that shows the switcher must also load its stylesheet.
    ///
    /// The failure this catches is silent rather than loud: the markup renders,
    /// the menu still opens, and it appears as an unstyled list of links piled
    /// on top of the page.
    #[test]
    fn every_shell_that_shows_the_switcher_loads_its_stylesheet() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for (path, href) in [
            (
                root.join("content").join("npcd").join("index.html"),
                "/lib/estate.css",
            ),
            (
                root.join("..").join("zend").join("web").join("index.html"),
                "lib/estate.css",
            ),
        ] {
            let html = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
            assert!(
                html.contains(href),
                "{} does not link {href}",
                path.display()
            );
        }
        // And the server-rendered one.
        assert!(head(&meta()).contains(r#"<link rel="stylesheet" href="/lib/estate.css">"#));
    }

    /// It must work with scripts off, because this site's whole claim is that
    /// it renders without them. `<details>` is what buys that; a scripted
    /// popover would not.
    #[test]
    fn the_switcher_needs_no_script_to_open() {
        let bar = nav_bar(Nav::Home);
        let menu = bar.split("<details").nth(1).expect("a switcher");
        let menu = menu.split("</details>").next().unwrap();
        assert!(
            !menu.contains("<script") && !menu.contains("onclick"),
            "the switcher's markup depends on script: {menu}"
        );
    }

    #[test]
    fn the_footer_carries_every_link_the_narrow_bar_drops() {
        // Under 860px the other-sites group is hidden from the bar, so the
        // footer is the only route to those three. Both are generated from the
        // same constants; this asserts the fallback actually holds.
        let f = footer();
        for (id, name, url, ..) in ESTATE {
            if id == ME {
                continue;
            }
            assert!(f.contains(url), "{name} missing from the footer");
        }
        for (href, label, _) in LINKS {
            assert!(f.contains(href), "{label} missing from the footer");
        }
    }

    #[test]
    fn the_head_carries_a_title_and_description() {
        let h = head(&meta());
        assert!(h.contains("<title>H · Tokera</title>"), "{h}");
        assert!(h.contains("name=\"description\" content=\"D\""), "{h}");
    }

    /// The tab reads `<heading> · Tokera` on every page but the home page, which
    /// reads `Tokera` alone.
    ///
    /// The `<title>` is the line a search engine prints as the result, so pages
    /// sharing one title are unfindable by their own names (see
    /// [`Meta::heading`]). The home page is the one page whose heading IS the
    /// brand, and it keeps the bare name rather than `Tokera · Tokera`.
    #[test]
    fn the_tab_title_is_the_heading_then_the_brand_except_at_home() {
        let title_of = |m: &Meta| -> String {
            let h = head(m);
            h.split("<title>")
                .nth(1)
                .and_then(|s| s.split("</title>").next())
                .expect("a title")
                .to_owned()
        };
        for (kind, path) in [
            (Kind::Article, "/blog/h"),
            (Kind::Paper, "/papers/p"),
            (Kind::Site, "/blog"),
            (Kind::Error, "/"),
        ] {
            let m = Meta {
                heading: "something else entirely",
                kind,
                path,
                ..meta()
            };
            assert_eq!(
                title_of(&m),
                "something else entirely · Tokera",
                "{path}: the tab does not name the page"
            );
        }
        let home = Meta {
            heading: "Tokera",
            nav: Nav::Home,
            kind: Kind::Site,
            path: "/",
            ..meta()
        };
        assert_eq!(title_of(&home), "Tokera");
    }

    #[test]
    fn text_from_a_document_cannot_close_a_tag() {
        let m = Meta {
            heading: "<script>alert(1)</script>",
            description: "a\"b",
            ..meta()
        };
        let html = format!("{}{}", head(&m), title_block(&m));
        assert!(!html.contains("<script>alert"), "{html}");
        assert!(html.contains("&lt;script&gt;"), "{html}");
        // A quote in a description would otherwise close the `content="` it
        // sits in and let the rest of the string become attributes.
        assert!(html.contains("a&quot;b"), "{html}");
    }
}
