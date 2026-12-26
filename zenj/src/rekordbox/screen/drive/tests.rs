//! The commands against the fake rekordbox: every scenario of §6.4's list
//! the screen covers, the faults among them — each command must end where it
//! says or name what stopped it.

use super::fake::{Dialog, Fake};
use super::*;

fn drive() -> Drive<Fake> {
    Drive::new(Fake::new())
}

/// **A TIDAL playlist opens from the collection**: the source found on the
/// strip, Tidal, My Collection and Playlists opened in turn, NYE Next open
/// with its one track (§6.4 C17, D23, D32).
#[test]
fn a_tidal_playlist_opens_from_the_collection() {
    let mut d = drive();
    assert_eq!(d.open_playlist(Source::Tidal, "NYE Next"), Ok(Some(1)));
    assert_eq!(d.ui.on, Some(Source::Tidal));
    assert_eq!(d.ui.open.as_deref(), Some("NYE Next"));
}

/// **A Spotify playlist opens through its Your Library tab** (C17, D22):
/// Spotify is known by its tabs — no root line, the selected tab not read —
/// and left on Made to DJ, Your Library is chosen first.
#[test]
fn a_spotify_playlist_opens_through_your_library() {
    let mut d = drive();
    d.ui.tab = 1;
    assert_eq!(d.open_playlist(Source::Spotify, "NYE 2027"), Ok(Some(1)));
    assert_eq!(d.ui.open.as_deref(), Some("NYE 2027"));
    assert_eq!(d.ui.tab, 0, "Your Library");
}

/// **TIDAL left scrolled down is still known** (C17): its root, out of
/// sight, is scrolled back to before the tree is judged.
#[test]
fn a_tree_left_scrolled_down_is_known_by_its_root() {
    let mut d = drive();
    d.ui.expanded = ["Tidal", "My Collection", "Playlists"]
        .map(String::from)
        .into();
    d.ui.visible = 3;
    d.ui.scrolls.insert(Some(Source::Tidal), 4);
    assert_eq!(d.open_playlist(Source::Tidal, "NYE Next"), Ok(Some(1)));
}

/// **A Spotify list is refreshed by leaving its tab and coming back** (E33).
#[test]
fn a_spotify_list_is_refreshed_through_its_tabs() {
    let mut d = drive();
    d.open_playlist(Source::Spotify, "NYE 2027").unwrap();
    d.ui.pending
        .push(("NYE 2027".into(), ("Reserva".into(), "MRAK".into())));
    assert_eq!(d.refresh(Source::Spotify, "NYE 2027"), Ok(Some(2)));
    assert_eq!(d.ui.tab, 0);
}

/// **A source already on, or found before, costs no search** (C18): the
/// second time, its icon is clicked at once.
#[test]
fn a_source_found_before_is_clicked_at_once() {
    let mut d = drive();
    d.source(Source::Tidal).unwrap();
    let first = d.ui.clicks;
    assert_eq!(d.source(Source::Tidal).map(|_| ()), Ok(()), "already on");
    assert_eq!(d.ui.clicks, first, "nothing clicked");
    d.ui.on = None;
    d.source(Source::Tidal).unwrap();
    assert_eq!(d.ui.clicks, first + 1, "its icon, remembered");
    let mut later = Drive::knowing(Fake::new(), d.icons.clone());
    later.source(Source::Tidal).unwrap();
    assert_eq!(later.ui.clicks, 1, "by the next piece of work too");
}

/// **A click that does not take is made again** (C19, I57): the first click
/// on each of two icons and on a folder is lost; the playlist still opens.
#[test]
fn a_click_that_does_not_take_is_made_again() {
    let mut d = drive();
    d.ui.drop = 3;
    assert_eq!(d.open_playlist(Source::Tidal, "NYE Next"), Ok(Some(1)));
}

/// **Clicks that never take are a fault, not a loop** (I57): every click
/// lost, opening Link says so.
#[test]
fn clicks_that_never_take_are_a_fault() {
    let mut d = drive();
    d.ui.link = false;
    d.ui.drop = u32::MAX;
    assert_eq!(
        d.link_on(),
        Err(Fault::NoEffect("switching Link on".into()))
    );
}

/// **A playlist below what shows is scrolled to** (D27): only four rows show.
#[test]
fn a_playlist_below_what_shows_is_scrolled_to() {
    let mut d = drive();
    d.ui.visible = 4;
    assert_eq!(d.open_playlist(Source::Tidal, "NYE Next"), Ok(Some(1)));
}

/// **A selected row that reads garbled is still opened** (D29): white on
/// blue read as `ay IS` on BlackWorld; each folder is opened where it was
/// found, and a first click lost on the way.
#[test]
fn a_selected_row_that_reads_garbled_is_still_opened() {
    let mut d = drive();
    d.ui.garble = true;
    assert_eq!(d.open_playlist(Source::Tidal, "NYE Next"), Ok(Some(1)));
    let mut d = drive();
    d.ui.garble = true;
    d.ui.drop = 1;
    assert_eq!(d.open_playlist(Source::Spotify, "NYE 2027"), Ok(Some(1)));
}

/// **A playlist that is not there is named, not guessed** (D31).
#[test]
fn a_playlist_not_there_is_named() {
    let mut d = drive();
    assert_eq!(
        d.open_playlist(Source::Tidal, "NYE Never"),
        Err(Fault::NotFound(
            "\"NYE Never\" in the browser's tree".into()
        ))
    );
    assert_eq!(d.ui.open, None, "nothing opened on a guess");
}

/// **A source signed out says so** (C20).
#[test]
fn a_source_signed_out_says_so() {
    let mut d = drive();
    d.ui.signed_out = vec![Source::Spotify];
    assert_eq!(
        d.open_playlist(Source::Spotify, "NYE Next"),
        Err(Fault::SignedOut("Spotify".into()))
    );
}

/// **A signed-out source whose `Log in` a whole look misses still says so**
/// (C20): BlackWorld's TIDAL showed the boxed button and the whole screen's
/// reading had no word of it; the strip beside the root, read on its own,
/// does.
#[test]
fn a_faint_log_in_is_still_read() {
    let mut d = drive();
    d.ui.signed_out = vec![Source::Tidal];
    d.ui.faint = true;
    assert_eq!(
        d.open_playlist(Source::Tidal, "NYE Next"),
        Err(Fault::SignedOut("Tidal".into()))
    );
}

/// **A strip with no such source is a fault** (C17).
#[test]
fn a_strip_without_the_source_is_a_fault() {
    let mut d = drive();
    d.ui.strip.retain(|s| *s != Some(Source::Tidal));
    assert_eq!(
        d.source(Source::Tidal).map(|_| ()),
        Err(Fault::NotFound("the Tidal source's icon".into()))
    );
}

/// **rekordbox not running, or still starting, is said** (A4, A5).
#[test]
fn not_running_or_starting_is_said() {
    let mut d = drive();
    d.ui.title = "welcom".into();
    assert_eq!(d.ready().map(|_| ()), Err(Fault::Starting("welcom".into())));
    d.ui.running = false;
    assert!(matches!(d.ready(), Err(Fault::NotRunning(_))));
}

/// **rekordbox starting is waited for**, and one that never starts is said.
#[test]
fn a_start_is_waited_for() {
    let mut d = drive();
    (d.ui.title, d.ui.welcomes) = ("welcom".into(), 12);
    assert_eq!(d.started(), Ok(()));
    assert_eq!(d.ui.title, "rekordbox");
    d.ui.title = "welcom".into();
    assert_eq!(d.started(), Err(Fault::Starting("welcom".into())));
}

/// **TIDAL is searched from its tree folded up**, as rekordbox opens on it:
/// its root is opened for the item its search is under.
#[test]
fn tidal_is_searched_from_a_folded_tree() {
    let mut d = drive();
    d.ui.on = Some(Source::Tidal);
    assert_eq!(d.search(Source::Tidal, "Galvanize"), Ok(()));
    assert_eq!(d.ui.searched, ["Galvanize"]);
    assert!(d.ui.expanded.contains("Tidal"));
}

/// **A dialog in front is read, and closed by Escape** (A6, A7, I58).
#[test]
fn a_dialog_is_read_and_closed_by_escape() {
    let mut d = drive();
    d.ui.dialogs.push(Dialog::new(
        "Update",
        &["A new version is out"],
        true,
        &["Update now"],
    ));
    assert_eq!(
        d.ready().map(|_| ()),
        Err(Fault::Dialog {
            title: "Update".into(),
            text: vec![
                "Update".into(),
                "A new version is out".into(),
                "Update now".into()
            ]
        })
    );
    assert_eq!(d.dismiss(), Ok(vec!["Update".to_string()]));
    assert_eq!(d.ui.answered, ["Escape"]);
    assert_eq!(d.open_playlist(Source::Tidal, "NYE Next"), Ok(Some(1)));
}

/// **A dialog Escape leaves is closed by a button that harms nothing**.
#[test]
fn a_dialog_is_closed_by_a_safe_button() {
    let mut d = drive();
    d.ui.dialogs.push(Dialog::new(
        "Analysis",
        &["Analysing 3 tracks"],
        false,
        &["OK"],
    ));
    assert_eq!(d.dismiss(), Ok(vec!["Analysis".to_string()]));
    assert!(d.ui.dialogs.is_empty());
}

/// **What rekordbox opens with is cleared** (A6), as on BlackWorld
/// 2026-12-23: the STEMS data's question is modal, so the tutorial in front
/// of it takes nothing until it is answered — `Yes`, and never by the Escape
/// meant for the tutorial, since that and `No` switch stems off; then the
/// tutorial by its cross, nothing in it clicked.
#[test]
fn what_rekordbox_opens_with_is_cleared() {
    let mut d = drive();
    let mut stems = Dialog::new(
        "",
        &["No data for STEMS Engine.", "Do you want to download it?"],
        true,
        &["Yes", "No"],
    );
    stems.modal = true;
    stems.at = Rect::new(1700, 60, 866, 336);
    d.ui.dialogs.push(stems);
    let mut tutorial = Dialog::new("Tutorial", &["rekordbox tutorial"], false, &["2. Mix"]);
    tutorial.cross = true;
    d.ui.dialogs.push(tutorial);
    assert_eq!(
        d.dismiss(),
        Ok(vec!["".to_string(), "Tutorial".to_string()])
    );
    assert_eq!(d.ui.answered, ["Yes"]);
}

/// **Work a dialog came up in is done once more, the dialog cleared**; any
/// other fault is its answer.
#[test]
fn work_goes_on_past_a_dialog() {
    let mut d = drive();
    let update = || Dialog::new("Update", &["A new version is out"], false, &["OK"]);
    d.ui.dialogs.push(update());
    let mut done = 0;
    let came = d.past_dialogs(|d| {
        done += 1;
        d.open_playlist(Source::Tidal, "NYE Next")
    });
    assert_eq!((came, done), (Ok(Some(1)), 2));
    let mut tried = 0;
    let came = d.past_dialogs(|_| {
        tried += 1;
        Err::<(), _>(Fault::NoEffect("x".into()))
    });
    assert_eq!((came, tried), (Err(Fault::NoEffect("x".into())), 1));
}

/// **rekordbox at work is waited out, never cancelled**: the STEMS data
/// downloading, whose one button is Cancel; one that takes longer than a
/// caller waits is said, and left to go on.
#[test]
fn rekordbox_at_work_is_waited_out() {
    let mut d = drive();
    let mut works = Dialog::new(
        "Downloading STEMS Engine",
        &["73629696 / 146251127[Bytes]"],
        true,
        &["Cancel"],
    );
    works.modal = true;
    works.lasts = Some(5);
    d.ui.dialogs.push(works.clone());
    assert_eq!(d.dismiss(), Ok(vec![]));
    works.lasts = None;
    d.ui.dialogs.push(works);
    assert_eq!(
        d.dismiss(),
        Err(Fault::Unready(
            "rekordbox is at work: Downloading STEMS Engine / 73629696 / 146251127[Bytes] / Cancel"
                .into()
        ))
    );
    assert!(d.ui.answered.is_empty());
}

/// **A dialog with its progress on it is at work whatever it says**, and one
/// that only speaks of a percentage is not.
#[test]
fn progress_is_work_whatever_it_says() {
    let mut d = drive();
    let mut works = Dialog::new("", &["Reading your crates", "67%"], true, &["Cancel"]);
    works.lasts = Some(3);
    d.ui.dialogs.push(works);
    assert_eq!(d.dismiss(), Ok(vec![]));
    d.ui.dialogs.push(Dialog::new(
        "Offer",
        &["Save 50% on a plan"],
        false,
        &["Later"],
    ));
    assert_eq!(d.dismiss(), Ok(vec!["Offer".to_string()]));
    assert_eq!(d.ui.answered, ["Later"]);
}

/// **rekordbox's preferences left open are closed, not waited out**, though
/// they speak of loading.
#[test]
fn preferences_left_open_are_closed() {
    let mut d = drive();
    let mut preferences = Dialog::new(
        "Preferences",
        &[
            "Enable the STEMS Function",
            "Reset the MUTE/SOLO state while loading",
        ],
        false,
        &["Reset to defaults"],
    );
    preferences.cross = true;
    d.ui.dialogs.push(preferences);
    assert_eq!(d.dismiss(), Ok(vec!["Preferences".to_string()]));
    assert!(d.ui.running);
}

/// **A notice with no cross is closed by its button**, read `0K`: asked to
/// close, it took rekordbox with it.
#[test]
fn a_notice_with_no_cross_is_closed_by_its_button() {
    let mut d = drive();
    d.ui.dialogs.push(Dialog::new(
        "iTunes xml notice",
        &["Settings must be configured to display the iTunes library."],
        false,
        &["0K"],
    ));
    assert_eq!(d.dismiss(), Ok(vec!["iTunes xml notice".to_string()]));
    assert!(d.ui.running);
    assert_eq!(d.ui.answered, ["0K"]);
}

/// **A notice that another source's icon shows is closed, and the search for
/// the source goes on.**
#[test]
fn a_notice_on_the_way_to_a_source_is_closed() {
    let mut d = drive();
    d.ui.dialog_at_click = Some((
        1,
        Dialog::new("iTunes xml notice", &["iTunes Library"], false, &["OK"]),
    ));
    assert!(d.source(Source::Tidal).is_ok());
    assert_eq!(d.ui.answered, ["OK"]);
}

/// **A modal dialog behind another is closed first**: the one in front does
/// not go, so the one that holds it up is tried.
#[test]
fn a_modal_dialog_behind_another_is_closed() {
    let mut d = drive();
    let mut asks = Dialog::new("Analysis", &["Analysing"], false, &["OK"]);
    asks.modal = true;
    asks.at = Rect::new(1700, 60, 866, 336);
    d.ui.dialogs.push(asks);
    let mut tutorial = Dialog::new("Tutorial", &["rekordbox tutorial"], false, &["2. Mix"]);
    tutorial.cross = true;
    d.ui.dialogs.push(tutorial);
    assert_eq!(
        d.dismiss(),
        Ok(vec!["Analysis".to_string(), "Tutorial".to_string()])
    );
    assert_eq!(d.ui.answered, ["OK"]);
}

/// **A dialog whose only way out is Exit is left, and said** (A6): rekordbox
/// is never quit to close a dialog.
#[test]
fn a_dialog_with_only_exit_is_left_and_said() {
    let mut d = drive();
    d.ui.dialogs.push(Dialog::new(
        "Error",
        &["Communication with rekordboxAgent failed."],
        false,
        &["Exit"],
    ));
    assert!(matches!(d.dismiss(), Err(Fault::Dialog { title, .. }) if title == "Error"));
    assert_eq!(d.ui.dialogs.len(), 1, "Exit not pressed");
}

/// **A dialog that comes up mid-way stops the command** (I58): it comes up
/// as a folder is opened; the command says it, and does not click on.
#[test]
fn a_dialog_mid_way_stops_the_command() {
    let mut d = drive();
    d.source(Source::Tidal).unwrap();
    d.ui.dialog_at_click = Some((
        d.ui.clicks + 1,
        Dialog::new("Sign in", &["Sign in to TIDAL"], true, &["Cancel"]),
    ));
    let r = d.open_playlist(Source::Tidal, "NYE Next");
    assert!(
        matches!(r, Err(Fault::Dialog { ref title, .. }) if title == "Sign in"),
        "{r:?}"
    );
    let clicks = d.ui.clicks;
    assert!(d.ready().is_err());
    assert_eq!(d.ui.clicks, clicks);
    d.dismiss().unwrap();
    assert_eq!(
        d.open_playlist(Source::Tidal, "NYE Next"),
        Ok(Some(1)),
        "and recovers"
    );
}

/// **A refresh brings in what the service added** (E33): a track stocked
/// through the API shows only once the list is opened afresh — and the
/// refresh never touches the account buttons beside the root.
#[test]
fn a_refresh_brings_in_what_the_service_added() {
    let mut d = drive();
    d.open_playlist(Source::Tidal, "NYE Next").unwrap();
    d.ui.pending
        .push(("NYE Next".into(), ("The Pact".into(), "Anyma".into())));
    assert!(d.rows().unwrap().iter().all(|r| r.title != "The Pact"));
    assert_eq!(d.refresh(Source::Tidal, "NYE Next"), Ok(Some(2)));
    let rows = d.rows().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1].title, "The Pact");
    assert!(d.ui.signed_out.is_empty(), "still signed in");
}

/// **A row is selected by its title and artist; one not there is said**
/// (F38).
#[test]
fn a_row_is_selected_by_title_and_artist() {
    let mut d = drive();
    d.open_playlist(Source::Tidal, "NYE Next").unwrap();
    let r = d.select("Voices In My Head", Some("Anyma")).unwrap();
    assert_eq!(r.artist, "Anyma");
    assert_eq!(d.ui.selected.as_deref(), Some("Voices In My Head"));
    assert_eq!(
        d.select("Voices In My Head", Some("Somebody Else"))
            .map(|r| r.title),
        Err(Fault::NotFound(
            "the row \"Voices In My Head\" in the open list".into()
        ))
    );
}

/// **Link is switched on only when off** (H51): on, nothing is clicked; off,
/// it is clicked once and checked lit.
#[test]
fn link_is_switched_on_only_when_off() {
    let mut d = drive();
    assert_eq!(d.link(), Ok(true));
    d.link_on().unwrap();
    assert_eq!(d.ui.clicks, 0);
    d.ui.link = false;
    d.link_on().unwrap();
    assert!(d.ui.link);
    assert_eq!(d.ui.clicks, 1);
}

/// **A service that answers nothing is not asked again**: its dialog is
/// cleared, and it is a refusal.
#[test]
fn a_network_error_is_a_refusal() {
    let mut d = drive();
    d.ui.dialogs.push(Dialog::new(
        NETWORK,
        &["Fix your internet connection environment then try again."],
        false,
        &["OK"],
    ));
    let mut done = 0;
    let came = d.past_dialogs(|d| {
        done += 1;
        d.ready().map(|_| ())
    });
    assert_eq!((came, done), (Err(Fault::Refused(NETWORK.into())), 1));
    assert!(d.ui.dialogs.is_empty());
}
