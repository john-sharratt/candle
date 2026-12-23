# ZenJ — the rekordbox scenarios

The situations ZenJ's hands meet in rekordbox (`docs/zenj.md` §6), each with how it is met, the
test that holds it against the fake rekordbox, and what the real one on BlackWorld showed. Two
pairs of hands are covered: **keys** — the virtual controller's browse keys steered by rekordbox's
memory (`rekordbox::scenario::midi_hands`, fake `scenario::fake_keys`), which works with the desktop
locked — and **screen** — the screen's commands (`rekordbox::screen::drive`, fake `drive::fake`).

A test named `a::b` is `b` in the module `a` under `zenj/src/rekordbox/` (or `zenj/src/deck/` where
it says `deck::`). **Live** gives the day and what the real rekordbox did; *fake only* means no live
run yet; *not built* means no code meets it; *none yet* that code meets it with no test holding it.

## A. Window and screen state

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 1 | rekordbox in front | screen `ready`: the main window titled `rekordbox`, no dialog | `drive::tests::not_running_or_starting_is_said` | 2026-12-03: `ready` → "rekordbox ready: 1 windows" |
| 2 | covered by another window | raised as its taskbar button would; what still covers the point cleared — minimised, left by Escape, or a dim layer hidden — but a sign-in, an administrator's prompt and ZenJ's own screens, which are named | `screen::cover::each_window_is_cleared_its_own_way`, `a_guard_and_our_own_are_left`, `a_dim_layer_goes_after_its_dialog` | not tried |
| 3 | minimised | an iconic window is restored before it is raised | none yet | not tried |
| 4 | not running | `ready` says so | `drive::tests::not_running_or_starting_is_said` | fake only |
| 5 | still starting (`welcom` splash) | `ready` says so | `drive::tests::not_running_or_starting_is_said` | fake only |
| 6 | startup error (rekordboxAgent) | a dialog whose only way out is `Exit` is left and said | `drive::tests::a_dialog_with_only_exit_is_left_and_said` | fake only |
| 7 | other modal dialogs | `dismiss`: its cross if it has one, a safe button, else Escape; the STEMS data answered `Yes`, the analysis settings `OK`; a download waited out; before every browse key (`scenario::clearing`) | `drive::tests::what_rekordbox_opens_with_is_cleared`, `rekordbox_at_work_is_waited_out`, `preferences_left_open_are_closed`, `a_notice_with_no_cross_is_closed_by_its_button`, `a_notice_on_the_way_to_a_source_is_closed`, `scenario::clearing::a_dialog_up_is_closed`, `a_modal_dialog_behind_another_is_closed`, `a_dialog_is_read_and_closed_by_escape`, `a_dialog_is_closed_by_a_safe_button`, `scenario::runner::a_dialog_in_the_way_is_closed` | 2026-12-23: the STEMS question answered and its engine installed, the Tutorial and the iTunes notice closed; the preferences left open on their STEMS page closed before the first browse key |
| 8 | tooltips widen the picture | a tooltip is told from a dialog by its window | `screen::dialogs::a_dialog_is_told_from_the_main_window_and_a_tooltip` | fake only |
| 9 | window moved or resized | windows are laid where they stand, every look | `screen::desktop::windows_lie_where_they_stand` | fake only |
| 10 | desktop locked, asleep or disconnected | refused before any picture or input; keys work on | `screen::session::only_an_active_unlocked_session_shows_rekordbox` | 2026-12-03: a build job's disconnected session refused; keys loaded decks through it |
| 11 | someone using the mouse | the pointer goes back after each click | none yet | not tried |
| 12 | display scaling, OCR skew | per-monitor DPI aware; skewed boxes turned back | `screen::ocr::a_straightened_box_is_turned_back`, `screen::input::a_point_is_placed_across_the_desktop` | fake only |

## B. Layout modes

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 13 | Export mode, not Performance | — | not built | not built |
| 14 | 2 or 4 decks, waveform horizontal or vertical | — | not built | not built |
| 15 | browser collapsed | — | not built | not built |
| 16 | other browser views | keys: the list is told from the Related Tracks panel by its ancestry | `deck::browser::the_related_tracks_list_is_passed_over` | 2026-12-03: playlists read their own rows with Related Tracks open |

## C. Choosing a source

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 17 | the source icons | screen: the strip's icons clicked in turn, remembered; Spotify known by its tabs, TIDAL by its root with its tree scrolled to the top; keys: the source's tree item | `drive::tests::a_spotify_playlist_opens_through_your_library`, `a_tree_left_scrolled_down_is_known_by_its_root`, `a_tidal_playlist_opens_from_the_collection`, `scenario::midi_hands::sources_playlists_and_rows_onto_both_decks` | 2026-12-03: keys surveyed Spotify (180 of 186 playlists) and TIDAL (50 of 53). Screen: the build before the tabs clicked past Spotify to Beatport — Spotify shows tabs, no root; the tab reading is pending the daemon's new build |
| 18 | the source already chosen | nothing pressed: screen clicks a remembered icon at once; keys skip a place already reached | `drive::tests::a_source_found_before_is_clicked_at_once`, `scenario::midi_hands::a_place_found_is_walked_to_after` | 2026-12-03: a load into the open playlist pressed no tree key (2.2 s) |
| 19 | a first click raising only a tooltip | — | not built | not built |
| 20 | source signed out | said, never signed in | `drive::tests::a_source_signed_out_says_so`, `a_faint_log_in_is_still_read` | fake only |
| 21 | source still loading | — | not built | not built |

## D. Tree navigation

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 22 | a Spotify playlist | keys: the way counted from the cursor; the other tab passed into | `scenario::midi_hands::the_other_tab_is_passed_into`, `deck::tree::the_way_is_counted_from_the_cursor` | 2026-12-03: Your Library and Made to DJ playlists loaded |
| 23 | a TIDAL playlist | keys and screen | `drive::tests::a_tidal_playlist_opens_from_the_collection`, `scenario::midi_hands::a_tidal_survey_reads_its_collection` | 2026-12-03: 50 of 53 read; loads not tried (no subscription) |
| 24 | the Collection tree | — | not built | not built |
| 25 | an expanded folder left expanded | keys: an open folder is passed through, never pressed | `deck::tree::the_way_is_counted_from_the_cursor` | 2026-12-03: every survey |
| 26 | a collapsed parent | opened first, given time to make its items | `deck::tree::a_path_is_walked_through_folders_not_made_yet` | 2026-12-03: Made to DJ / Intro to DJ |
| 27 | below the visible tree | keys: rows counted, not seen; screen: scrolled to | `drive::tests::a_playlist_below_what_shows_is_scrolled_to`, `scenario::midi_hands::a_playlist_is_reached_in_one_burst` | 2026-12-03: every survey |
| 28 | duplicate names | exact names only, a path through folders | `scenario::target::a_target_is_read` | 2026-12-03: surveys reach each by path |
| 29 | OCR misreads | keys read names from memory; screen opens a garbled selected row, places a selected Spotify tab it cannot read by the others, and passes over a playlist picture's scraps read before its name | `drive::tests::a_selected_row_that_reads_garbled_is_still_opened`, `drive::browser::a_pictures_scraps_before_a_name_are_passed_over` | keys: no OCR. Screen, 2026-12-03: the selected Your Library tab unread and placed by the pitch of the others, clicked by hand at that place, chose it; `V-' Yen 2019` and `E Makes It Wetter` read in Your Library |
| 30 | long names cut with `…` | keys read whole names from memory | `deck::tree::an_item_is_read_with_its_children` | keys: no truncation |
| 31 | a playlist that is not there | named as not found | `drive::tests::a_playlist_not_there_is_named`, `scenario::midi_hands::what_is_not_there_is_not_found` | 2026-12-03: survey targets missing in a tab were said |
| 32 | the list's header confirmed | keys: the display data's place; screen: `NAME (N Tracks)` | `drive::browser::the_list_begins_at_its_title`, `deck::display::the_decks_and_the_place_are_read` | 2026-12-03: every load |

## E. Refreshing

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 33 | a refresh brings in what the service added | screen `refresh`: TIDAL's folder, or Spotify's Made to DJ tab, then the playlist again | `drive::tests::a_refresh_brings_in_what_the_service_added`, `a_spotify_list_is_refreshed_through_its_tabs` | pending the daemon's new build |
| 34 | reopen where there is no refresh | the same reopening | `drive::tests::a_refresh_brings_in_what_the_service_added` | fake only |
| 35 | how long a change takes to appear | — | not built | not built |
| 36 | refresh while a deck plays | — | not built | not built |

## F. Track list

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 37 | reading rows | keys: the TrackList's rows from memory, once steady and not the last list's | `deck::browser::the_track_list_and_its_rows_are_found`, `scenario::midi_hands::the_last_lists_rows_are_not_taken` | 2026-12-03: 13,077 Spotify rows, 4,823 TIDAL |
| 38 | select by title and artist | keys: rows counted from the selection | `drive::tests::a_row_is_selected_by_title_and_artist`, `scenario::midi_hands::a_target_is_loaded` | 2026-12-03: loads by target |
| 39 | a track off screen | keys: rows counted, not seen | `scenario::midi_hands::a_target_is_loaded` | 2026-12-03: loads by target |
| 40 | the search box | — | not built | not built |
| 41 | sort order changed | — | not built | not built |
| 42 | an empty playlist | no rows: said as not found | `scenario::midi_hands::what_is_not_there_is_not_found` | 2026-12-03: the ZenJ playlists |
| 43 | rows loading or unavailable | — | not built | not built |
| 44 | selected vs loaded row colour | — | not built | not built |

## G. Loading to a deck

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 45 | load via MIDI | the deck's load key on the selected row, confirmed by the deck's song | `scenario::midi_hands::sources_playlists_and_rows_onto_both_decks` | 2026-12-03: loads onto both decks |
| 46 | a playing deck | refused, as is a deck whose play its player does not say | `scenario::midi_hands::a_deck_on_air_is_never_loaded`, `deck::players::a_deck_plays_by_the_players_holding_its_song` | 2026-12-03: refused on a playing deck 1; loaded once paused |
| 47 | the same track already on the deck | done, nothing pressed | `scenario::midi_hands::a_deck_on_air_is_never_loaded` | 2026-12-03: done on a playing deck |
| 48 | buffering or analysis wait | keys: a load is done only once its deck's tempo reads as one (the deck reader's tempo chain; 0 until rekordbox has analysed the track), waited for 30 s, else said as not ready; `zenj browse` shows a deck still analysing | `scenario::midi_hands::a_load_waits_for_its_track_to_be_analysed` | 2026-12-03: House Mixing 101 #3 (a stream not loaded before) done in 16.5 s, analysed, against 2.2 s for an analysed track in the same list |
| 49 | load failure | confirmed or given up | `conductor::loader::a_load_is_confirmed_or_given_up` | fake only |
| 50 | drag-to-deck | — | not built | not built |
| 64 | Spotify refuses the track: the account is past its streaming limit | rekordbox's own log says it (`spotify_log`); the load is asked for once and says why | `scenario::midi_hands::a_track_spotify_refuses_is_asked_for_once`, `conductor::loader::a_track_spotify_refuses_is_asked_for_once`, `spotify_log::the_last_refusal_is_read` | 2026-12-23: six loads pressed three times each, 18 refusals, before the log was read; then Gypsy Woman's load ended on its refusal, saying why |

## H. Top bar and settings

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 51 | Link on | screen `link_on`: clicked only when not blue | `drive::tests::link_is_switched_on_only_when_off` | 2026-12-03: read as on; `link_on` left it |
| 52 | per-deck LINK | — | not built | not built |
| 53 | MIDI button | — | not built | not built |
| 54 | preferences read | `rekordbox::settings`, the settings file | `settings::the_settings_lie_beside_the_mappings`, `a_value_is_changed_on_its_line` | fake only |
| 55 | stems per deck | — | not built | not built |
| 56 | Automix panel | — | not built | not built |

## I. Recovery

| # | Scenario | Met by | Fake test | Live |
|---|---|---|---|---|
| 57 | a click or key that does nothing | tried again; never more than a bound | `drive::tests::a_click_that_does_not_take_is_made_again`, `clicks_that_never_take_are_a_fault`, `scenario::midi_hands::lost_presses_are_pressed_again` | 2026-12-03: lost presses pressed again in surveys |
| 58 | a dialog mid-routine | the command stops and says it | `drive::tests::a_dialog_mid_way_stops_the_command`, `scenario::load::a_browser_left_elsewhere_and_a_dialog_mid_way` | fake only |
| 59 | rekordbox crashes mid-routine | keys: every press and look first asks the process opened whether it still runs (its exit code); once it has ended the routine stops at once, saying "rekordbox has stopped", a survey with it; the next routine opens the rekordbox started again | `scenario::midi_hands::a_crash_mid_routine_ends_it` | fake only: crashing the real one mid-set is not done on purpose |
| 60 | two routines at once | `hands_lock`: an exclusive lock on `hands.lock` in the state folder, taken by every load, survey, browser preparation, `zenj browse` and screen act that works the screen; the second waits 30 s, then is refused naming the first; a crashed holder's lock goes with its process | `hands_lock::a_second_routine_waits_then_is_refused_naming_the_first`, `hands_let_go_are_taken_by_one_waiting`, `tools::screen::only_an_act_that_works_the_screen_holds_the_hands` | fake only |
| 61 | a person on the FLX4 or the mouse | the conductor lets a touched control go | `hands::a_touch_takes_back_a_control_or_the_mixer`, `conductor::runner::a_taken_control_is_left_alone` | fake only |
| 62 | a rekordbox update moves things | globals found by their code; classes by name; the screen's layout checked against the real one and the fake kept to it | `binary::locate::a_new_release_is_found_by_its_code`, `binary::classes::classes_are_found_by_name` | 2026-12-03: Spotify's browser had become tabs with no root; the screen commands and the fake were moved to it |
| 63 | speed | every browse step timed | — | 2026-12-03: an open playlist load 2.2 s; across tabs 11.4 s |
| 65 | rekordbox still closing | its windows gone and its process not: a close says it is closing, an open waits up to 20 s for it to go | `process::one_with_no_window_left_is_closing` | 2026-12-23: gone 35 to 60 s after it was asked |
