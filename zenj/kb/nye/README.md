# NYE Ascent knowledge base

What ZenJ picks the night's tracks from. A pick request names `craft.md`,
`ranking.md` and the cards it needs in `knowledge_base` (zend chat API), so
they are placed whole in the order given and never scanned.

- `songs.yaml` — **the file to edit**: whose each song is, its priority, its
  tempo, key and energy, and notes for Zen. Its fields are listed at its top.
- `studied.json` — what is measured of every ranked song: rekordbox's tempo,
  key, grid, phrases and loudness, and when it is sung. ZenJ writes it
  (`zenj library lyrics`, `zenj library studied`); not edited, and not named
  in a request.
- `craft.md` — how to read the ranking and the cards, and how to choose.
  Written by hand. It names the ranks of midnight, the trance end and the
  end of the night, which move when songs are added; a test fails until it
  names the right ones.
- `lights.md` — how the house is lit for a song: the looks, colours and speeds John chose in the
  room, and when each is for. What the planning of the lights is given.
- `mixing.md` — how one song becomes the next: what Zen chooses each mix by. ZenJ reads it for
  every mix, so an edit holds from the next one.
- `ranking.md` — the ranking, R&B to trance, one line per track.
- `cards/NNN-slug.md` — one card per ranked track: tempo, key, energy, set
  position, the published NYE sets it was played in and what DJs played around it.

After editing `songs.yaml`, run `zenj ascent` from the repository's root and
commit what it writes to `ranking.md` and `cards/`. It places each song that
has a `stage`, moves every rank after it, and adds what the file says to the
song's card. Running it again changes nothing, and a song deleted from the
file leaves the ranking. ZenJ reads all of it when it starts, so restart it to
play by a change.
