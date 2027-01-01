/* What a tick's card shows: what the character read, and what it then called.
 *
 * The daemon writes an answer onto the call it belongs to. The character reads
 * it at its NEXT tick, so that is where the page puts it: a card then says what
 * it saw above and what it did below. No DOM here, so the tests run it as it
 * stands.
 */

/* An act arrives as "tool — what was asked → what came of it", with `✗` in
 * place of the arrow when the world refused it. Three parts, set in three
 * faces: the tool in mono, what it asked for in the body face, and what came
 * back in a quieter one — green-ish when it landed, warn when it did not.
 *
 * Split on the marks rather than parsed, because they are single characters
 * chosen for exactly this (`runtime::LANDED` / `runtime::REFUSED`) and cannot
 * appear inside either half's prose. An act with nothing to report — one that
 * happens in a head — has no arrow and simply has no outcome part.
 *
 * The intent half is searched for the mark rather than the whole string: an
 * outcome can quote a room name containing an em-dash, and splitting the tool
 * off first means only the tail is ever scanned for the arrow. */
export function splitAct(text) {
  const i = text.indexOf(' — ');
  let tool = text;
  let intent = '';
  if (i !== -1) {
    tool = text.slice(0, i);
    intent = text.slice(i + 3);
  }
  for (const [mark, ok] of [[' → ', true], [' ✗ ', false]]) {
    const j = intent.indexOf(mark);
    if (j !== -1) {
      return { tool, intent: intent.slice(0, j), said: intent.slice(j + mark.length), ok };
    }
    /* A no-argument act — `recall`, `reflect` with nothing — puts the mark
     * straight after the tool, so the whole tail is the outcome. */
    if (i === -1 && tool.indexOf(mark.trimEnd()) !== -1) {
      const k = tool.indexOf(mark.trimEnd());
      return { tool: tool.slice(0, k), intent: '', said: tool.slice(k + mark.length - 1), ok };
    }
  }
  return { tool, intent, said: '', ok: true };
}

/* What a tick without a call was: one that failed, and why, or a turn that was
 * taken and made no call. The two need opposite things of whoever reads the
 * page, so they never share a line. */
export function without(tick) {
  if (tick.failed) return { failed: true, text: 'failed: ' + tick.failed };
  const heard = (tick.perceived || []).some((p) => p.trim());
  return { failed: false, text: heard ? 'only heard this, and did nothing' : 'did nothing' };
}

/* The ticks, newest first as they came, each with `answers` (what came back from
 * the calls of its character's tick before) and `calls` (its own).
 *
 * A call keeps its answer beside it until its character has ticked again: an
 * answer nobody has read yet has no other place, and must not be lost. */
export function withAnswers(ticks) {
  const later = new Map();   // character -> its tick after the one at hand
  return ticks.map((t) => {
    const tick = { ...t, answers: [], calls: (t.acts || []).map((text) => ({ text, ...splitAct(text) })) };
    const next = later.get(String(t.npc_id));
    if (next) {
      next.answers = tick.calls.filter((c) => c.said).map(({ tool, said, ok }) => ({ tool, said, ok }));
      tick.calls = tick.calls.map((c) => ({ ...c, said: '' }));
    }
    later.set(String(t.npc_id), tick);
    return tick;
  });
}
