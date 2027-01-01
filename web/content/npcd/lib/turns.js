/* A character's turns, taken apart for reading.
 *
 * `/v1/npc/:nid/prompt-tokens` answers the turns a character still carries as
 * the text they were sealed with, in the model's own chat template:
 *
 *   <|im_start|>user
 *   <tool_response>
 *   what a program answered
 *   </tool_response>
 *
 *   what it was shown<|im_end|>
 *   <|im_start|>assistant
 *   <think>
 *   its thinking
 *   </think>
 *
 *   <tool_call>
 *   {"name": "run", "arguments": {"command": "std/wait.py"}}
 *   </tool_call><|im_end|>
 *
 * Nothing here touches the page, so `web/tests/pulse_page_js.rs` runs it as
 * written. */

/* Take every `<tag>…</tag>` out of `text`. Answers what was inside each and
 * what is left. A block the turn ended inside of has no closing tag and runs to
 * the end: a thought cut short is still a thought. */
function take(text, tag) {
  const open = '<' + tag + '>';
  const close = '</' + tag + '>';
  const inside = [];
  let rest = '';
  let at = 0;
  for (;;) {
    const i = text.indexOf(open, at);
    if (i === -1) return { inside, rest: (rest + text.slice(at)).trim() };
    rest += text.slice(at, i);
    const j = text.indexOf(close, i + open.length);
    const body = text.slice(i + open.length, j === -1 ? undefined : j).trim();
    if (body) inside.push(body);
    if (j === -1) return { inside, rest: rest.trim() };
    at = j + close.length;
  }
}

/* One call: its tool and each argument as `[name, value]`, a value that is not
 * text as JSON. A call that is not the JSON it should be is shown as it was
 * written, because a malformed call is exactly what somebody watching needs to
 * see. */
function callOf(raw) {
  try {
    const c = JSON.parse(raw);
    if (c && typeof c.name === 'string') {
      return {
        tool: c.name,
        args: Object.entries(c.arguments || {})
          .map(([k, v]) => [k, typeof v === 'string' ? v : JSON.stringify(v)]),
      };
    }
  } catch (_) { /* shown as written */ }
  return { tool: null, raw };
}

/**
 * One sealed turn as `{answered, shown, thinking, calls, said}`: what its
 * programs and acts answered, what the world showed it, what it thought, the
 * calls it made, and the words it wrote outside any call.
 */
export function readTurn(text) {
  const turn = { answered: [], shown: '', thinking: '', calls: [], said: '' };
  const shown = [];
  const thinking = [];
  const said = [];
  for (const part of String(text || '').split('<|im_start|>')) {
    const nl = part.indexOf('\n');
    if (nl === -1) continue;
    const role = part.slice(0, nl).trim();
    const body = part.slice(nl + 1).split('<|im_end|>')[0];
    if (role === 'assistant') {
      const thought = take(body, 'think');
      const called = take(thought.rest, 'tool_call');
      thinking.push(...thought.inside);
      turn.calls.push(...called.inside.map(callOf));
      if (called.rest) said.push(called.rest);
    } else {
      const answers = take(body, 'tool_response');
      turn.answered.push(...answers.inside);
      if (answers.rest) shown.push(answers.rest);
    }
  }
  turn.shown = shown.join('\n\n');
  turn.thinking = thinking.join('\n\n');
  turn.said = said.join('\n\n');
  return turn;
}

/**
 * The character's own turns in a prompt, oldest first, each `{key, index,
 * ...readTurn}`.
 *
 * Only those of the conversation it is in, which is the last turn's: a prompt
 * may also carry turns gathered from elsewhere, and those are memories rather
 * than something it is doing. `key` is the same for the same turn in every
 * prompt, so a page can hold turns the prompt has since let go of.
 */
export function turnsOf(prompt) {
  const turns = ((prompt && prompt.pieces) || []).filter((p) => p.kind === 'turn');
  if (!turns.length) return [];
  const own = turns[turns.length - 1].timeline;
  return turns
    .filter((p) => p.timeline === own)
    .sort((a, b) => a.index - b.index)
    .map((p) => ({ key: own + '/' + p.index, index: p.index, ...readTurn(p.text) }));
}
