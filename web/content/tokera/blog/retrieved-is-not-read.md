---
title: "AI: One Card, One Stack — retrieved is not read"
date: 2026-12-26
feature: 1
tint: ok
tags: [inference, architecture, research]
summary: >-
  v3 of One Card, One Stack is published. The memory could already find the
  right file; the model just wouldn't read it properly. The fix is a tree —
  stored branches hung from a live stem — and a way of asking a document whether
  it wants the question. Recall from memory goes from 37.5% to 53.0%, with no
  file opened.
---

A month ago I told you that [version 2 was the final version](/blog/one-card-the-final-paper).
Not a preview, I said. Not "v2, with a v3 to follow".

Version 3 is out today —
[10.5281/zenodo.25646655](https://doi.org/10.5281/zenodo.25646655) — so I'll be
eating that hat now, with a little salt, please.

In my defence, that same post ended by naming the thing that was still broken:
*reading sealed K/V as reliably as the model reads text*. I thought it was a
follow-up. It turned out to be the other half of the problem.

> Retrieved is not read.

## Same exam, better marks

Here's where we left off. **128 questions** about our own codebase, fixed before
the first run, and one rule: no tools. No grep, no opening files. The model
answers from what it remembers.

In November the memory scored **37.5%**. Today it scores **53.0%**.

<figure class="fig">
<svg viewBox="0 0 640 262" role="img" aria-label="Mean recall over 128 questions. The model alone, 1.2 percent. The memory in November, version 2, on a 180B model, 37.5 percent. The memory now, version 3, on a 35B model, 53.0 percent. Reading the source with tools, 99.3 percent.">
  <text class="ttl" x="16" y="20">Recall from memory · 128 questions</text>
  <text class="ttl-sub" x="16" y="38">share of the expected items an answer names</text>
  <path class="grid" d="M317.5 52 V232 M405 52 V232 M492.5 52 V232 M580 52 V232"/>
  <path class="grid base" d="M230 52 V232"/>
  <text class="cat" x="16" y="73">The model alone</text>
  <text class="cat-sub" x="16" y="87">no memory</text>
  <rect class="q1" x="230" y="62" width="4.2" height="22"/>
  <text class="v-them" x="242" y="78">1.2%</text>
  <text class="cat" x="16" y="117">The memory in November</text>
  <text class="cat-sub" x="16" y="131">v2 · a 180B model · 42M tokens</text>
  <rect class="us-soft" x="230" y="106" width="131.3" height="22" rx="3"/>
  <text class="v-us" x="370" y="122">37.5%</text>
  <text class="cat" x="16" y="161">The memory today</text>
  <text class="cat-sub" x="16" y="175">v3 · a 35B model · 48.7M tokens</text>
  <rect class="us" x="230" y="150" width="185.5" height="22" rx="3"/>
  <text class="v-us" x="424" y="166">53.0%</text>
  <text class="cat" x="16" y="205">Reading the source</text>
  <text class="cat-sub" x="16" y="219">tools allowed, for reference</text>
  <rect class="them" x="230" y="194" width="347.6" height="22" rx="3"/>
  <text class="v-them" x="584" y="210">99.3%</text>
  <text class="tick mid" x="230" y="250">0%</text>
  <text class="tick mid" x="317.5" y="250">25%</text>
  <text class="tick mid" x="405" y="250">50%</text>
  <text class="tick mid" x="492.5" y="250">75%</text>
  <text class="tick mid" x="580" y="250">100%</text>
</svg>
<figcaption>About half the answers, in under half the time it takes to go and read
the source: 176 seconds against 357, at the median.</figcaption>
</figure>

Two things about that chart.

The memory got **bigger**. It's now four repositories, 13,974 files, **48.7
million tokens**, on one card. More haystack, and more needles found in it.

And the model got **smaller**. November's exam was sat by a 180B model, and this
one by a 35B, about a fifth of the size. So this isn't a bigger brain
remembering harder. (It does mean two things changed at once, so I'm not going to
hand you all fifteen points as the work of any one idea below.)

Take the memory away and the same model scores 1.6%. The memory is worth **51.4
points**. It's nearly everything the model knows here.

## The file was right there

So what was broken?

In November the retrieval was already good. The memory put the right file in
front of the model again and again, and the model would look straight past it.
Of the things an answer needed that were sitting in a stored file, it named
**69.9%**. Handed the *same files* as plain text, **96.0%**.

Same words. Same model. Same question. The text it read. The stored version it
sort of... skimmed.

Watching it fail was stranger still. It would find a function, quote it
correctly, and then credit it to the file next door.

<figure class="fig">
<svg viewBox="0 0 640 250" role="img" aria-label="Three files stored side by side, each sealed alone. The question asks which file defines a function. The function is in file B, but the model credits it to file C.">
  <text class="ttl" x="16" y="20">What it looked like</text>
  <text class="ttl-sub" x="16" y="38">three files, each stored on its own, laid side by side</text>
  <rect class="box" x="16" y="62" width="184" height="92" rx="8"/>
  <text class="t-lbl mid" x="108" y="86">File A</text>
  <text class="t-mono mid" x="108" y="108">never saw B or C</text>
  <rect class="box weights" x="228" y="62" width="184" height="92" rx="8"/>
  <text class="t-lbl mid" x="320" y="86">File B</text>
  <text class="t-mono mid" x="320" y="108">never saw A or C</text>
  <text class="t-flat mid" x="320" y="136">fn the_answer( … )</text>
  <rect class="box" x="440" y="62" width="184" height="92" rx="8" style="stroke:var(--crit)"/>
  <text class="t-lbl mid" x="532" y="86">File C</text>
  <text class="t-mono mid" x="532" y="108">never saw A or B</text>
  <path class="c-rise" d="M320 146 C 330 196, 500 200, 530 162"/>
  <path d="M524 170 L532 157 L538 171 Z" style="fill:var(--crit)"/>
  <text class="t-rise mid" x="428" y="208">“it's in File C”</text>
  <text class="t-dim" x="16" y="236">the function is found, the name is right, and the address is wrong</text>
</svg>
<figcaption>It found the right page and then misremembered which book it was in.
You've done that. So have I.</figcaption>
</figure>

We tested it properly. Put a file on its own with the question and the model read
it every time. Put three or more others beside it, and it named the right file in
**1 case of 9**. Let the model process that same prompt fresh, from the text, and
it got **8 of 9**.

Precision? No. It failed just as badly at 8 bits. A damaged cache? Nothing stored
was wrong.

But nothing stored had ever been computed *in the presence of anything beside
it*. That was the whole fault. Each file was sealed alone, in its own quiet room,
and then we sat them all round one table and were surprised that nobody knew
anyone's name.

## So give them something to hold on to

The obvious fix is to recompute. Lay out the files, run the model over them again
so that everything sees everything, and the confusion goes away.

It works. It also means re-reading the content on every question, at which point
you don't have a memory any more. You have a very expensive filing cabinet.
Recomputing just the first part of each section cost **eleven seconds** before the
first word.

Now here's the bit that made me sit up. What the repair needed wasn't the
*content*. It was the **run** — one continuous pass that touched every file in
turn. And if all you need is the run, it can be short.

So each piece of a file gets a **header**, a short paragraph the model writes
when it first reads the piece: what this is, what it's for, what sets it apart
from its neighbours. The piece is sealed *behind* that header. And when a question
pulls a set of pieces into view, we recompute the headers. Only the headers. In
one run.

<figure class="fig">
<svg viewBox="0 0 640 452" role="img" aria-label="The attention tree. A live stem runs upward from the prompt to the question. Three knots sit on it, each a header computed live. From each knot hangs a branch: a stored section of a file, sealed at ingest and never recomputed.">
  <text class="ttl" x="16" y="20">The attention tree</text>
  <text class="ttl-sub" x="16" y="38">one live stem · stored branches · a knot where they join</text>
  <path d="M320 330 C 372 326, 384 312, 424 308" style="fill:none;stroke:var(--info);stroke-width:5;stroke-linecap:round;opacity:.8"/>
  <path d="M320 244 C 268 240, 256 226, 216 222" style="fill:none;stroke:var(--info);stroke-width:5;stroke-linecap:round;opacity:.8"/>
  <path d="M320 158 C 372 154, 384 140, 424 136" style="fill:none;stroke:var(--info);stroke-width:5;stroke-linecap:round;opacity:.8"/>
  <path class="line-us" d="M320 404 C 314 352, 326 296, 320 244 C 314 196, 326 140, 320 92" style="stroke-width:8"/>
  <rect class="box" x="250" y="402" width="140" height="34" rx="8"/>
  <text class="t-lbl mid" x="320" y="424">the prompt</text>
  <rect class="box" x="250" y="58" width="140" height="34" rx="8" style="stroke:var(--warn)"/>
  <text class="t-lbl mid" x="320" y="80">the question</text>
  <circle class="dot-us" cx="320" cy="330" r="12"/>
  <circle class="dot-us" cx="320" cy="244" r="12"/>
  <circle class="dot-us" cx="320" cy="158" r="12"/>
  <text class="t-flat" x="296" y="327" text-anchor="end">knot A</text>
  <text class="t-dim" x="296" y="341" text-anchor="end">its header, computed live</text>
  <text class="t-flat" x="344" y="241">knot B</text>
  <text class="t-dim" x="344" y="255">its header, computed live</text>
  <text class="t-flat" x="296" y="155" text-anchor="end">knot C</text>
  <text class="t-dim" x="296" y="169" text-anchor="end">its header, computed live</text>
  <rect class="box" x="424" y="282" width="200" height="52" rx="10" style="stroke:var(--info)"/>
  <text class="t-lbl mid" x="524" y="304">Branch A</text>
  <text class="t-mono mid" x="524" y="321">stored once, never recomputed</text>
  <rect class="box" x="16" y="196" width="200" height="52" rx="10" style="stroke:var(--info)"/>
  <text class="t-lbl mid" x="116" y="218">Branch B</text>
  <text class="t-mono mid" x="116" y="235">stored once, never recomputed</text>
  <rect class="box" x="424" y="110" width="200" height="52" rx="10" style="stroke:var(--info)"/>
  <text class="t-lbl mid" x="524" y="132">Branch C</text>
  <text class="t-mono mid" x="524" y="149">stored once, never recomputed</text>
  <text class="t-dim" x="420" y="410">the stem grows upward, so what</text>
  <text class="t-dim" x="420" y="424">enters next goes nearest the question</text>
</svg>
<figcaption>The branches never see each other. They don't need to. Their knots
have all been introduced.</figcaption>
</figure>

It's a tree. The live run is the **stem**, every stored piece is a **branch**, and
the header is the **knot** where the two join: the last thing the stem computes,
and the first thing that branch was sealed behind.

> Store the bodies. Compute the headers.

It trains nothing. It costs about 200 tokens a branch, however long the branch is
and however deep the memory goes, and the wait before the first word went from 4.1
seconds to 4.9.

## The knot rule

Then we tried to break it, and the way it broke is my favourite result in the
paper.

If the headers are doing the work, you shouldn't need to seal anything behind
them. Just take what's already stored, compute a header live above it, done. Much
simpler. No rebuilding the memory.

It does **nothing**.

<figure class="fig">
<svg viewBox="0 0 640 300" role="img" aria-label="Share of answer files a reply names. As stored, 41 percent. Header sealed with the body, 52 percent. Header sealed with the body and also computed live, 64 percent. In a separate set of 22 cases, a header computed live above a body sealed without it scores 36 percent against 38 percent with no header.">
  <text class="ttl" x="16" y="20">A knot has to be tied at both ends</text>
  <text class="ttl-sub" x="16" y="38">share of the answer files a reply names · questions the memory had failed</text>
  <path class="grid" d="M370 52 V270 M460 52 V270 M550 52 V270"/>
  <path class="grid base" d="M280 52 V270"/>
  <text class="cat" x="16" y="75">As stored</text>
  <text class="cat-sub" x="16" y="89">no header · 26 cases</text>
  <rect class="q1" x="280" y="62" width="147.6" height="22" rx="3"/>
  <text class="v-them" x="436" y="78">41%</text>
  <text class="cat" x="16" y="119">Sealed behind a header</text>
  <text class="cat-sub" x="16" y="133">same 26 cases</text>
  <rect class="us-soft" x="280" y="106" width="187.2" height="22" rx="3"/>
  <text class="v-us" x="476" y="122">52%</text>
  <text class="cat" x="16" y="163">Sealed behind it, and live</text>
  <text class="cat-sub" x="16" y="177">same 26 cases</text>
  <rect class="us" x="280" y="150" width="230.4" height="22" rx="3"/>
  <text class="v-us" x="519" y="166">64%</text>
  <path class="ax thin" d="M16 192 H624"/>
  <text class="cat" x="16" y="213">As stored</text>
  <text class="cat-sub" x="16" y="227">another 22 cases</text>
  <rect class="q1" x="280" y="200" width="136.8" height="22" rx="3"/>
  <text class="v-them" x="425" y="216">38%</text>
  <text class="cat" x="16" y="250">Live only, never sealed</text>
  <text class="cat-sub" x="16" y="264">same 22 cases</text>
  <rect x="280" y="237" width="129.6" height="22" rx="3" style="fill:var(--crit);opacity:.75"/>
  <text class="v-them" x="418" y="253">36%</text>
  <text class="tick mid" x="280" y="288">0%</text>
  <text class="tick mid" x="370" y="288">25%</text>
  <text class="tick mid" x="460" y="288">50%</text>
  <text class="tick mid" x="550" y="288">75%</text>
</svg>
<figcaption>The bottom bar is the shortcut. Same header, same live run, and the
branch has no idea what it's supposed to be attached to.</figcaption>
</figure>

A header read live only anchors a branch that was *sealed behind it*. The stem can
offer a hand, but the branch has to have grown up holding one. We call it the
**knot rule**, and you'd never guess it from the architecture diagram.

The gain lands exactly where reading was worst. With the answer's files farthest
from the question, the stored pieces read at **33%** and the tree at **75%**. Right
beside the question there was barely anything to fix, 50% against 53%. And when the
header is a proper paragraph that says what a piece calls and what calls it,
rather than a label, replies name **69%** of the files against 38%.

<div class="key">
<h4>Read those numbers for what they are</h4>
<p>They come from 26 cases and 14, a handful of questions laid out two ways each,
and they were picked <em>because</em> the memory had failed them. They tell you the
mechanism is real. The 128-question exam is the number to hold me to, and that's
the 53.0%.</p>
<p>People have worked near this before: recomputing part of each chunk, training
the model to read stitched-together blocks, training special link tokens. To our
knowledge nobody has put these pieces together: a header written for its own
section, sealed with it, and read live among the others.</p>
</div>

## Ask the document

That's the reading. Now the finding, because the retrieval was rebuilt too, and
there's an idea in it I'm very fond of.

Attention is a question and an answer. The question's **Q** asks *what matters to
me?*, and every token of content holds up its **K** and says *this is what I am*.
So if you want attention to choose your files, you need the keys. All of them, for
everything you're considering. Over a pool of 300 files that's **3.4 million keys a
question**, read off a disk.

That's hopeless. You'd be loading the memory to find out which memory to load.

So turn it around. **Let the document ask the question.**

<figure class="fig">
<svg viewBox="0 0 640 338" role="img" aria-label="Two ways to judge a file by attention. The usual way, the question asks, and needs the stored keys of every file considered, 3.4 million a question, read from disk. In reverse, the document asks, using a 256-byte signature per token already kept, against the question's own keys, which are already on the card.">
  <text class="ttl" x="16" y="20">Attention, both ways round</text>
  <text class="ttl-sub" x="16" y="38">judging 300 files against one question</text>
  <text class="t-lbl mid" x="160" y="70">The question asks</text>
  <rect class="box" x="90" y="82" width="140" height="38" rx="8"/>
  <text class="t-mono mid" x="160" y="105">the question's Q</text>
  <path d="M160 120 V146 M154 140 L160 148 L166 140" style="fill:none;stroke:var(--crit);stroke-width:2"/>
  <rect x="36" y="152" width="248" height="106" rx="8" style="fill:var(--crit);opacity:.1"/>
  <rect x="36" y="152" width="248" height="106" rx="8" style="fill:none;stroke:var(--crit)"/>
  <path d="M52 170 H268 M52 184 H268 M52 198 H268 M52 212 H268 M52 226 H268 M52 240 H268" style="stroke:var(--crit);stroke-width:8;opacity:.45"/>
  <text class="t-rise mid" x="160" y="280">3.4 million stored keys</text>
  <text class="t-dim mid" x="160" y="296">read from disk, before you know</text>
  <text class="t-dim mid" x="160" y="310">which file you wanted</text>
  <path class="ax thin" d="M320 58 V320"/>
  <text class="t-lbl mid" x="480" y="70">The document asks</text>
  <rect class="box weights" x="410" y="82" width="140" height="38" rx="8"/>
  <text class="t-mono mid" x="480" y="105">the question's K</text>
  <path d="M480 148 V124 M474 132 L480 123 L486 132" style="fill:none;stroke:var(--post, var(--accent));stroke-width:2"/>
  <rect class="box weights" x="356" y="152" width="248" height="106" rx="8"/>
  <path d="M372 170 H588 M372 184 H588 M372 198 H588 M372 212 H588 M372 226 H588 M372 240 H588" style="stroke:var(--post, var(--accent));stroke-width:3;stroke-dasharray:3 5;opacity:.8"/>
  <text class="t-flat mid" x="480" y="280">signatures, 256 bytes a token</text>
  <text class="t-dim mid" x="480" y="296">the document's own Q, kept since</text>
  <text class="t-dim mid" x="480" y="310">the day it was read</text>
</svg>
<figcaption>On the right, no stored K/V is read at all. The files stay cold and
still get judged by attention.</figcaption>
</figure>

When the model first read each file it formed a query at every token, and we kept
a 256-byte signature of each one. That's what the document was *asking* as it was
being read. The question's own keys are sitting on the card already, because the
model has just processed the question.

So we run the attention backwards. Every shortlisted document gets to look at the
question and say how badly it wants to read it. A genuine attention hit, **without
touching a byte of the document's K/V**.

I'll be straight about its limits. It's a poor *ranker*: on sixteen test questions
it put the right file first 8 times, where the normal direction managed 14. But
it's a very good bouncer. It turns about half the list away at the door,
and the expensive attention only ever meets who's left.

## You can see it lock

The bouncer needs a shortlist, and the shortlist is the prettiest thing in the
project.

Put the question's tokens down the side, a document's tokens along the top, and
light up every pair that agrees. Red, green and blue are three different layers of
the model. White is all three at once.

<figure class="shot banner">
<img src="/img/papers/phase_lock_colour.png" alt="Four hit maps in colour, two by two. Three are coloured noise; the bottom right one holds a clear white diagonal stroke" width="984" height="516" loading="lazy">
<figcaption>One question, four files. Each gets two strips: every agreement, and
under it only the runs that hold their order. Three files were picked at random.
The one at the bottom right is the answer.</figcaption>
</figure>

See the white stroke, bottom right? That's the question's words meeting the
document's words, in the same order, with three layers of the model agreeing on
every step. Coincidence makes speckle. A real match makes a **line**.

So we go looking for lines. We call that a **phase lock**, and with it the whole
search becomes three steps on the card:

<figure class="fig">
<svg viewBox="0 0 640 246" role="img" aria-label="Three phases narrow the memory. The whole memory is 13,974 files. Phase locks keep each question's 50 best. Reverse attention cuts those to about 25. Forward attention orders their sections into the working set.">
  <text class="ttl" x="16" y="20">Lock, cut, order</text>
  <text class="ttl-sub" x="16" y="38">what's still standing after each phase, for one question</text>
  <path d="M16 62 L176 62 L176 182 L16 182 Z" style="fill:var(--ink-ghost);opacity:.22"/>
  <path d="M176 62 L336 92 L336 152 L176 182 Z" class="b2"/>
  <path d="M336 92 L496 107 L496 137 L336 152 Z" class="b1"/>
  <path d="M496 107 L624 113 L624 131 L496 137 Z" class="b0"/>
  <text class="hero-n mid" x="96" y="128" style="fill:var(--ink);font-size:26px">13,974</text>
  <text class="t-dim mid" x="96" y="146">files</text>
  <text class="hero-n mid" x="256" y="128" style="fill:var(--ink);font-size:26px">50</text>
  <text class="hero-n mid" x="416" y="131" style="fill:var(--ink);font-size:24px">~25</text>
  <text class="t-lbl mid" x="96" y="206">the memory</text>
  <text class="t-dim mid" x="96" y="222">48.7M tokens</text>
  <text class="t-lbl mid" x="256" y="206">1 · lock</text>
  <text class="t-dim mid" x="256" y="222">ordered runs of agreement</text>
  <text class="t-lbl mid" x="416" y="206">2 · cut</text>
  <text class="t-dim mid" x="416" y="222">the document asks</text>
  <text class="t-lbl mid" x="560" y="206">3 · order</text>
  <text class="t-dim mid" x="560" y="222">the question asks</text>
</svg>
<figcaption>Each phase is a kernel on the GPU, and only the last one needs any
stored keys. By then there are about twenty-five files left to fetch them
for.</figcaption>
</figure>

No embedding model. No vector database. The model's own attention, asked in
three different ways, plus one very old trick: if the question and a file share
a rare word, exactly, that counts for extra.

## It keeps looking while it thinks

November's big claim was that a model remembers better if you let it look again
as it reasons. That still happens, and you can watch it.

<figure class="fig">
<svg viewBox="0 0 640 276" role="img" aria-label="Share of answers with an answer file in view, by token decoded. Every arm opens at 61.7 percent. Re-selecting while it reasons climbs past 80 percent within the first thousand tokens. Held still while it thinks rises only slowly. Retrieved once stays at 61.7 percent.">
  <text class="ttl" x="16" y="20">The reasoning fetches the file</text>
  <text class="ttl-sub" x="16" y="38">share of answers with an answer file in view, by token decoded</text>
  <path class="grid" d="M60 187.5 H530"/>
  <text class="tick" x="52" y="191.5" text-anchor="end">60%</text>
  <path class="grid" d="M60 145.0 H530"/>
  <text class="tick" x="52" y="149.0" text-anchor="end">70%</text>
  <path class="grid" d="M60 102.5 H530"/>
  <text class="tick" x="52" y="106.5" text-anchor="end">80%</text>
  <path class="grid" d="M60 60.0 H530"/>
  <text class="tick" x="52" y="64.0" text-anchor="end">90%</text>
  <path class="grid base" d="M60 230 H530"/>
  <text class="tick" x="52" y="234" text-anchor="end">50%</text>
  <path class="line-them dash" d="M60.0 180.2 L67.3 180.2 L74.7 180.2 L82.0 180.2 L89.4 180.2 L96.7 180.2 L104.1 180.2 L111.4 180.2 L118.8 180.2 L126.1 180.2 L133.4 180.2 L140.8 180.2 L148.1 180.2 L155.5 180.2 L162.8 180.2 L170.2 180.2 L177.5 180.2 L184.8 180.2 L192.2 180.2 L199.5 180.2 L206.9 180.2 L214.2 180.2 L221.6 180.2 L228.9 180.2 L236.2 180.2 L243.6 180.2 L250.9 180.2 L258.3 180.2 L265.6 180.2 L273.0 180.2 L280.3 180.2 L287.7 180.2 L295.0 180.2 L302.3 180.2 L309.7 180.2 L317.0 180.2 L324.4 180.2 L331.7 180.2 L339.1 180.2 L346.4 180.2 L353.8 180.2 L361.1 180.2 L368.4 180.2 L375.8 180.2 L383.1 180.2 L390.5 180.2 L397.8 180.2 L405.2 180.2 L412.5 180.2 L419.8 180.2 L427.2 180.2 L434.5 180.2 L441.9 180.2 L449.2 180.2 L456.6 180.2 L463.9 180.2 L471.2 180.2 L478.6 180.2 L485.9 180.2 L493.3 180.2 L500.6 180.2 L508.0 180.2 L515.3 180.2 L522.7 180.2 L530.0 180.2"/>
  <path class="line-them" d="M60.0 180.2 L67.3 180.2 L74.7 180.2 L82.0 180.2 L89.4 180.2 L96.7 180.2 L104.1 180.2 L111.4 176.9 L118.8 176.9 L126.1 176.9 L133.4 176.9 L140.8 170.2 L148.1 170.2 L155.5 163.6 L162.8 163.6 L170.2 163.6 L177.5 163.6 L184.8 163.6 L192.2 163.6 L199.5 163.6 L206.9 163.6 L214.2 163.6 L221.6 163.6 L228.9 163.6 L236.2 160.3 L243.6 160.3 L250.9 157.0 L258.3 157.0 L265.6 157.0 L273.0 153.6 L280.3 150.3 L287.7 150.3 L295.0 147.0 L302.3 147.0 L309.7 147.0 L317.0 147.0 L324.4 147.0 L331.7 147.0 L339.1 147.0 L346.4 147.0 L353.8 147.0 L361.1 147.0 L368.4 147.0 L375.8 147.0 L383.1 147.0 L390.5 147.0 L397.8 147.0 L405.2 147.0 L412.5 147.0 L419.8 147.0 L427.2 143.7 L434.5 143.7 L441.9 143.7 L449.2 143.7 L456.6 143.7 L463.9 143.7 L471.2 143.7 L478.6 143.7 L485.9 143.7 L493.3 143.7 L500.6 143.7 L508.0 143.7 L515.3 143.7 L522.7 140.4 L530.0 140.4"/>
  <path class="line-us" d="M60.0 180.2 L67.3 180.2 L74.7 166.9 L82.0 143.7 L89.4 132.6 L96.7 128.2 L104.1 121.5 L111.4 110.5 L118.8 108.3 L126.1 106.0 L133.4 106.0 L140.8 104.9 L148.1 99.4 L155.5 95.0 L162.8 93.9 L170.2 93.9 L177.5 93.9 L184.8 93.9 L192.2 93.9 L199.5 91.7 L206.9 90.5 L214.2 89.4 L221.6 89.4 L228.9 89.4 L236.2 87.2 L243.6 87.2 L250.9 87.2 L258.3 85.0 L265.6 83.9 L273.0 83.9 L280.3 83.9 L287.7 83.9 L295.0 83.9 L302.3 83.9 L309.7 83.9 L317.0 83.9 L324.4 83.9 L331.7 82.8 L339.1 81.7 L346.4 81.7 L353.8 81.7 L361.1 81.7 L368.4 81.7 L375.8 81.7 L383.1 81.7 L390.5 81.7 L397.8 81.7 L405.2 80.6 L412.5 80.6 L419.8 80.6 L427.2 80.6 L434.5 81.7 L441.9 81.7 L449.2 81.7 L456.6 81.7 L463.9 81.7 L471.2 81.7 L478.6 81.7 L485.9 81.7 L493.3 81.7 L500.6 81.7 L508.0 81.7 L515.3 81.7 L522.7 81.7 L530.0 81.7"/>
  <text class="v-us" x="538" y="85.7">looks again</text>
  <text class="t-them" x="538" y="144.4">held still</text>
  <text class="t-them" x="538" y="184.2">looked once</text>
  <text class="tick mid" x="60.0" y="248">0</text>
  <text class="tick mid" x="177.5" y="248">1,024</text>
  <text class="tick mid" x="295.0" y="248">2,048</text>
  <text class="tick mid" x="412.5" y="248">3,072</text>
  <text class="tick mid" x="530.0" y="248">4,096</text>
  <text class="t-dim mid" x="295" y="268">tokens decoded, thinking included</text>
</svg>
<figcaption>Let it look again and the thinking goes and fetches the file. Held still
while it thinks, the memory only starts catching up once the answer is under
way.</figcaption>
</figure>

The question by itself puts an answer's file in view **61.7%** of the time. By the
time the model starts answering, its own reasoning has raised that to **83.1%**.
When the file is there, recall is 62.9%. When it isn't, 16.2%.

<div class="key">
<h4>Two things I'd want to know if I were you</h4>
<p><b>Re-selecting is worth less than it was.</b> On this model it adds 4.7 points
(0.5 to 9.1), and after correcting for the number of comparisons that isn't
settled. November measured 5.3 and it was. The likeliest reason is a nice one: the
opening now finds most of the files by itself, so there's less left to fetch.</p>
<p><b>Plain text search is level with it.</b> Hand the model the best files from a
BM25 search, as text, and it scores 51.7%. They're good at different things, mind.
Text search does better when the question names an identifier; the memory did better
on the architectural questions, 65.1% against 54.2%, where there's no word to
search for. Which rather suggests what to try next.</p>
</div>

## What got moved

Step back and look at what the bottleneck is now.

An answer's file is in view for 83% of questions, and recall is 53%. **Finding is
no longer the problem. Reading is.** In August I'd have called that a good
problem to have, and it is. It's also thirty points sitting in a gap with my name
on them.

The [theorem](/blog/one-card-the-final-paper) hasn't moved an inch: what a step
reads stays bounded however deep the memory goes. The laptop still runs a 180B
model. What changed is that the memory used to be a pile of excellent notes that
had never met each other, and now it's a tree.

I keep coming back to how small the fix was. We didn't train anything, and we
didn't make the notes any better. We wrote a few lines at the top of each one
and read those lines out loud, together, before asking.

Everything is out, as before: the engine, the questions, the ground truth and
every scored answer are [on GitHub](https://github.com/john-sharratt/candle), and
critical review is welcome.

And no, I'm not going to tell you this one's the final version. I've learned that
much.

[Read the paper →](/papers/one-card-v3)
