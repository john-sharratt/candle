---
title: "AI: you can see the answer in the signatures"
date: 2026-12-02
draft: true
tint: violet
tags: [provenance, retrieval, attention]
summary: >-
  Every token the model reads leaves a 256-byte signature of what it was asking
  at that moment. Put a question's signatures beside the right document's and a
  white diagonal appears — three layers of the model agreeing, token after
  token, in order. Written down as arithmetic, the picture first seemed to pick
  the right document every time. It didn't: we'd counted it wrong. What it does
  do, paired with a second pass, is cut 391 documents to about seven without
  losing the answer.
---

Our engine never forgets what it has read. Every file, every turn, every
document it has ever been shown stays in the substrate, and the job at the
start of every answer is to pull the right few things back into view.

That's retrieval, and the usual way to do it is embeddings: squash a document
into one vector, squash the question into another, compare. We don't do that.
We keep a little of what the model *itself* was doing as it read every single
token, and compare that.

This post is about the moment we stopped reading numbers about that comparison
and looked at a picture of it instead.

## What gets kept

At three layers of the model — layers 15, 43 and 47 — we take the **query
vector** the model formed for each token. The query is what attention uses to
ask "what earlier text matters to me right now?". It's the model's own
question, at that position.

We keep it small: **256 bytes per token**. The sign of every dimension, one
extra bit per group of dimensions saying "this part is large", and a handful of
scales. That's the *signature*. Every token of every document we hold has one,
and they all sit on the GPU, ready to be compared.

When a question arrives, it gets signatures too, the same way. Now we can ask a
very direct thing: **for each token of the question, and each token of a
document, how much were they asking the same thing?**

## A map of one question against one document

Put the question's tokens down the side and the document's along the top, and
colour each cell by how strongly that pair agrees. You get a map.

We colour by layer: **red is layer 15, green layer 43, blue layer 47**. Where
all three agree at once, the pixel goes white.

Underneath each map we run one simple filter. It looks along each 45° diagonal
for seven cells in a row and subtracts the same seven cells read along the
other diagonal. Stripes, blobs and plain noise cancel out. The only thing that
survives is an **ordered run**: question tokens 1, 2, 3, 4… agreeing with
document tokens *n*, *n*+1, *n*+2, *n*+3… in order. We call that a *phase lock*.

## Sixteen documents, one right answer

Here's a question:

> *What do Flash-Next and Qwen3.6-35B-A3B share in how they take pictures, and
> what is the one difference between them there?*

Below it is checked against sixteen documents from our knowledge base. One is
the document that actually answers it (framed in magenta). The other fifteen
were picked at random. Every tile shows 160 tokens of its document around the
spot where that document locks hardest, the raw map on top and the filtered
locks underneath, and all sixteen share one colour scale, so nothing gets to look
bright just because it was scaled on its own.

<img src="/img/blog/qq/e14_grid.png" alt="A 4 by 4 grid of hit maps; the framed tile holds a long white diagonal stroke" width="1040" loading="lazy">

Look at the framed tile. A single white stroke, sloping down to the right,
twenty tokens long. Decode the tokens under it and it lands on the document's
table header:

> `| | Flash-Next | Qwen3.6-35B-A3B |`

The two models the question names, in the order it names them.

Three more questions, each against its own answer and fifteen strangers. The
answer sits somewhere different each time.

> *What became of the fixed block of about 1,280 MiB reserved at the left end of
> the GPU reservation, and why was a fixed size the wrong shape for it?*

<img src="/img/blog/qq/e05_grid.png" alt="Hit maps for a question about a fixed GPU memory block; the framed answer holds a diagonal stroke" width="1040" loading="lazy">

It locks on: *"…properties made a fixed block **the wrong shape**"*.

> *When several prompts wait to be processed in one group, how is the budget
> divided between them, and why is background file ingestion divided
> differently from chat?*

<img src="/img/blog/qq/e11_grid.png" alt="Hit maps for a question about dividing a prefill budget; the framed answer holds a diagonal stroke" width="1040" loading="lazy">

It locks on: *"…**why background ingest is divided differently from** dialogue"*.

> *From claude.ai, how can one word on a page of an app be changed without
> starting a whole task, and what happens to every such change?*

<img src="/img/blog/qq/e13_grid.png" alt="Hit maps for a question about one-word edits; the framed answer holds a diagonal stroke" width="1040" loading="lazy">

## What every one of them shows

<div class="key">
<h4>The answer is a white diagonal</h4>
<p>All three layers lock together, on the same tokens, in the same order. The
random documents give you coloured noise; the right one gives you a line.</p>
</div>

Four things hold in all four pictures.

**The lock is white.** White means red, green and blue at once: layers 15, 43
and 47 all agreeing, on the same diagonal, at the same place. The texture in the
random tiles is single colours, or pairs. A stroke all three layers share is the
mark of the hit.

**It runs at 45°.** Consecutive question tokens meet consecutive document tokens
in order. That's the question's phrasing lining up with the document's own. The
model isn't matching a bag of words; it's matching a *sentence*, and you can see
the sentence as a line.

**It cuts through a bright patch.** In the raw map above each answer's stroke
there's a lit block: a stretch of the document that lots of the question agrees
with. The line runs straight through it. A broad hot region, plus an ordered
line through the middle of it.

**And the colours tell you which layer does what.** This is the one that
surprised us.

The background of every tile, right or wrong, is **green and blue**. Layers 43
and 47 agree with nearly everything: broad stripes, big blocks, the whole of the
top few rows. They know what *kind* of text this is, and so does every other
document of the same kind.

**Red is rare.** Layer 15 is mostly dark in the random tiles: a few lone specks.
But at each answer's lock it lights up together with the other two, and that's
what turns the stroke white. The right answer's patch even leans warm, pink and
magenta where red joins blue, while the wrong ones stay cool.

So the late layers say *"this is the same sort of thing"*, and layer 15 says
*"this is the place"*. That matches what we'd measured earlier without any
pictures, that the middle of the network carries the answer and the top layers
mostly carry the topic. It's why layer 15 went into the signature at all. Seeing
it in colour, though, is something else.

We'd be lying if we said the pictures were spotless. In the first grid one
random document carries a short white stroke of its own: it shares a phrase with
the question without being about the same thing. The right answer's stroke is
the longest and the brightest in all four grids. It isn't the only one.

## Turning the pictures into a score

Each of those four observations translates into one step of arithmetic. Here's
the whole score.

**The readings.** A signature can be turned back into an approximate query
vector: the sign of each dimension, doubled where the "large" bit is set, times
its head's scale. Call the rebuilt vector of document token $t$ at layer
$\ell$ $\hat s_\ell(t)$, and of question token $i$ $\hat q_\ell(i)$. One cell of
the map is their dot product:

$$x_\ell(t,i) = \hat s_\ell(t) \cdot \hat q_\ell(i)$$

Both sides are signatures. Nothing else is read.

**Mute the tokens that agree with everything.** Those bright top rows are the
chat framing; they light up against every document. So each question token is
measured against its own habits: its mean $\mu_\ell(i)$ and spread
$\sigma_\ell(i)$ over every token of every document.

$$z_\ell(t,i) = \frac{x_\ell(t,i) - \mu_\ell(i)}{\sigma_\ell(i)}$$

A $z$ of 2 means "two standard deviations more agreement than this question
token usually finds". The framing rows fall to around zero.

**Keep only what runs at 45°.** The filter from earlier: seven cells down the
diagonal, minus the same seven read along the other diagonal, floored at zero.

$$f_\ell(t,i) = \max\left(0,\, \frac{1}{7}\sum_{k=-3}^{3} z_\ell(t+k,\, i+k) - \frac{1}{7}\sum_{k=-3}^{3} z_\ell(t-k,\, i+k)\right)$$

A blob or a stripe reads the same both ways and cancels. A phrase in order
doesn't.

**White means all three layers: take the weakest.**

$$w(t,i) = \min\left(f_{15}(t,i),\, f_{43}(t,i),\, f_{47}(t,i)\right)$$

A stroke only counts where layers 15, 43 *and* 47 all hold it. The green-blue
ground of layers 43 and 47 can't carry a score on its own any more; layer 15 has
to agree, in the same spot.

**Score the longest unbroken stroke.** Walk each diagonal. A run is consecutive
cells that all clear a threshold $\theta$; its score is their sum.

$$R = \max_{\text{runs}} \sum_{k=0}^{L-1} w(t_0+k,\, i_0+k), \quad w \geq \theta \text{ on every cell of the run}$$

We use $\theta = 2$. A document's score is its best section's $R$, and the
highest-scoring document wins.

(We also tried lifting $R$ by how bright the patch under it was, observation
three. It changed no ranking, so it's left out.)

## We counted it wrong

We ran it on sixteen questions, each about one document, none using that
document's title words. Every question was scored against every section of the
390 files a depth-two ingest of our repositories holds: 2.8 million tokens.

The first tally said the right file came first on all sixteen, beating the
model's own attention. It didn't.

The ranking counted a document's place as one plus the number of documents
that scored *strictly higher*. On most questions, no document anywhere cleared
the $\theta = 2$ bar at all. Every one of the 390 scored exactly zero, nothing
scored strictly higher than the answer, and so the answer "came first", tied
with 389 others. Thirteen of the sixteen were ties like that.

We found it the next day, building the same score into the GPU path and
checking it against the CPU line by line. The GPU and the CPU agreed to the
last bit. They agreed on three hits, not sixteen.

Honestly counted, a question with no lock anywhere has no rank:

| How the document is chosen | Right file first |
|---|---|
| Attention (Q·K): the model's full queries against every stored key | 14 of 16 |
| Attention (Q·K): 256-byte signatures against every stored key | 13 of 16 |
| Phase lock, weakest layer, $\theta = 2$ | **3 of 16** |
| Phase lock, the best of the 45 settings we tried | about 10 of 16 |

So the stroke is real, and when it clears the bar it's right: all three of those
were correct. But on its own, at a bar high enough to keep the noise out, it
rarely clears it. The pictures made it look bright because each tile was
stretched against its own contrast. Against the spread of every token in the
knowledge base, most answers' strokes are faint.

## Two passes

A faint signal that's usually *near* the top is a good first pass, though. So
we split the job.

**Pass one: the stroke shortlists.** Loosen the score (sum the three layers
instead of taking the weakest, and drop the bar to $\theta = 1$) and keep each
question's 50 best documents out of 391. The answer makes that list on 14 of 16
questions.

**Pass two: the content asks back.** Within those 50, turn attention around.
Every stored signature of a shortlisted document becomes a query, and the
question's own keys are the keys: *how strongly does this document want to read
this question?* Average that over every question token, at a soft temperature,
on all three layers. Then cut: keep a document only if it scores at least one
standard deviation above the rest of its shortlist.

| Cut (standard deviations above the shortlist) | Documents kept per question | Answers kept |
|---|---|---|
| none | 50 | 14 of 16 |
| 0.5 | 15.6 | 14 of 16 |
| **1.0** | **7.0** | **14 of 16** |
| 1.5 | 2.4 | 10 of 16 |
| 2.0 | 0.4 | 4 of 16 |

**At a cut of 1.0, the two passes take 391 documents down to about seven per
question and keep every answer the first pass found.** One right document in
seven, from one in 391. Tighter than that and answers start falling out fast.

The second pass isn't much of a *ranker*: it puts the answer first on 8 of 16,
barely better than the stroke's 7. Its value is the cut.

## What it doesn't show yet

These are sixteen easy questions about prose documents, and we chose both
passes' settings on those same sixteen. The numbers are optimistic.

The full knowledge base is about 14,000 files, not 391, and a top-50 shortlist
is a much tighter cut there. The first pass lost its two answers at 95th and
60th; at full scale it will lose more unless the shortlist grows with the pool.

And seven documents is still more than a projection can hold for most
questions. The third pass is forward attention, the question asking the
content, over just those seven, to fit what's left within the budget. That's
the next run.

The arithmetic stays cheap on the GPU: the stroke is one int8 matrix multiply
per layer, with the filter and the run a few register operations per cell in
the same pass, and the second pass is the same multiply with the question's
keys in place of its queries.

What's still worth saying is how *visible* this is. A retrieval decision you
can look at, point to and decode: here is the sentence, here is where the model
recognised it. It just turned out that seeing it in a picture and finding it
against everything else aren't the same thing.
