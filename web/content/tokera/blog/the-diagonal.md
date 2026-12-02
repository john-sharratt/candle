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
  token, in order. Here is what that looks like, and what the colours say.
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

## Does it hold up beyond pretty pictures?

We tried it on sixteen questions, each about one document, none using that
document's title words, against all 390 files a depth-two ingest of our
repositories holds — 2.8 million tokens.

Read through real attention, the question's queries against every stored key in
the whole knowledge base, the right file comes first for **14 of 16** and lands
in the top five for **all 16**. Swap the question's full queries for its
256-byte signatures and it's still first for **13 of 16**. The signature keeps
almost everything that matters.

In the pictures themselves, the right answer's strongest lock is 1.4 to 2 times
stronger than the strongest of its fifteen random neighbours, in every one of
the four.

We'd be lying if we said the pictures were spotless. In the first grid one
random document carries a short white stroke of its own: it shares a phrase with
the question without being about the same thing. The right answer's stroke is
the longest and the brightest in all four grids. It isn't the only one. Sixteen
questions is a start, not a verdict, and the questions were chosen to have one
clear answer.

## What we do with it next

The pictures turned into a to-do list:

- Score a lock by its **weakest** layer instead of the sum, so only strokes all
  three layers share count.
- Weight layer 15 up, or require a stroke to hold it.
- Mask the first few question rows, the chat framing that agrees with
  everything.

Then run it on many more questions, including the hard ones: code, not prose.

The thing worth saying is how *visible* this is. A retrieval decision you can
look at, point to, and decode: here is the sentence, here is where the model
recognised it. 256 bytes a token turned out to be enough to draw it.
