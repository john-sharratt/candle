# Writes PersonaPlex-7B's own outputs on a block of codes, from NVIDIA's
# reference implementation (github.com/NVIDIA/personaplex, its `moshi`
# package), for the port's tests to assert against. Two blocks:
#
#   random  `forward_train.json`: a fixed block of uniformly random codes —
#           the port's arithmetic, where the reference is mostly undecided;
#   speech  `speech_dialogue.json`: a real utterance (`../mimi/fixtures/`,
#           its reference Mimi codes) as the person's stream, and the
#           reference's own greedy reply to it — its text and its voice — as
#           the front end's, from `LMGen` with sampling off. A trajectory the
#           model produced, so the reference is decisive along it.
#
# Either block is then scored whole by `forward_train`, and the same summary
# of each scored position written.
#
# The reference runs in F32 on the CPU with torch.compile off. `sphn`, the
# reference's audio file reader, is not imported by anything this runs, and is
# registered empty so the package imports where it has no build.
#
# Run from an environment with torch and the reference package installed:
#     python -I gen_forward_train.py random <out.json>
#     python -I gen_forward_train.py speech <speech.json> <utterance id> <out.json>
import json
import sys
import types

sys.modules.setdefault("sphn", types.ModuleType("sphn"))

import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from moshi.models import loaders  # noqa: E402
from moshi.utils.compile import no_compile  # noqa: E402

REPO = "nvidia/personaplex-7b-v1"
REVISION = "fdaf4090a61cb315c138a1faee287ffd6c716309"
FRAMES = 8
TEXT_CARD = 32000
AUDIO_CARD = 2048
SEED = 0x5EED_CA11
# Vocabulary indices whose logits are kept, besides the argmax: spread over the
# whole range so a misplaced row or a shifted head shows.
TEXT_PROBES = [0, 1, 3, 17, 255, 1000, 4096, 9999, 12345, 16000, 20000, 24680, 28000, 30001, 31998, 31999]
AUDIO_PROBES = [0, 1, 2, 7, 64, 100, 255, 511, 512, 1000, 1023, 1024, 1500, 2000, 2046, 2047]
HIDDEN_HEAD = 16


def codes_block():
    """A fixed [1, 17, FRAMES] block: stream 0 text, 1..16 audio. A 64-bit LCG,
    so the block is the same on every machine."""
    state = SEED
    rows = []
    for stream in range(17):
        card = TEXT_CARD if stream == 0 else AUDIO_CARD
        row = []
        for _ in range(FRAMES):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            row.append((state >> 33) % card)
        rows.append(row)
    return rows


TOP = 5


def summary(logits, probes):
    logits = logits.float()
    top = torch.topk(logits, TOP)
    return {
        "argmax": int(logits.argmax()),
        "max": float(logits.max()),
        "logsumexp": float(torch.logsumexp(logits, 0)),
        "probes": [float(logits[i]) for i in probes],
        # The reference's five likeliest tokens and their logits, best first:
        # what a quantized port's choice is held against.
        "top": [[int(i), float(v)] for v, i in zip(top.values, top.indices)],
    }


def greedy_reply(lm, user_codes):
    """The reference's greedy reply to the person's `[8, T]` codes: the
    `[17, T - 1]` block `LMGen` emits — its text, its eight codebooks, and the
    person's eight as given. Its outputs run one frame behind its inputs."""
    from moshi.models.lm import LMGen

    gen = LMGen(lm, device="cpu", use_sampling=False)
    frames = []
    with gen.streaming(1):
        for t in range(len(user_codes[0])):
            given = torch.tensor([[[row[t]] for row in user_codes]], dtype=torch.long)
            out = gen.step(input_tokens=given)
            if out is not None:
                frames.append([int(v) for v in out[0, :, 0]])
    return [list(row) for row in zip(*frames)]


def main(mode, args):
    path = hf_hub_download(REPO, "model.safetensors", revision=REVISION)
    lm = loaders.get_moshi_lm(path, device="cpu", dtype=torch.float32)
    extra = {}
    if mode == "random":
        (out_path,) = args
        codes = codes_block()
    else:
        speech_path, utterance, out_path = args
        with open(speech_path, encoding="utf-8") as f:
            speech = json.load(f)
        (u,) = [u for u in speech["utterances"] if u["id"] == utterance]
        with torch.no_grad(), no_compile():
            codes = greedy_reply(lm, u["codes"])
        extra = {"utterance": utterance, "said": u["text"]}
    frames = len(codes[0])
    with torch.no_grad(), no_compile():
        x = torch.tensor([codes], dtype=torch.long)
        initial = lm._get_initial_token().expand(1, -1, -1)
        out = lm.forward_train(x)
        # The temporal transformer's output, for locating a divergence.
        from moshi.models.lm import _delay_sequence

        delayed = torch.cat([initial, _delay_sequence(lm.delays, x, initial)], dim=2)
        hidden, _ = lm.forward_codes(delayed[:, :, :-1])
    text = []
    for t in range(frames):
        row = out.text_logits[0, 0, t]
        text.append(None if bool(torch.isnan(row).any()) else summary(row, TEXT_PROBES))
    audio = []
    for k in range(out.logits.shape[1]):
        per_frame = []
        for t in range(frames):
            row = out.logits[0, k, t]
            per_frame.append(None if bool(torch.isnan(row).any()) else summary(row, AUDIO_PROBES))
        audio.append(per_frame)
    fixture = {
        "repo": REPO,
        "revision": REVISION,
        "dtype": "f32",
        "frames": frames,
        "delays": lm.delays,
        "codes": codes,
        "text_probes": TEXT_PROBES,
        "audio_probes": AUDIO_PROBES,
        "hidden_head": [[float(v) for v in hidden[0, t, :HIDDEN_HEAD]] for t in range(frames)],
        "text": text,
        "audio": audio,
        **extra,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fixture, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
