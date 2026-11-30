# Writes `forward_train.json`: PersonaPlex-7B's own outputs on a fixed block of
# codes, from NVIDIA's reference implementation (github.com/NVIDIA/personaplex,
# its `moshi` package), for the port's tests to assert against.
#
# The reference runs in F32 on the CPU with torch.compile off. `sphn`, the
# reference's audio file reader, is not imported by anything this runs, and is
# registered empty so the package imports where it has no build.
#
# Run from an environment with torch and the reference package installed:
#     python -I gen_forward_train.py <out.json>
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


def summary(logits, probes):
    logits = logits.float()
    return {
        "argmax": int(logits.argmax()),
        "max": float(logits.max()),
        "logsumexp": float(torch.logsumexp(logits, 0)),
        "probes": [float(logits[i]) for i in probes],
    }


def main(out_path):
    path = hf_hub_download(REPO, "model.safetensors", revision=REVISION)
    lm = loaders.get_moshi_lm(path, device="cpu", dtype=torch.float32)
    codes = codes_block()
    with torch.no_grad(), no_compile():
        x = torch.tensor([codes], dtype=torch.long)
        initial = lm._get_initial_token().expand(1, -1, -1)
        out = lm.forward_train(x)
        # The temporal transformer's output, for locating a divergence.
        from moshi.models.lm import _delay_sequence

        delayed = torch.cat([initial, _delay_sequence(lm.delays, x, initial)], dim=2)
        hidden, _ = lm.forward_codes(delayed[:, :, :-1])
    text = []
    for t in range(FRAMES):
        row = out.text_logits[0, 0, t]
        text.append(None if bool(torch.isnan(row).any()) else summary(row, TEXT_PROBES))
    audio = []
    for k in range(out.logits.shape[1]):
        per_frame = []
        for t in range(FRAMES):
            row = out.logits[0, k, t]
            per_frame.append(None if bool(torch.isnan(row).any()) else summary(row, AUDIO_PROBES))
        audio.append(per_frame)
    fixture = {
        "repo": REPO,
        "revision": REVISION,
        "dtype": "f32",
        "frames": FRAMES,
        "delays": lm.delays,
        "codes": codes,
        "text_probes": TEXT_PROBES,
        "audio_probes": AUDIO_PROBES,
        "hidden_head": [[float(v) for v in hidden[0, t, :HIDDEN_HEAD]] for t in range(FRAMES)],
        "text": text,
        "audio": audio,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fixture, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
