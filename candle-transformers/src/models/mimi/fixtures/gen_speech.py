# Writes the real-speech fixtures the voice parasite's tests read:
#
#   speech/<id>.s16le          three LibriSpeech utterances, 24 kHz mono, 16-bit
#                              little-endian, as the codec takes them;
#   speech/<id>.decoded.s16le  NVIDIA's Mimi decoding its own codes of each;
#   speech.json                the utterances' transcripts and lengths, and
#                              the reference Mimi's codes per frame: eight
#                              codebooks, as the front end reads them, and 32,
#                              as the transcriber does.
#
# The speech is LibriSpeech's (CC-BY 4.0, openslr.org/12), from the hub's
# pinned sample of its validation set. The codec is NVIDIA's reference
# (github.com/NVIDIA/personaplex, its `moshi` package) with PersonaPlex's own
# Mimi checkpoint, in F32 on the CPU, encoding and decoding each utterance
# whole. It reads the 16-bit samples written here, so it sees exactly what the
# port's tests see. `sphn` is registered empty, as in `gen_forward_train.py`.
#
# Run from an environment with torch, scipy, soundfile, pyarrow and the
# reference package installed:
#     python -I gen_speech.py <fixtures dir>
import io
import json
import os
import sys
import types

sys.modules.setdefault("sphn", types.ModuleType("sphn"))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from moshi.models import loaders  # noqa: E402
from moshi.utils.compile import no_compile  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

SPEECH_REPO = "hf-internal-testing/librispeech_asr_dummy"
SPEECH_REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
SPEECH_FILE = "clean/validation-00000-of-00001.parquet"
UTTERANCES = ["1272-128104-0000", "1272-135031-0004", "1272-141231-0000"]
MIMI_REPO = "nvidia/personaplex-7b-v1"
MIMI_REVISION = "fdaf4090a61cb315c138a1faee287ffd6c716309"
SAMPLE_RATE = 24000


def to_s16(x):
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")


def main(out_dir):
    os.makedirs(os.path.join(out_dir, "speech"), exist_ok=True)
    rows = pq.read_table(
        hf_hub_download(SPEECH_REPO, SPEECH_FILE, revision=SPEECH_REVISION, repo_type="dataset")
    ).to_pylist()
    by_id = {r["id"]: r for r in rows}
    mimi = loaders.get_mimi(
        hf_hub_download(MIMI_REPO, loaders.MIMI_NAME, revision=MIMI_REVISION), device="cpu"
    )
    utterances = []
    for uid in UTTERANCES:
        row = by_id[uid]
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float64")
        assert rate == 16000, rate
        pcm = to_s16(resample_poly(audio, 3, 2))
        pcm.tofile(os.path.join(out_dir, "speech", f"{uid}.s16le"))
        x = torch.from_numpy(pcm.astype(np.float32) / 32768.0)[None, None, :]
        with torch.no_grad(), no_compile():
            codes = mimi.encode(x)
            decoded = mimi.decode(codes)
            # The transcriber reads all 32 codebooks; the first eight are the
            # same codes, the residual quantizer being sequential.
            mimi.set_num_codebooks(32)
            codes32 = mimi.encode(x)
            mimi.set_num_codebooks(8)
        to_s16(decoded[0, 0].numpy().astype(np.float64)).tofile(
            os.path.join(out_dir, "speech", f"{uid}.decoded.s16le")
        )
        utterances.append(
            {
                "id": uid,
                "text": row["text"],
                "samples": int(pcm.shape[0]),
                "decoded_samples": int(decoded.shape[-1]),
                "codes": codes[0].tolist(),
                "codes32": codes32[0].tolist(),
            }
        )
    fixture = {
        "speech": {"repo": SPEECH_REPO, "revision": SPEECH_REVISION, "file": SPEECH_FILE},
        "mimi": {"repo": MIMI_REPO, "revision": MIMI_REVISION, "file": loaders.MIMI_NAME},
        "sample_rate": SAMPLE_RATE,
        "utterances": utterances,
    }
    with open(os.path.join(out_dir, "speech.json"), "w", encoding="utf-8") as f:
        json.dump(fixture, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
