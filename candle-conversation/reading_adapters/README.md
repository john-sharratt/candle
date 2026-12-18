# Reading adapters

The fitted reading adapters of `docs/kv_reading_adapter.md`, one file per model
trunk, named `<trunk digest>.safetensors` (`ModelKey::trunk`, lowercase hex).

Each file is written by `motherd/examples/reading_adapter` and embedded in the
build (`candle-conversation/build.rs`). An engine whose model has that trunk
installs it at start and applies it to the V of the sections a reader's slot
places; a trunk with no file here reads base. The file's metadata records what
it was fitted against: the trunk, the frame the fitting substrate's knowledge
base was addressed behind, the rank, the KV layers and the head shape. A
substrate addressed behind another frame reads base.
