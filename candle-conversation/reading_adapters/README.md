# Reading adapters

The fitted reading adapters of `docs/kv_reading_adapter.md`, one file per model
trunk, named `<trunk digest>.safetensors` (`ModelKey::trunk`, lowercase hex).

Each file is written by `motherd/examples/reading_adapter` and embedded in the
build (`candle-conversation/build.rs`), found by the trunk of the model that
reads it (`ReadingAdapter::bolted_on`); a trunk with no file here has no
adapter. It corrects what a reader's slot reads from the sections it places,
inside the attention kernels (`docs/kv_reading_adapter.md` §3.3); that
application is §9 step 4 of the design, not yet built. The file's metadata records what
it was fitted against: the trunk, the frame the fitting substrate's knowledge
base was addressed behind, the rank, the KV layers and the head shape. A
substrate addressed behind another frame reads base.
