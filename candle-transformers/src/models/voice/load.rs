//! The voice parasite's models read from their pinned packs.

use candle::quantized::Int8Mode;
use candle::{DType, Device, Result};

use super::models::{VoiceModels, CODEBOOKS};
use crate::models::kyutai_stt::{Stt, KYUTAI_STT};
use crate::models::mimi::pack_names::load_pack;
use crate::models::mimi::source::MIMI;
use crate::models::moshi::{Config, Moshi, PERSONAPLEX};
use crate::quantized_var_builder::VarBuilder;

impl VoiceModels {
    /// Each model from its pinned pack at `mode` on `dev`, activations in
    /// `dtype` — each pack fetched and built when this machine has none. The
    /// codec is read in F32 whatever the mode: its pack holds no twin.
    pub fn load(mode: Int8Mode, dtype: DType, dev: &Device) -> Result<Self> {
        let front = Moshi::load(
            Config::personaplex_7b(),
            &VarBuilder::from_gguf(PERSONAPLEX.pack(mode)?, dev)?,
            mode,
            dtype,
        )?;
        let stt = Stt::load(
            &VarBuilder::from_gguf(KYUTAI_STT.pack(mode)?, dev)?,
            mode,
            dtype,
        )?;
        let mimi = load_pack(&MIMI.pack(Int8Mode::Off)?, CODEBOOKS, dev)?;
        Ok(Self {
            front,
            stt,
            mimi,
            dtype,
            device: dev.clone(),
        })
    }
}
