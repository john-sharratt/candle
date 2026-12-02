//! The voice parasite's three models.
//!
//! The codec is built at the transcriber's 32 codebooks: its encode feeds the
//! transcriber whole and the front end its leading eight, and its decode reads
//! the front end's eight alone (the quantizer is sequential). One codec, its
//! weights shared by every slot's streaming state.

use candle::{DType, Device};

use crate::models::kyutai_stt::Stt;
use crate::models::mimi::Model as Mimi;
use crate::models::moshi::Moshi;

/// The codebooks the codec encodes: the transcriber's.
pub const CODEBOOKS: usize = 32;

/// The front end, the transcriber and the codec.
#[derive(Debug, Clone)]
pub struct VoiceModels {
    pub front: Moshi,
    pub stt: Stt,
    pub mimi: Mimi,
    pub dtype: DType,
    pub device: Device,
}
