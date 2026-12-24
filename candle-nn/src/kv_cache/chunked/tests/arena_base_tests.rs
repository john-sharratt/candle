//! An arena's base address is read without the device.
//!
//! Every thread builds the resolved arena table from its arenas' bases, under
//! the arena storage's lock, the first time it is asked for after the arena
//! set changes. A base read that borrowed the device's stream waited while
//! another thread's segment recorded, holding the table the recording thread
//! needed to end that segment: on BlackWorld (2026-12-24) the persistence
//! thread and the scheduler stood so for 30 s and the daemon ended itself.
#![cfg(feature = "cuda")]

use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::{DType, Device, Storage};

use crate::kv_cache::chunked::gpu_test_lock::gpu_serial;
use crate::kv_cache::chunked::Arena;
use crate::kv_cache::{ChunkedKvBacking, KvCache};

/// **A base is the address the arena's slab stands at**, on every arena.
#[test]
fn an_arenas_base_is_its_slabs_address() {
    let _serial = gpu_serial();
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let backing = with_an_arena(&dev);
    let info = backing.resolve_arena_info().unwrap();
    let held: Vec<(usize, u64)> = backing
        .with_arenas(|arenas| {
            arenas
                .iter()
                .map(|(i, a)| (*i, a.base_ptr().expect("a GPU arena")))
                .collect()
        })
        .unwrap();
    assert!(!held.is_empty());
    for (i, base) in held {
        assert_eq!(info[i].base_ptr, base);
        let slab = backing
            .with_arenas(|arenas| slab_address(&arenas[&i], &dev))
            .unwrap();
        assert_eq!(base, slab, "arena {i}");
    }
}

/// **Another thread reads every base while this one records a segment.** The
/// reader answers with the segment still open. A second thread that does borrow
/// the stream is the control: it waits until the segment ends, so the segment
/// was recording when the reader answered.
#[test]
fn a_base_is_read_while_another_thread_records() {
    let _serial = gpu_serial();
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let backing = with_an_arena(&dev);
    let cuda = dev.as_cuda_device().unwrap();
    let wave = cuda.begin_wave_capture().unwrap();
    cuda.record_launches().unwrap();

    let (lent, borrowed) = channel();
    let borrower = thread::spawn({
        let cuda = cuda.clone();
        move || {
            drop(cuda.cuda_stream());
            lent.send(()).ok();
        }
    });
    let held_off = borrowed.recv_timeout(Duration::from_millis(500)).is_err();

    let (told, heard) = channel();
    let reader = thread::spawn({
        let backing = backing.clone();
        move || {
            let bases = backing
                .with_arenas(|a| a.values().filter_map(|a| a.base_ptr()).count())
                .unwrap();
            told.send(bases).ok();
        }
    });
    let answered = heard.recv_timeout(Duration::from_secs(5));

    wave.finish().unwrap();
    borrower.join().unwrap();
    reader.join().unwrap();
    assert!(held_off, "the control: a segment was recording");
    assert!(answered.expect("answered while the segment recorded") > 0);
}

/// A CUDA backing holding at least one arena.
fn with_an_arena(dev: &Device) -> ChunkedKvBacking {
    let backing = ChunkedKvBacking::new(1, 2, 32, DType::F16, dev, 256).unwrap();
    let seq = backing.alloc_sequence().unwrap();
    let mut cache = KvCache::new(2, 256);
    cache.set_chunked_backing(&backing, seq, None).unwrap();
    KvCache::ensure_chunked_capacity_batch(&mut [&mut cache], &[0], 32).unwrap();
    backing
}

/// The slab tensor's own device address.
fn slab_address(arena: &Arena, dev: &Device) -> u64 {
    let stream = dev.as_cuda_device().unwrap().cuda_stream();
    let (storage, _) = arena.byte_data().storage_and_layout();
    let Storage::Cuda(c) = &*storage else {
        panic!("a GPU arena's slab is on the device");
    };
    let (at, _guard) = c.as_cuda_slice::<u8>().unwrap().device_ptr(&stream);
    at
}
