//! Device-side kernel node updates: one recorded graph that runs at whatever
//! row count the device holds when it launches.
//!
//! A segment's shape today follows the wave's row count — grids sized by rows,
//! kernel variants chosen by width — so a segment recorded at one row count
//! folds into an executable of another shape only by rewriting grids, at
//! several times the cost of an argument fold. A kernel node opted in with
//! `CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE` can instead be reshaped
//! from the device: a head kernel reads the row count and sets each node's grid
//! and arguments (`cudaGraphKernelNodeSetGridDim`, `cudaGraphKernelNodeSetParam`),
//! and switches between kernel variants by enabling one node and disabling the
//! other (`cudaGraphKernelNodeSetEnabled`). The executable is instantiated and
//! uploaded once and never folded again.
//!
//! The device-side calls live in the device runtime, so the kernels are
//! compiled relocatable and linked against `cudadevrt` in process.

use super::*;
use crate::Error;
use cudarc::driver::{sys, CudaContext};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::ffi::{c_void, CStr, CString};
use std::path::PathBuf;
use std::time::Instant;

/// Threads per block of every fill launch.
const BLOCK: u32 = 128;
/// Elements of the fill output: the largest row count a test runs.
const CAP: usize = 4096;
/// The row count from which the wide variant runs instead of the narrow one.
const WIDE_FROM: i32 = 65;
/// What each variant stamps into the flag.
const WIDE_MARK: i32 = 8;
const NARROW_MARK: i32 = 1;
/// The most fill nodes `shape_rows` batches (`MAX_FILLS` in the kernel).
const MAX_FILLS: usize = 32;

/// How the head kernel issues its node updates.
#[derive(Debug, Clone, Copy)]
enum Head {
    /// One thread, one device call per update.
    Serial = 0,
    /// One thread per node.
    PerNode = 1,
    /// One thread, every update in one `cudaGraphKernelNodeUpdatesApply`.
    Batched = 2,
}

const HEADS: [Head; 3] = [Head::Serial, Head::PerNode, Head::Batched];

/// `shape_rows` reads the row count the wave left in `rows[*tick % count]`,
/// advances the tick, and reshapes the segment: every fill node gets a grid of
/// `ceil(n / 128)` blocks and `n` as its count argument (offset 8, after the
/// output pointer), and exactly one of the two variant nodes is enabled. A
/// failed device call leaves its error code in `tick[1]`. `mode` is the
/// [`Head`] issuing the updates.
///
/// `fill_rows` writes `1` below its count and `2` past it, out to the end of its
/// grid, so the output shows both the count and the grid it ran at.
///
/// `mark_wide` and `mark_narrow` stand for two kernel variants of one step:
/// the same signature, different functions.
const SHAPED: &str = r#"
#define MAX_FILLS 32

__device__ cudaError_t shape_node(const unsigned long long* nodes, int f, int fills,
                                  int n, dim3 grid, bool wide) {
    cudaGraphDeviceNode_t node = (cudaGraphDeviceNode_t)nodes[f];
    if (f == fills) return cudaGraphKernelNodeSetEnabled(node, wide);
    if (f == fills + 1) return cudaGraphKernelNodeSetEnabled(node, !wide);
    cudaError_t a = cudaGraphKernelNodeSetGridDim(node, grid);
    cudaError_t b = cudaGraphKernelNodeSetParam(node, 8, &n, sizeof(int));
    return a != cudaSuccess ? a : b;
}

extern "C" __global__ void shape_rows(const int* rows, int* tick, int count,
                                      const unsigned long long* nodes, int fills, int wide_from,
                                      int mode) {
    __shared__ int n_shared;
    if (threadIdx.x == 0) {
        n_shared = rows[tick[0] % count];
        tick[0] += 1;
    }
    __syncthreads();
    int n = n_shared;
    dim3 grid((n + 127) / 128, 1, 1);
    bool wide = n >= wide_from;
    cudaError_t err = cudaSuccess;
    if (mode == 0) {
        if (threadIdx.x == 0) {
            for (int f = 0; f < fills + 2; ++f) {
                cudaError_t e = shape_node(nodes, f, fills, n, grid, wide);
                if (e != cudaSuccess) err = e;
            }
        }
    } else if (mode == 1) {
        for (int f = threadIdx.x; f < fills + 2; f += blockDim.x) {
            cudaError_t e = shape_node(nodes, f, fills, n, grid, wide);
            if (e != cudaSuccess) err = e;
        }
    } else if (threadIdx.x == 0) {
        // The struct's union holds a `dim3`, which deletes its default
        // constructor, so the array is laid out in raw storage.
        alignas(cudaGraphKernelNodeUpdate)
            unsigned char raw[sizeof(cudaGraphKernelNodeUpdate) * (2 * MAX_FILLS + 2)];
        cudaGraphKernelNodeUpdate* u = reinterpret_cast<cudaGraphKernelNodeUpdate*>(raw);
        int k = 0;
        for (int f = 0; f < fills; ++f) {
            u[k].node = (cudaGraphDeviceNode_t)nodes[f];
            u[k].field = cudaGraphKernelNodeFieldGridDim;
            u[k].updateData.gridDim = grid;
            ++k;
            u[k].node = (cudaGraphDeviceNode_t)nodes[f];
            u[k].field = cudaGraphKernelNodeFieldParam;
            u[k].updateData.param.pValue = &n;
            u[k].updateData.param.offset = 8;
            u[k].updateData.param.size = sizeof(int);
            ++k;
        }
        u[k].node = (cudaGraphDeviceNode_t)nodes[fills];
        u[k].field = cudaGraphKernelNodeFieldEnabled;
        u[k].updateData.isEnabled = wide ? 1u : 0u;
        ++k;
        u[k].node = (cudaGraphDeviceNode_t)nodes[fills + 1];
        u[k].field = cudaGraphKernelNodeFieldEnabled;
        u[k].updateData.isEnabled = wide ? 0u : 1u;
        ++k;
        err = cudaGraphKernelNodeUpdatesApply(u, k);
    }
    if (err != cudaSuccess) tick[1] = (int)err;
}

extern "C" __global__ void fill_rows(int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = i < n ? 1 : 2;
}

extern "C" __global__ void mark_narrow(int* flag, int v) {
    flag[0] = v;
}

extern "C" __global__ void mark_wide(int* flag, int v) {
    flag[0] = v;
}
"#;

/// The device runtime archive of the toolkit at `CUDA_PATH`.
fn cudadevrt() -> Result<PathBuf> {
    let root =
        std::env::var("CUDA_PATH").map_err(|_| Error::Msg("CUDA_PATH names no toolkit".into()))?;
    let lib = if cfg!(windows) {
        PathBuf::from(root)
            .join("lib")
            .join("x64")
            .join("cudadevrt.lib")
    } else {
        PathBuf::from(root).join("lib64").join("libcudadevrt.a")
    };
    if !lib.is_file() {
        return Err(Error::Msg(format!(
            "no device runtime at {}",
            lib.display()
        )));
    }
    Ok(lib)
}

/// A CUDA source compiled relocatable, linked against the device runtime and
/// loaded as a module of its own, unloaded when dropped.
pub(super) struct LinkedModule {
    module: sys::CUmodule,
}

/// The three kernels of [`SHAPED`], in a module of their own.
struct Linked {
    _module: LinkedModule,
    shape: sys::CUfunction,
    fill: sys::CUfunction,
    mark_wide: sys::CUfunction,
    mark_narrow: sys::CUfunction,
}

impl Linked {
    /// The variant `n` rows select.
    fn variant(&self, n: i32) -> (sys::CUfunction, i32) {
        if n >= WIDE_FROM {
            (self.mark_wide, WIDE_MARK)
        } else {
            (self.mark_narrow, NARROW_MARK)
        }
    }
}

impl Linked {
    fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = LinkedModule::new(ctx, SHAPED)?;
        Ok(Self {
            shape: module.function(c"shape_rows")?,
            fill: module.function(c"fill_rows")?,
            mark_wide: module.function(c"mark_wide")?,
            mark_narrow: module.function(c"mark_narrow")?,
            _module: module,
        })
    }
}

impl LinkedModule {
    pub(super) fn new(ctx: &Arc<CudaContext>, source: &str) -> Result<Self> {
        let (major, minor) = ctx.compute_capability().w()?;
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                options: vec![
                    "-rdc=true".into(),
                    format!("--gpu-architecture=compute_{major}{minor}"),
                ],
                ..Default::default()
            },
        )
        .map_err(Error::wrap)?;
        let src = CString::new(ptx.to_src()).map_err(Error::wrap)?;
        let devrt =
            CString::new(cudadevrt()?.to_string_lossy().into_owned()).map_err(Error::wrap)?;
        ctx.bind_to_thread().w()?;

        let mut log = vec![0u8; 16 * 1024];
        let mut options = [
            sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER,
            sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut values = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
        let mut state: sys::CUlinkState = std::ptr::null_mut();
        let linker_log = |log: &[u8]| {
            let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
            String::from_utf8_lossy(&log[..end]).into_owned()
        };
        // SAFETY: the option arrays outlive the link state, which is destroyed
        // below on every path; the inputs are NUL-terminated.
        let module = unsafe {
            sys::cuLinkCreate_v2(
                options.len() as u32,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
                &mut state,
            )
            .result()
            .w()?;
            let linked = (|| -> std::result::Result<sys::CUmodule, String> {
                sys::cuLinkAddData_v2(
                    state,
                    sys::CUjitInputType::CU_JIT_INPUT_PTX,
                    src.as_ptr() as *mut c_void,
                    src.as_bytes_with_nul().len(),
                    c"shaped".as_ptr(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
                .result()
                .map_err(|e| format!("add ptx: {e:?}"))?;
                sys::cuLinkAddFile_v2(
                    state,
                    sys::CUjitInputType::CU_JIT_INPUT_LIBRARY,
                    devrt.as_ptr(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
                .result()
                .map_err(|e| format!("add cudadevrt: {e:?}"))?;
                let mut cubin: *mut c_void = std::ptr::null_mut();
                let mut size = 0usize;
                sys::cuLinkComplete(state, &mut cubin, &mut size)
                    .result()
                    .map_err(|e| format!("complete: {e:?}"))?;
                // The image belongs to the link state, so it is loaded before
                // the state is destroyed.
                super::super::without_recording(|quiet| quiet.load_image(ctx, cubin))
                    .map_err(|e| format!("load: {e}"))?
                    .map_err(|e| format!("load: {e:?}"))
            })();
            sys::cuLinkDestroy(state).result().w()?;
            linked.map_err(|e| Error::Msg(format!("link {e}: {}", linker_log(&log))))?
        };
        Ok(Self { module })
    }

    /// The kernel `name` of this module.
    pub(super) fn function(&self, name: &CStr) -> Result<sys::CUfunction> {
        let mut f: sys::CUfunction = std::ptr::null_mut();
        // SAFETY: a loaded module; `name` is NUL-terminated.
        unsafe { sys::cuModuleGetFunction(&mut f, self.module, name.as_ptr()).result() }.w()?;
        Ok(f)
    }
}

impl Drop for LinkedModule {
    fn drop(&mut self) {
        // SAFETY: the module loaded in `new`; every executable naming its
        // functions is destroyed before it.
        let _ = unsafe { sys::cuModuleUnload(self.module) };
    }
}

/// Launch `f` with one block row of `grid` blocks on `stream`, opted in to
/// device updates when `updatable`; answers the node's device handle (null
/// when not opted in).
///
/// # Safety
///
/// `params` points at `f`'s arguments, in order; `stream` is capturing when
/// `updatable` (the attribute is graphs-only).
unsafe fn launch_ex(
    f: sys::CUfunction,
    stream: sys::CUstream,
    grid: u32,
    block: u32,
    params: &mut [*mut c_void],
    updatable: bool,
) -> Result<sys::CUgraphDeviceNode> {
    // SAFETY: an all-zero attribute is a valid `IGNORE` attribute, overwritten
    // here with the device-updatable one.
    let mut attr: sys::CUlaunchAttribute = unsafe { std::mem::zeroed() };
    attr.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE;
    attr.value.deviceUpdatableKernelNode.deviceUpdatable = 1;
    let config = sys::CUlaunchConfig {
        gridDimX: grid,
        gridDimY: 1,
        gridDimZ: 1,
        blockDimX: block,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: 0,
        hStream: stream,
        attrs: if updatable {
            &mut attr
        } else {
            std::ptr::null_mut()
        },
        numAttrs: u32::from(updatable),
    };
    // SAFETY: the caller's contract — `params` matches `f`.
    unsafe { sys::cuLaunchKernelEx(&config, f, params.as_mut_ptr(), std::ptr::null_mut()) }
        .result()
        .w()?;
    Ok(if updatable {
        // SAFETY: the union member the attribute's id names, filled by the driver.
        unsafe { attr.value.deviceUpdatableKernelNode.devNode }
    } else {
        std::ptr::null_mut()
    })
}

/// The device buffers one segment reads and writes.
struct Buffers {
    rows: CudaSlice<i32>,
    /// `[tick, error]`.
    tick: CudaSlice<i32>,
    nodes: CudaSlice<u64>,
    out: CudaSlice<i32>,
    flag: CudaSlice<i32>,
}

impl Buffers {
    fn new(stream: &Arc<CudaStream>, counts: &[i32], fills: usize) -> Result<Self> {
        let mut rows = stream.alloc_zeros::<i32>(counts.len()).w()?;
        stream.memcpy_htod(counts, &mut rows).w()?;
        Ok(Self {
            rows,
            tick: stream.alloc_zeros::<i32>(2).w()?,
            nodes: stream.alloc_zeros::<u64>(fills + 2).w()?,
            out: stream.alloc_zeros::<i32>(CAP).w()?,
            flag: stream.alloc_zeros::<i32>(1).w()?,
        })
    }

    fn ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> u64 {
        slice.device_ptr(stream).0
    }
}

/// One segment — the head kernel, `fills` fill nodes and the two variant
/// nodes — recorded once with every reshaped node opted in to device updates,
/// instantiated and uploaded once.
struct Shaped {
    exec: sys::CUgraphExec,
    graph: sys::CUgraph,
}

impl Shaped {
    fn record(
        k: &Linked,
        stream: &Arc<CudaStream>,
        b: &mut Buffers,
        count: usize,
        fills: usize,
        head: Head,
    ) -> Result<Self> {
        assert!(fills <= MAX_FILLS);
        let mut mode = head as i32;
        let (mut rows, mut tick, mut nodes_p) = (
            Buffers::ptr(&b.rows, stream),
            Buffers::ptr(&b.tick, stream),
            Buffers::ptr(&b.nodes, stream),
        );
        let (mut out, mut flag) = (Buffers::ptr(&b.out, stream), Buffers::ptr(&b.flag, stream));
        let (mut count, mut fills_i, mut wide_from) = (count as i32, fills as i32, WIDE_FROM);
        let (mut one, mut wide_mark, mut narrow_mark) = (1i32, WIDE_MARK, NARROW_MARK);
        let mut handles = Vec::with_capacity(fills + 2);
        // SAFETY: a created stream this test owns, not capturing; every
        // parameter list matches its kernel's signature and every buffer holds
        // what its kernel touches.
        let graph = unsafe {
            super::super::capture::begin(stream)?;
            let recorded = (|| -> Result<()> {
                let mut p = [
                    &mut rows as *mut u64 as *mut c_void,
                    &mut tick as *mut u64 as *mut c_void,
                    &mut count as *mut i32 as *mut c_void,
                    &mut nodes_p as *mut u64 as *mut c_void,
                    &mut fills_i as *mut i32 as *mut c_void,
                    &mut wide_from as *mut i32 as *mut c_void,
                    &mut mode as *mut i32 as *mut c_void,
                ];
                let threads = fills as u32 + 2;
                launch_ex(k.shape, stream.cu_stream(), 1, threads, &mut p, false)?;
                for _ in 0..fills {
                    let mut p = [
                        &mut out as *mut u64 as *mut c_void,
                        &mut one as *mut i32 as *mut c_void,
                    ];
                    handles.push(launch_ex(
                        k.fill,
                        stream.cu_stream(),
                        1,
                        BLOCK,
                        &mut p,
                        true,
                    )?);
                }
                for (f, v) in [
                    (k.mark_wide, &mut wide_mark),
                    (k.mark_narrow, &mut narrow_mark),
                ] {
                    let mut p = [
                        &mut flag as *mut u64 as *mut c_void,
                        v as *mut i32 as *mut c_void,
                    ];
                    handles.push(launch_ex(f, stream.cu_stream(), 1, 1, &mut p, true)?);
                }
                Ok(())
            })();
            let graph = super::super::capture::end(stream)?;
            recorded?;
            graph
        };
        assert!(
            handles.iter().all(|h| !h.is_null()),
            "the capture handed back a device handle for every opted-in node"
        );
        let table: Vec<u64> = handles.iter().map(|&h| h as u64).collect();
        stream.memcpy_htod(&table, &mut b.nodes).w()?;
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        // SAFETY: the graph captured above; default flags. A graph that updates
        // its own nodes from the device must be uploaded before its launch.
        unsafe {
            sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0)
                .result()
                .w()?;
            sys::cuGraphUpload(exec, stream.cu_stream()).result().w()?;
        }
        Ok(Self { exec, graph })
    }

    fn launch(&self, stream: &Arc<CudaStream>) -> Result<()> {
        // SAFETY: an executable uploaded on this stream's context.
        unsafe { sys::cuGraphLaunch(self.exec, stream.cu_stream()).result() }.w()?;
        Ok(())
    }
}

impl Drop for Shaped {
    fn drop(&mut self) {
        // SAFETY: the executable and graph `record` made, destroyed once, after
        // the caller synchronised.
        unsafe {
            let _ = sys::cuGraphExecDestroy(self.exec);
            let _ = sys::cuGraphDestroy(self.graph);
        }
    }
}

/// What the fill output holds after a segment at `n` rows: `1` below `n`, `2`
/// out to the end of a grid of `ceil(n / 128)` blocks, untouched past it.
fn expected_out(n: i32) -> Vec<i32> {
    let n = n as usize;
    let end = n.div_ceil(BLOCK as usize) * BLOCK as usize;
    (0..CAP)
        .map(|i| {
            if i < n {
                1
            } else if i < end {
                2
            } else {
                0
            }
        })
        .collect()
}

/// One executable, recorded at one row, replayed at nine row counts the device
/// supplies, under each way of issuing the updates: every replay runs its fill
/// nodes at exactly `ceil(n / 128)` blocks with count `n`, and the variant the
/// row count selects.
#[test]
fn one_executable_runs_every_row_count() -> Result<()> {
    const FILLS: usize = 4;
    let counts = [1, 37, 64, 65, 128, 129, 1000, 4096, 3];
    let _wave = wave_lock();
    let dev = CudaDevice::new(0)?;
    let ctx = dev.cuda_context().clone();
    let stream = ctx.new_stream().w()?;
    let k = Linked::new(&ctx)?;
    for head in HEADS {
        let mut b = Buffers::new(&stream, &counts, FILLS)?;
        let shaped = Shaped::record(&k, &stream, &mut b, counts.len(), FILLS, head)?;
        for &n in &counts {
            stream.memset_zeros(&mut b.out).w()?;
            stream.memset_zeros(&mut b.flag).w()?;
            shaped.launch(&stream)?;
            let out = stream.memcpy_dtov(&b.out).w()?;
            let flag = stream.memcpy_dtov(&b.flag).w()?;
            let tick = stream.memcpy_dtov(&b.tick).w()?;
            assert_eq!(tick[1], 0, "{head:?}: device update error at n = {n}");
            assert!(out == expected_out(n), "{head:?}: fill output at n = {n}");
            assert_eq!(flag, vec![k.variant(n).1], "{head:?}: variant at n = {n}");
        }
        stream.synchronize().w()?;
    }
    Ok(())
}

/// What a segment costs per wave when its row count changes every wave:
/// replaying the one device-reshaped executable under each [`Head`]; recording
/// the segment at its row count and folding it into one executable
/// (`cuGraphExecUpdate`, grids and the variant's function rewritten);
/// launching it eagerly; and, as the floor, replaying the folded executable
/// unchanged. Prints µs per wave, host and end to end; asserts the last wave's
/// output.
#[test]
#[ignore = "benchmark: cargo test -p candle-core --features cuda --release graph::tests::tests_device_update::device_reshape_cost -- --ignored --nocapture"]
fn device_reshape_cost() -> Result<()> {
    const FILLS: usize = 32;
    const WAVES: usize = 2000;
    let counts = [1, 8, 11, 152, 176, 2, 40];
    let _wave = wave_lock();
    let dev = CudaDevice::new(0)?;
    let ctx = dev.cuda_context().clone();
    let stream = ctx.new_stream().w()?;
    let k = Linked::new(&ctx)?;
    let b = Buffers::new(&stream, &counts, FILLS)?;

    // The segment as it is recorded today: grids sized by `n`, the variant
    // chosen on the host.
    let (mut out, mut flag) = (
        Buffers::ptr(&b.out, &stream),
        Buffers::ptr(&b.flag, &stream),
    );
    let mut issue = |n: i32| -> Result<()> {
        let (variant, mut mark) = k.variant(n);
        let mut n = n;
        let grid = (n as u32).div_ceil(BLOCK);
        // SAFETY: parameter lists match the kernels; the buffers hold `CAP`
        // and one element.
        unsafe {
            for _ in 0..FILLS {
                let mut p = [
                    &mut out as *mut u64 as *mut c_void,
                    &mut n as *mut i32 as *mut c_void,
                ];
                launch_ex(k.fill, stream.cu_stream(), grid, BLOCK, &mut p, false)?;
            }
            let mut p = [
                &mut flag as *mut u64 as *mut c_void,
                &mut mark as *mut i32 as *mut c_void,
            ];
            launch_ex(variant, stream.cu_stream(), 1, 1, &mut p, false)?;
        }
        Ok(())
    };
    let timed = |f: &mut dyn FnMut(usize) -> Result<()>| -> Result<(f64, f64)> {
        stream.synchronize().w()?;
        let t = Instant::now();
        for wave in 0..WAVES {
            f(wave)?;
        }
        let host = t.elapsed().as_secs_f64();
        stream.synchronize().w()?;
        let total = t.elapsed().as_secs_f64();
        Ok((host * 1e6 / WAVES as f64, total * 1e6 / WAVES as f64))
    };

    let mut device = Vec::with_capacity(HEADS.len());
    for head in HEADS {
        let mut hb = Buffers::new(&stream, &counts, FILLS)?;
        let shaped = Shaped::record(&k, &stream, &mut hb, counts.len(), FILLS, head)?;
        device.push((head, timed(&mut |_| shaped.launch(&stream))?));
        assert_eq!(
            stream.memcpy_dtov(&hb.tick).w()?[1],
            0,
            "{head:?}: device update error"
        );
    }

    // Record and fold, at the changing row counts (grids and the variant's
    // function rewritten) and, for comparison, at one fixed row count
    // (arguments only).
    let mut folded: sys::CUgraphExec = std::ptr::null_mut();
    let mut fold_at = |fixed_rows: Option<i32>| {
        timed(&mut |wave| {
            let n = fixed_rows.unwrap_or(counts[wave % counts.len()]);
            // SAFETY: a created stream this test owns, not capturing.
            let graph = unsafe {
                super::super::capture::begin(&stream)?;
                let issued = issue(n);
                let graph = super::super::capture::end(&stream)?;
                issued?;
                graph
            };
            // SAFETY: `graph` was captured above and has the same topology every
            // wave; it is destroyed once, after the fold.
            unsafe {
                if folded.is_null() {
                    sys::cuGraphInstantiateWithFlags(&mut folded, graph, 0)
                        .result()
                        .w()?;
                } else {
                    let mut info = sys::CUgraphExecUpdateResultInfo {
                        result: sys::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS,
                        errorNode: std::ptr::null_mut(),
                        errorFromNode: std::ptr::null_mut(),
                    };
                    sys::cuGraphExecUpdate_v2(folded, graph, &mut info)
                        .result()
                        .w()?;
                }
                sys::cuGraphDestroy(graph).result().w()?;
                sys::cuGraphLaunch(folded, stream.cu_stream())
                    .result()
                    .w()?;
            }
            Ok(())
        })
    };
    let fold = fold_at(None)?;
    let fold_fixed = fold_at(Some(152))?;

    // SAFETY: the executable the fold kept, launched unchanged.
    let fixed = timed(&mut |_| {
        unsafe { sys::cuGraphLaunch(folded, stream.cu_stream()) }
            .result()
            .w()?;
        Ok(())
    })?;

    let eager = timed(&mut |wave| issue(counts[wave % counts.len()]))?;

    let last = counts[(WAVES - 1) % counts.len()];
    assert!(stream.memcpy_dtov(&b.out).w()?[..last as usize]
        .iter()
        .all(|&v| v == 1));
    // SAFETY: the folded executable, destroyed once after the stream drained.
    unsafe { sys::cuGraphExecDestroy(folded).result().w()? };
    println!(
        "{} nodes a segment, row count changing every wave, µs per wave (host / end to end):",
        FILLS + 3
    );
    for (head, (host, total)) in device {
        println!("  device-reshaped replay, {head:?} head: {host:.1} / {total:.1}");
    }
    println!(
        "  record + fold, row count changing: {:.1} / {:.1}",
        fold.0, fold.1
    );
    println!(
        "  record + fold, row count fixed: {:.1} / {:.1}",
        fold_fixed.0, fold_fixed.1
    );
    println!("  eager: {:.1} / {:.1}", eager.0, eager.1);
    println!(
        "  replay unchanged (floor): {:.1} / {:.1}",
        fixed.0, fixed.1
    );
    Ok(())
}
