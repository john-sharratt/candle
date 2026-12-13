//! A recorded segment's arguments folded in from the device: one executable per
//! segment form, every wave's grids and kernel arguments applied by a head node.
//!
//! The wave is recorded every wave exactly as the hub records it — a stream
//! capture of whatever the launchers issue, cuBLAS included. The first
//! recording becomes the executable: every kernel node opted in to device
//! updates, and an `apply_args` head node added ahead of its roots. A later
//! recording is never folded with `cuGraphExecUpdate` (a graph holding
//! device-updatable nodes refuses it); its kernel nodes' grids and argument
//! bytes are read out of the recording into a table in mapped pinned memory,
//! the head node is pointed at that table, and the head writes each node's grid
//! and arguments before any of them runs. A recording whose grids differ from
//! the executable's needs no executable of its own.

use super::tests_device_update::LinkedModule;
use super::*;
use crate::Error;
use cudarc::cublas::{sys as blas_sys, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{sys, DevicePtrMut};
use std::collections::HashMap;
use std::ffi::c_void;
use std::time::Instant;

/// One table entry per kernel node, ahead of the argument bytes: the node's
/// device handle, where its arguments start in the bytes, its grid and how
/// many argument bytes it takes. `apply_args` reads the same layout.
#[repr(C)]
#[derive(Clone, Copy)]
struct NodeArgs {
    node: u64,
    offset: u64,
    grid: [u32; 3],
    bytes: u32,
}

/// `apply_args` gives node `i` the grid and argument bytes of table entry `i`,
/// one thread a node. A failed device call leaves its code in `err[0]`.
const APPLY: &str = r#"
struct NodeArgs {
    unsigned long long node;
    unsigned long long offset;
    unsigned int grid[3];
    unsigned int bytes;
};

extern "C" __global__ void apply_args(const unsigned char* table, int count, int* err) {
    const NodeArgs* nodes = (const NodeArgs*)table;
    const unsigned char* args = table + count * sizeof(NodeArgs);
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        NodeArgs a = nodes[i];
        cudaGraphDeviceNode_t node = (cudaGraphDeviceNode_t)a.node;
        cudaError_t g = cudaGraphKernelNodeSetGridDim(node, dim3(a.grid[0], a.grid[1], a.grid[2]));
        cudaError_t p = cudaGraphKernelNodeSetParam(node, 0, args + a.offset, a.bytes);
        if (g != cudaSuccess) err[0] = (int)g;
        if (p != cudaSuccess) err[0] = (int)p;
    }
}
"#;

/// Scale launches each wave records ahead of its GEMM: a segment-sized run.
const SCALES: usize = 32;
/// Side of the square GEMM each wave records.
const DIM: usize = 64;
/// Bytes of each mapped table slot.
const TABLE_BYTES: usize = 64 * 1024;
/// The cuBLAS workspace the handle is pinned to, so a recorded GEMM never
/// allocates.
const BLAS_WORKSPACE: usize = 4 << 20;

/// A kernel node's grid, block, shared memory and function: what a device
/// update cannot change, so what an executable's form is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NodeForm {
    func: usize,
    block: [u32; 3],
    smem: u32,
}

/// A recorded wave's kernel nodes, in graph order: each one's form, grid and
/// argument bytes laid out as its function's parameter buffer.
struct Recorded {
    forms: Vec<NodeForm>,
    grids: Vec<[u32; 3]>,
    args: Vec<Vec<u8>>,
}

/// The kernel nodes of `graph`, in the order the driver lists them.
fn kernel_nodes(graph: sys::CUgraph) -> Result<Vec<sys::CUgraphNode>> {
    let mut count = 0usize;
    // SAFETY: a null array asks for the count only.
    unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count).result() }.w()?;
    let mut nodes = vec![std::ptr::null_mut(); count];
    // SAFETY: `nodes` holds `count` slots.
    unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count).result() }.w()?;
    nodes.truncate(count);
    let mut kernels = Vec::with_capacity(count);
    for node in nodes {
        let mut kind = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
        // SAFETY: a node of `graph`.
        unsafe { sys::cuGraphNodeGetType(node, &mut kind).result() }.w()?;
        assert_eq!(
            kind,
            sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL,
            "this test records kernels only"
        );
        kernels.push(node);
    }
    Ok(kernels)
}

/// Each function's parameters as `(offset, size)` in its parameter buffer,
/// asked of the driver once (`cuFuncGetParamInfo`).
#[derive(Default)]
struct Layouts(HashMap<usize, Vec<(usize, usize)>>);

impl Layouts {
    fn of(&mut self, func: sys::CUfunction) -> &[(usize, usize)] {
        self.0.entry(func as usize).or_insert_with(|| {
            let mut params = Vec::new();
            for index in 0.. {
                let (mut offset, mut size) = (0usize, 0usize);
                // SAFETY: a valid function; an index past its last parameter
                // is refused.
                let found = unsafe { sys::cuFuncGetParamInfo(func, index, &mut offset, &mut size) };
                if found != sys::CUresult::CUDA_SUCCESS {
                    break;
                }
                params.push((offset, size));
            }
            params
        })
    }
}

/// The parameter buffer of a kernel node, laid out as its function's
/// parameters are, from the values the capture holds.
///
/// # Safety
///
/// `p` is a kernel node's parameters as the driver handed them back, its
/// argument pointers still valid.
unsafe fn argument_bytes(
    p: &sys::CUDA_KERNEL_NODE_PARAMS,
    layouts: &mut Layouts,
) -> Result<Vec<u8>> {
    if p.kernelParams.is_null() {
        // Launched with a packed buffer (`CU_LAUNCH_PARAM_BUFFER_POINTER`,
        // its pointer, `CU_LAUNCH_PARAM_BUFFER_SIZE`, a pointer to its size).
        let extra = p.extra;
        if extra.is_null() {
            return Ok(Vec::new());
        }
        // SAFETY: the caller's contract; the driver's `extra` layout.
        let (buf, size) = unsafe { (*extra.add(1) as *const u8, *(*extra.add(3) as *const usize)) };
        // SAFETY: the launch's own buffer of `size` bytes.
        return Ok(unsafe { std::slice::from_raw_parts(buf, size) }.to_vec());
    }
    let layout = layouts.of(p.func);
    let len = layout.iter().map(|&(o, s)| o + s).max().unwrap_or(0);
    let mut bytes = vec![0u8; len];
    for (index, &(offset, size)) in layout.iter().enumerate() {
        // SAFETY: argument `index` points at `size` bytes of its value.
        let value =
            unsafe { std::slice::from_raw_parts(*p.kernelParams.add(index) as *const u8, size) };
        bytes[offset..offset + size].copy_from_slice(value);
    }
    Ok(bytes)
}

/// Read every kernel node of a recorded `graph`.
fn read_recorded(graph: sys::CUgraph, layouts: &mut Layouts) -> Result<Recorded> {
    let nodes = kernel_nodes(graph)?;
    let mut recorded = Recorded {
        forms: Vec::with_capacity(nodes.len()),
        grids: Vec::with_capacity(nodes.len()),
        args: Vec::with_capacity(nodes.len()),
    };
    for node in nodes {
        let mut p = std::mem::MaybeUninit::<sys::CUDA_KERNEL_NODE_PARAMS>::uninit();
        // SAFETY: a kernel node of `graph`; the driver fills the parameters.
        let p = unsafe {
            sys::cuGraphKernelNodeGetParams_v2(node, p.as_mut_ptr())
                .result()
                .w()?;
            p.assume_init()
        };
        recorded.forms.push(NodeForm {
            func: p.func as usize,
            block: [p.blockDimX, p.blockDimY, p.blockDimZ],
            smem: p.sharedMemBytes,
        });
        recorded.grids.push([p.gridDimX, p.gridDimY, p.gridDimZ]);
        // SAFETY: parameters the driver just handed back for a live graph.
        recorded.args.push(unsafe { argument_bytes(&p, layouts) }?);
    }
    Ok(recorded)
}

/// Pack a recording's grids and arguments as `apply_args` reads them, against
/// the executable's device handles.
fn pack(handles: &[u64], recorded: &Recorded, table: &mut [u8]) -> usize {
    let head = handles.len() * std::mem::size_of::<NodeArgs>();
    let mut at = 0usize;
    for (i, &node) in handles.iter().enumerate() {
        let args = &recorded.args[i];
        let entry = NodeArgs {
            node,
            offset: at as u64,
            grid: recorded.grids[i],
            bytes: args.len() as u32,
        };
        // SAFETY: `NodeArgs` is plain data; its bytes are written whole.
        let raw = unsafe {
            std::slice::from_raw_parts(
                &entry as *const NodeArgs as *const u8,
                std::mem::size_of::<NodeArgs>(),
            )
        };
        let slot = i * std::mem::size_of::<NodeArgs>();
        table[slot..slot + raw.len()].copy_from_slice(raw);
        table[head + at..head + at + args.len()].copy_from_slice(args);
        // Each node's arguments start 8-aligned, as a parameter buffer does.
        at = (at + args.len()).next_multiple_of(8);
    }
    head + at
}

/// The executable one recording made: every kernel node device-updatable, an
/// `apply_args` head ahead of the roots.
struct Folded {
    exec: sys::CUgraphExec,
    graph: sys::CUgraph,
    head: sys::CUgraphNode,
    handles: Vec<u64>,
    forms: Vec<NodeForm>,
    apply: sys::CUfunction,
}

impl Folded {
    fn instantiate(
        graph: sys::CUgraph,
        apply: sys::CUfunction,
        stream: &Arc<CudaStream>,
        err: u64,
    ) -> Result<Self> {
        let forms = read_recorded(graph, &mut Layouts::default())?.forms;
        let mut handles = Vec::new();
        for node in kernel_nodes(graph)? {
            // SAFETY: an all-zero value with the updatable flag set; a kernel
            // node of `graph`.
            unsafe {
                let mut v: sys::CUkernelNodeAttrValue = std::mem::zeroed();
                v.deviceUpdatableKernelNode.deviceUpdatable = 1;
                let id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE;
                sys::cuGraphKernelNodeSetAttribute(node, id, &v)
                    .result()
                    .w()?;
                let mut got: sys::CUkernelNodeAttrValue = std::mem::zeroed();
                sys::cuGraphKernelNodeGetAttribute(node, id, &mut got)
                    .result()
                    .w()?;
                let handle = got.deviceUpdatableKernelNode.devNode;
                assert!(!handle.is_null(), "a device handle for every kernel node");
                handles.push(handle as u64);
            }
        }
        let mut roots = vec![std::ptr::null_mut(); handles.len()];
        let mut root_count = roots.len();
        // SAFETY: `roots` holds `root_count` slots.
        unsafe { sys::cuGraphGetRootNodes(graph, roots.as_mut_ptr(), &mut root_count).result() }
            .w()?;
        roots.truncate(root_count);

        let mut head: sys::CUgraphNode = std::ptr::null_mut();
        let (mut table, mut count, mut err_p) = (0u64, handles.len() as i32, err);
        let mut args = [
            &mut table as *mut u64 as *mut c_void,
            &mut count as *mut i32 as *mut c_void,
            &mut err_p as *mut u64 as *mut c_void,
        ];
        let params = Self::head_params(apply, &mut args);
        // SAFETY: `params` names `apply` and its three arguments; the head
        // goes ahead of every root.
        unsafe {
            sys::cuGraphAddKernelNode_v2(&mut head, graph, std::ptr::null(), 0, &params)
                .result()
                .w()?;
            let from = vec![head; roots.len()];
            sys::cuGraphAddDependencies(graph, from.as_ptr(), roots.as_ptr(), roots.len())
                .result()
                .w()?;
        }
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        // SAFETY: the graph built above; a graph updating its own nodes from
        // the device is uploaded before it launches.
        unsafe {
            sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0)
                .result()
                .w()?;
            sys::cuGraphUpload(exec, stream.cu_stream()).result().w()?;
        }
        Ok(Self {
            exec,
            graph,
            head,
            handles,
            forms,
            apply,
        })
    }

    fn head_params(
        apply: sys::CUfunction,
        args: &mut [*mut c_void; 3],
    ) -> sys::CUDA_KERNEL_NODE_PARAMS {
        sys::CUDA_KERNEL_NODE_PARAMS {
            func: apply,
            gridDimX: 1,
            gridDimY: 1,
            gridDimZ: 1,
            blockDimX: 128,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            kernelParams: args.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kern: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
        }
    }

    /// Point the head at `table` (a device address) and launch.
    fn launch(&self, stream: &Arc<CudaStream>, table: u64, err: u64) -> Result<()> {
        let (mut table, mut count, mut err_p) = (table, self.handles.len() as i32, err);
        let mut args = [
            &mut table as *mut u64 as *mut c_void,
            &mut count as *mut i32 as *mut c_void,
            &mut err_p as *mut u64 as *mut c_void,
        ];
        let params = Self::head_params(self.apply, &mut args);
        // SAFETY: the head is an ordinary kernel node of this executable;
        // `params` names its own function.
        unsafe {
            sys::cuGraphExecKernelNodeSetParams_v2(self.exec, self.head, &params)
                .result()
                .w()?;
            sys::cuGraphLaunch(self.exec, stream.cu_stream())
                .result()
                .w()?;
        }
        Ok(())
    }
}

impl Drop for Folded {
    fn drop(&mut self) {
        // SAFETY: made by `instantiate`, destroyed once after the stream drained.
        unsafe {
            let _ = sys::cuGraphExecDestroy(self.exec);
            let _ = sys::cuGraphDestroy(self.graph);
        }
    }
}

/// One wave's work: `y = x * mul + add` over the first `n` elements, on a grid
/// sized by `n`, [`SCALES`] times, then `c = mul · a · b` through cuBLAS.
#[derive(Debug, Clone, Copy)]
struct Wave {
    n: usize,
    mul: f32,
    add: f32,
}

/// The wave's outputs, one set per buffer pair the waves alternate between.
struct Outputs {
    y: CudaSlice<f32>,
    c: CudaSlice<f32>,
}

struct Rig {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    _workspace: CudaSlice<u8>,
    scale: CudaFunction,
    x: CudaSlice<f32>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
}

impl Rig {
    fn new(dev: &CudaDevice) -> Result<Self> {
        let stream = dev.cuda_context().new_stream().w()?;
        let blas = super::super::without_recording(|quiet| quiet.create_blas(&stream))?
            .map_err(Error::wrap)?;
        let mut workspace = stream.alloc_zeros::<u8>(BLAS_WORKSPACE).w()?;
        let ws = workspace.device_ptr_mut(&stream).0;
        // SAFETY: the handle's own workspace, alive as long as the rig.
        let status = unsafe {
            blas_sys::cublasSetWorkspace_v2(*blas.handle(), ws as *mut c_void, BLAS_WORKSPACE)
        };
        assert_eq!(status, blas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
        let upload = |host: &[f32]| -> Result<CudaSlice<f32>> {
            let mut dst = stream.alloc_zeros::<f32>(host.len()).w()?;
            stream.memcpy_htod(host, &mut dst).w()?;
            Ok(dst)
        };
        let ab: Vec<f32> = (0..DIM * DIM).map(|i| (i % 13) as f32 * 0.25).collect();
        let a = upload(&ab)?;
        let b = upload(&ab.iter().rev().copied().collect::<Vec<_>>())?;
        Ok(Self {
            x: upload(&ramp(0.5))?,
            a,
            b,
            scale: scale_add(dev)?,
            blas,
            _workspace: workspace,
            stream,
        })
    }

    fn outputs(&self) -> Result<Outputs> {
        Ok(Outputs {
            y: self.stream.alloc_zeros::<f32>(N).w()?,
            c: self.stream.alloc_zeros::<f32>(DIM * DIM).w()?,
        })
    }

    fn issue(&self, w: Wave, out: &mut Outputs) -> Result<()> {
        for _ in 0..SCALES {
            launch_n(
                &self.scale,
                &self.stream,
                &self.x,
                &mut out.y,
                w.mul,
                w.add,
                w.n,
            )?;
        }
        let cfg = GemmConfig {
            transa: blas_sys::cublasOperation_t::CUBLAS_OP_N,
            transb: blas_sys::cublasOperation_t::CUBLAS_OP_N,
            m: DIM as i32,
            n: DIM as i32,
            k: DIM as i32,
            alpha: w.mul,
            lda: DIM as i32,
            ldb: DIM as i32,
            beta: 0.0,
            ldc: DIM as i32,
        };
        // SAFETY: three DIM×DIM matrices on the rig's stream.
        unsafe { self.blas.gemm(cfg, &self.a, &self.b, &mut out.c) }.map_err(Error::wrap)?;
        Ok(())
    }

    fn record(&self, w: Wave, out: &mut Outputs) -> Result<sys::CUgraph> {
        // SAFETY: the rig's own stream, not capturing.
        unsafe { super::super::capture::begin(&self.stream)? };
        let issued = self.issue(w, out);
        // SAFETY: the capture begun above, on this thread.
        let graph = unsafe { super::super::capture::end(&self.stream)? };
        issued?;
        Ok(graph)
    }

    fn zero(&self, out: &mut Outputs) -> Result<()> {
        self.stream.memset_zeros(&mut out.y).w()?;
        self.stream.memset_zeros(&mut out.c).w()?;
        Ok(())
    }
}

/// Mapped pinned table slots the head reads, alternating by wave.
struct Tables {
    slots: [PinnedBuf; 2],
    device: [u64; 2],
}

impl Tables {
    fn new() -> Result<Self> {
        let slots = [
            PinnedBuf::alloc_owned_mapped(TABLE_BYTES)?,
            PinnedBuf::alloc_owned_mapped(TABLE_BYTES)?,
        ];
        let mut device = [0u64; 2];
        for (d, slot) in device.iter_mut().zip(&slots) {
            // SAFETY: mapped pinned memory of this context.
            unsafe {
                sys::cuMemHostGetDevicePointer_v2(d, slot.as_slice().as_ptr() as *mut c_void, 0)
                    .result()
                    .w()?;
            }
        }
        Ok(Self { slots, device })
    }
}

/// Wave after wave at changing row counts, scalars and output buffers, one
/// executable — made from the first recording — runs every later recording's
/// grids and arguments, applied from the device, and its outputs are
/// bit-identical to the same wave issued eagerly.
#[test]
fn one_executable_runs_every_recording_from_the_device() -> Result<()> {
    let waves = [
        (4096, 1.0, 0.0),
        (1, 2.0, 1.0),
        (1000, -1.5, 3.0),
        (37, 0.25, -2.0),
        (2049, 4.0, 0.5),
        (3, 1.0, 1.0),
    ]
    .map(|(n, mul, add)| Wave { n, mul, add });
    let _wave = wave_lock();
    let dev = CudaDevice::new(0)?;
    let ctx = dev.cuda_context().clone();
    let module = LinkedModule::new(&ctx, APPLY)?;
    let apply = module.function(c"apply_args")?;
    let rig = Rig::new(&dev)?;
    let mut tables = Tables::new()?;
    let err = rig.stream.alloc_zeros::<i32>(1).w()?;
    let err_p = err.device_ptr(&rig.stream).0;
    let mut graphed = [rig.outputs()?, rig.outputs()?];
    let mut eager = rig.outputs()?;

    let first = rig.record(waves[0], &mut graphed[0])?;
    let folded = Folded::instantiate(first, apply, &rig.stream, err_p)?;
    let mut layouts = Layouts::default();
    for (i, &w) in waves.iter().enumerate().skip(1) {
        let out = &mut graphed[i % 2];
        rig.zero(out)?;
        let graph = rig.record(w, out)?;
        let recorded = read_recorded(graph, &mut layouts)?;
        // SAFETY: a graph this test recorded, destroyed once it was read.
        unsafe { sys::cuGraphDestroy(graph).result() }.w()?;
        assert_eq!(recorded.forms, folded.forms, "wave {i}: the same form");
        let slot = i % 2;
        pack(
            &folded.handles,
            &recorded,
            tables.slots[slot].as_mut_slice(),
        );
        folded.launch(&rig.stream, tables.device[slot], err_p)?;

        rig.zero(&mut eager)?;
        rig.issue(w, &mut eager)?;
        let (gy, gc) = (
            rig.stream.memcpy_dtov(&out.y).w()?,
            rig.stream.memcpy_dtov(&out.c).w()?,
        );
        let (ey, ec) = (
            rig.stream.memcpy_dtov(&eager.y).w()?,
            rig.stream.memcpy_dtov(&eager.c).w()?,
        );
        assert_eq!(
            rig.stream.memcpy_dtov(&err).w()?,
            vec![0],
            "wave {i}: device updates"
        );
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert!(bits(&gy) == bits(&ey), "wave {i} ({w:?}): scale output");
        assert!(bits(&gc) == bits(&ec), "wave {i} ({w:?}): GEMM output");
    }
    rig.stream.synchronize().w()?;
    drop(folded);
    Ok(())
}

/// Host time per wave of the two ways a recording reaches its executable, on
/// the same recordings: `cuGraphExecUpdate` into one ordinary executable, and
/// reading the recording's arguments into the table plus pointing the head at
/// it. Recording and the launch itself are excluded from both.
#[test]
#[ignore = "benchmark: cargo test -p candle-core --features cuda --release graph::tests::tests_device_fold::device_fold_host_cost -- --ignored --nocapture"]
fn device_fold_host_cost() -> Result<()> {
    const WAVES: usize = 400;
    let rows = [1usize, 8, 11, 152, 176, 2, 40];
    let _wave = wave_lock();
    let dev = CudaDevice::new(0)?;
    let ctx = dev.cuda_context().clone();
    let module = LinkedModule::new(&ctx, APPLY)?;
    let apply = module.function(c"apply_args")?;
    let rig = Rig::new(&dev)?;
    let mut tables = Tables::new()?;
    let err = rig.stream.alloc_zeros::<i32>(1).w()?;
    let err_p = err.device_ptr(&rig.stream).0;
    let mut out = [rig.outputs()?, rig.outputs()?];
    let wave = |i: usize| Wave {
        n: rows[i % rows.len()],
        mul: 1.0 + i as f32,
        add: 0.5,
    };

    let folded = Folded::instantiate(rig.record(wave(0), &mut out[0])?, apply, &rig.stream, err_p)?;
    let mut plain: sys::CUgraphExec = std::ptr::null_mut();
    let first = rig.record(wave(0), &mut out[0])?;
    // SAFETY: a recorded graph; default flags; destroyed once instantiated.
    unsafe {
        sys::cuGraphInstantiateWithFlags(&mut plain, first, 0)
            .result()
            .w()?;
        sys::cuGraphDestroy(first).result().w()?;
    }

    let (mut device_us, mut update_us) = (0.0f64, 0.0f64);
    let mut layouts = Layouts::default();
    for i in 1..WAVES {
        let o = &mut out[i % 2];
        let graph = rig.record(wave(i), o)?;
        let t = Instant::now();
        let recorded = read_recorded(graph, &mut layouts)?;
        pack(
            &folded.handles,
            &recorded,
            tables.slots[i % 2].as_mut_slice(),
        );
        device_us += t.elapsed().as_secs_f64() * 1e6;
        folded.launch(&rig.stream, tables.device[i % 2], err_p)?;

        let mut info = sys::CUgraphExecUpdateResultInfo {
            result: sys::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS,
            errorNode: std::ptr::null_mut(),
            errorFromNode: std::ptr::null_mut(),
        };
        let t = Instant::now();
        // SAFETY: an executable and a recording of the same topology.
        unsafe { sys::cuGraphExecUpdate_v2(plain, graph, &mut info).result() }.w()?;
        update_us += t.elapsed().as_secs_f64() * 1e6;
        // SAFETY: the plain executable, then the recording, destroyed once.
        unsafe {
            sys::cuGraphLaunch(plain, rig.stream.cu_stream())
                .result()
                .w()?;
            sys::cuGraphDestroy(graph).result().w()?;
        }
        rig.stream.synchronize().w()?;
    }
    assert_eq!(rig.stream.memcpy_dtov(&err).w()?, vec![0]);
    // SAFETY: the plain executable, destroyed once the stream drained.
    unsafe { sys::cuGraphExecDestroy(plain).result() }.w()?;
    let n = (WAVES - 1) as f64;
    println!(
        "{} kernel nodes a recording, host µs per wave: read + pack for the device {:.2} | \
         cuGraphExecUpdate {:.2}",
        folded.handles.len(),
        device_us / n,
        update_us / n
    );
    drop(folded);
    Ok(())
}
