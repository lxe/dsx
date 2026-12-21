//! The CUDA boundary: one context + stream per device, device buffers, host-registered memory,
//! kernel launches, events and CUDA graphs. Driven from the thread that created it.
#![allow(clippy::missing_safety_doc)]

use anyhow::{Result, bail};
use cudarc::cublas::sys as cb;
use cudarc::driver::sys as cu;
use std::cell::Cell;
use std::ffi::{CStr, CString, c_void};

// Require a margin over timing noise in both directions before opting in.
fn peer_auto_fast(direct_ns: u128, staged_ns: u128) -> bool {
    direct_ns > 0 && direct_ns * 10 <= staged_ns * 9
}

#[test]
fn peer_auto_margin() {
    assert!(peer_auto_fast(90, 100));
    assert!(!peer_auto_fast(91, 100));
    assert!(!peer_auto_fast(0, 0));
}

pub fn check(r: cu::CUresult, what: &str) -> Result<()> {
    if r == cu::CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    let mut msg: *const std::ffi::c_char = std::ptr::null();
    unsafe { cu::cuGetErrorString(r, &mut msg) };
    let text = if msg.is_null() { format!("{r:?}") } else { unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned() };
    bail!("{what}: {text}")
}

const KERNEL_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsx.fatbin"));
/// the same kernels compiled with --fmad=false (separate multiply and add)
const KERNEL_IMAGE_NOFMA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dsx_nofma.fatbin"));

/// GPU ordinals that load the kernels without fused multiply-add (a GPU that throttles FFMA, like a CMP 170HX, runs the
/// decode GEMVs faster without it). Off unless asked for: `DSX_NOFMA=1,2` by hand, `DSX_NOFMA=auto` for what
/// `pick_kernels` measured. Needs the second kernel image, built only with the `nofma` feature.
static NOFMA: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();

fn nofma_for(ordinal: i32) -> bool {
    let want = match std::env::var("DSX_NOFMA") {
        Ok(v) if v.trim() == "auto" => NOFMA.get().is_some_and(|l| l.contains(&ordinal)),
        Ok(v) => v.split(',').any(|s| s.trim().parse::<i32>().ok() == Some(ordinal)),
        Err(_) => false,
    };
    if want && KERNEL_IMAGE_NOFMA.is_empty() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| eprintln!("DSX_NOFMA: this build has no kernels without FMA (cargo feature `nofma`); using the FMA kernels"));
        return false;
    }
    want
}

/// whether this build carries the kernels without FMA (cargo feature `nofma`)
pub fn has_nofma() -> bool {
    !KERNEL_IMAGE_NOFMA.is_empty()
}

/// Per GPU, time an attention-sized Q8 decode GEMV with both kernel images and keep the faster one (without FMA only when
/// it is at least 3 % faster). Only with `DSX_NOFMA=auto`; once per process, before the model's contexts load their kernels.
pub fn pick_kernels(ordinals: &[i32]) -> Result<()> {
    if NOFMA.get().is_some() || std::env::var("DSX_NOFMA").map_or(true, |v| v.trim() != "auto") || KERNEL_IMAGE_NOFMA.is_empty() {
        return Ok(());
    }
    let mut pick = vec![];
    for &o in ordinals {
        let (rows, cols) = (8192usize, 5120usize);
        // both images side by side, measured alternately after a warm-up: an idle GPU starts at a low clock and ramps
        // within ~100 ms (the first try timed both images at the same low clock and could not tell them apart)
        struct Bench {
            g: Gpu,
            k: Kernel,
            w: Buf,
            s: Buf,
            x: Buf,
            y: Buf,
        }
        let mk = |nofma: bool| -> Result<Bench> {
            let g = Gpu::new_with(o, nofma)?;
            let w = g.alloc(rows * cols)?;
            g.memset(w.ptr, rows * cols)?;
            let s = g.upload(&vec![0x1c00u16; rows * cols / 32])?;
            let x = g.alloc_zeroed(cols * 4)?;
            let y = g.alloc_zeroed(rows * 4)?;
            let k = g.kernel("gemv_q8r")?;
            Ok(Bench { g, k, w, s, x, y })
        };
        let run = |b: &Bench, m: usize| -> Result<f64> {
            b.g.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..m {
                b.g.launch(b.k, ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(b.w.ptr), Arg::P(b.x.ptr), Arg::P(b.y.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(1), Arg::I(cols as i32), Arg::I(rows as i32), Arg::P(b.s.ptr)])?;
            }
            b.g.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1e6 / m as f64)
        };
        let bs = [mk(false)?, mk(true)?];
        let warm = std::time::Instant::now();
        while warm.elapsed().as_millis() < 300 {
            run(&bs[0], 20)?;
            run(&bs[1], 20)?;
        }
        let mut us = [f64::MAX; 2];
        for _ in 0..6 {
            for i in 0..2 {
                us[i] = us[i].min(run(&bs[i], 40)?);
            }
        }
        let faster = us[1] < 0.97 * us[0];
        eprintln!("GPU{o}: decode GEMV {:.1} us with FMA, {:.1} us without: kernels {}", us[0], us[1], if faster { "without FMA" } else { "as built" });
        if faster {
            pick.push(o);
        }
    }
    let _ = NOFMA.set(pick);
    Ok(())
}

/// Device memory, freed on drop.
pub struct Buf {
    pub ptr: u64,
    pub bytes: usize,
    ctx: cu::CUcontext,
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                cu::cuCtxSetCurrent(self.ctx);
                cu::cuMemFree_v2(self.ptr);
            }
        }
    }
}

/// The device's UUID as nvidia-smi prints it (`GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`): it names a GPU across
/// CUDA_VISIBLE_DEVICES orders and runs (tiering keeps measurements per GPU by it).
pub fn uuid(ordinal: i32) -> String {
    unsafe {
        let mut dev = 0;
        let mut u: cu::CUuuid = std::mem::zeroed();
        if cu::cuInit(0) != cu::CUresult::CUDA_SUCCESS
            || cu::cuDeviceGet(&mut dev, ordinal) != cu::CUresult::CUDA_SUCCESS
            || cu::cuDeviceGetUuid_v2(&mut u, dev) != cu::CUresult::CUDA_SUCCESS
        {
            return format!("GPU-ordinal-{ordinal}");
        }
        let b: Vec<u8> = u.bytes.iter().map(|&c| c as u8).collect();
        let h = |r: std::ops::Range<usize>| b[r].iter().map(|x| format!("{x:02x}")).collect::<String>();
        format!("GPU-{}-{}-{}-{}-{}", h(0..4), h(4..6), h(6..8), h(8..10), h(10..16))
    }
}

#[derive(Clone, Copy)]
pub struct Kernel(cu::CUfunction);
unsafe impl Send for Kernel {}

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    P(u64),
    I(i32),
    F(f32),
}

pub struct Gpu {
    pub ordinal: i32,
    pub name: String,
    pub sms: usize,
    pub arch: u32,
    pub(crate) nofma: bool,
    ctx: cu::CUcontext,
    pub stream: cu::CUstream,
    /// second stream for copies that overlap the main stream (prefill expert streaming)
    pub side: cu::CUstream,
    /// third stream for small decode work that runs beside the main stream (the hc mixes), joined by events
    pub par: cu::CUstream,
    module: cu::CUmodule,
    blas: Cell<cb::cublasHandle_t>,
}

#[derive(Clone, Copy)]
pub struct Event(cu::CUevent);

unsafe impl Send for Gpu {}

impl Gpu {
    pub fn new(ordinal: i32) -> Result<Gpu> {
        Self::new_with(ordinal, nofma_for(ordinal))
    }

    /// `nofma`: load the kernels compiled without fused multiply-add
    pub fn new_with(ordinal: i32, nofma: bool) -> Result<Gpu> {
        let kimage: &[u8] = if nofma { KERNEL_IMAGE_NOFMA } else { KERNEL_IMAGE };
        if kimage.is_empty() {
            bail!("built without the `cuda` feature: no kernels");
        }
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            let mut dev = 0;
            check(cu::cuDeviceGet(&mut dev, ordinal), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            check(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check(cu::cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            let mut name = [0 as std::ffi::c_char; 256];
            check(cu::cuDeviceGetName(name.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let attr = |a| -> Result<i32> {
                let mut v = 0;
                check(cu::cuDeviceGetAttribute(&mut v, a, dev), "cuDeviceGetAttribute")?;
                Ok(v)
            };
            use cu::CUdevice_attribute::*;
            let major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
            let minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
            let sms = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
            let mut stream = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut stream, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let mut side = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut side, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let mut par = std::ptr::null_mut();
            check(cu::cuStreamCreate(&mut par, cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32), "cuStreamCreate")?;
            let image = {
                let mut v = vec![0u64; kimage.len().div_ceil(8)];
                std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, kimage.len()).copy_from_slice(kimage);
                v
            };
            let mut module = std::ptr::null_mut();
            check(cu::cuModuleLoadData(&mut module, image.as_ptr() as *const c_void), "cuModuleLoadData")?;
            Ok(Gpu { ordinal, name, sms, nofma, arch: (major * 10 + minor) as u32, ctx, stream, side, par, module, blas: Cell::new(std::ptr::null_mut()) })
        }
    }

    /// visible CUDA devices
    pub fn count() -> Result<i32> {
        let mut n = 0;
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            check(cu::cuDeviceGetCount(&mut n), "cuDeviceGetCount")?;
        }
        Ok(n)
    }

    /// the device is pre-SM80 (SM 7.x: Volta has no cp.async; SM75 is intentionally covered by the same pre-SM80
    /// guards — a multi-arch fatbin JIT'd onto SM75 must also pick the plain gemv): guarded-off kernels take their
    /// plain fallback, chosen at run time. arch is major*10+minor (70, 86, 120 — not the __CUDA_ARCH__ scale of
    /// 700/800); pre-SM80 = arch < 80.
    pub fn is_pre_sm80(&self) -> bool {
        self.arch < 80
    }

    /// host -> device bandwidth from pinned memory in GB/s (best of 3 copies of `stage`), which tells the link
    /// width apart (x16 vs x4)
    pub fn h2d_gbs(&self, stage: &HostBuf) -> Result<f64> {
        let d = self.alloc(stage.bytes)?;
        let mut best = 0f64;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            self.htod(d.ptr, stage.as_slice::<u8>())?;
            self.sync()?;
            best = best.max(stage.bytes as f64 / t.elapsed().as_secs_f64() / 1e9);
        }
        Ok(best)
    }

    pub fn bind(&self) {
        unsafe { cu::cuCtxSetCurrent(self.ctx) };
    }

    fn blas(&self) -> Result<cb::cublasHandle_t> {
        if self.blas.get().is_null() {
            self.bind();
            let mut h = std::ptr::null_mut();
            unsafe {
                let st = cb::cublasCreate_v2(&mut h);
                if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    bail!("cublasCreate: {st:?}");
                }
                cb::cublasSetStream_v2(h, self.stream.cast());
            }
            self.blas.set(h);
        }
        Ok(self.blas.get())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f16) . w[out][inp]^T (f16), f32 accumulation (tensor cores)
    pub fn gemm_f16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = W (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx: {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (bf16) . w[out][inp]^T (bf16), f32 accumulation
    pub fn gemm_bf16(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = W (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmEx: {st:?}");
        }
        Ok(())
    }

    /// Batched bf16 GEMM, f32 out, `batch` problems at fixed strides (elements):
    /// y[rows][ldy] = x[rows][ldx] . op(w), with op(w) = w[out][ldw]^T (`w_t`) or w[inp][ldw] (not `w_t`)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_sb(&self, w_t: bool, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldx: usize, ldw: usize, ldy: usize,
                        sx: usize, sw: usize, sy: usize, batch: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        // column-major view: y^T (out x rows) = op(W) (out x inp) . x^T (inp x rows)
        let st = unsafe {
            cb::cublasGemmStridedBatchedEx(
                h,
                if w_t { cb::cublasOperation_t::CUBLAS_OP_T } else { cb::cublasOperation_t::CUBLAS_OP_N },
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                ldw as i32,
                sw as i64,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                ldx as i32,
                sx as i64,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                sy as i64,
                batch as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasGemmStridedBatchedEx: {st:?}");
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f32) . w[out][inp]^T (f32), exact f32 (no TF32)
    pub fn gemm_f32(&self, x: u64, w: u64, y: u64, rows: usize, inp: usize, out: usize, ldy: usize) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1f32, 0f32);
        let st = unsafe {
            cb::cublasSgemm_v2(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                &alpha,
                w as *const f32,
                inp as i32,
                x as *const f32,
                inp as i32,
                &beta,
                y as *mut f32,
                ldy as i32,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasSgemm: {st:?}");
        }
        Ok(())
    }

    /// Both transfers run on the main GPU stream, in order with its scratch-buffer users.
    pub(crate) fn peer_copy(&self, peer: &Gpu, to_peer: bool, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        let (to, from) = if to_peer { (peer, self) } else { (self, peer) };
        unsafe { check(cu::cuMemcpyPeerAsync(dst, to.ctx, src, from.ctx, bytes, self.stream), "cuMemcpyPeerAsync") }
    }

    /// Probe the exact stream and directions used by prefill. Undo only access we enabled.
    pub(crate) fn probe_peer(&self, peer: &Gpu, auto: bool) -> Result<()> {
        let mut enabled = Vec::new();
        let result = (|| -> Result<()> {
            for (a, b) in [(self, peer), (peer, self)] {
                let mut can = 0;
                unsafe {
                    check(cu::cuDeviceCanAccessPeer(&mut can, a.ordinal, b.ordinal), "cuDeviceCanAccessPeer")?;
                    anyhow::ensure!(can != 0, "GPU{} cannot access GPU{}", a.ordinal, b.ordinal);
                    a.bind();
                    match cu::cuCtxEnablePeerAccess(b.ctx, 0) {
                        cu::CUresult::CUDA_SUCCESS => enabled.push((a, b)),
                        cu::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => (),
                        e => check(e, "cuCtxEnablePeerAccess")?,
                    }
                }
            }
            const N: usize = 256 * 1024;
            let local = self.alloc(N * 4)?;
            let remote = peer.alloc(N * 4)?;
            let stage = if auto { Some(HostBuf::new(N * 4)?) } else { None };
            for (to_peer, a, b, src, dst) in [(true, self, peer, local.ptr, remote.ptr),
                                             (false, peer, self, remote.ptr, local.ptr)] {
                let expected: Vec<u32> = (0..N as u32).map(|i| i.wrapping_mul(2654435761) ^ a.ordinal as u32).collect();
                let mut got = vec![0u32; N];
                a.htod_sync(src, &expected)?;
                b.htod_sync(dst, &got)?;
                self.peer_copy(peer, to_peer, dst, src, N * 4)?;
                self.sync()?;
                b.dtoh(&mut got, dst)?;
                b.sync()?;
                anyhow::ensure!(got == expected, "GPU{} -> GPU{} data mismatch", a.ordinal, b.ordinal);
                if let Some(host) = &stage {
                    // Compare the same payload and endpoints, including both legs of host staging.
                    let (mut direct, mut staged) = ([0u128; 5], [0u128; 5]);
                    for i in 0..direct.len() {
                        let start = std::time::Instant::now();
                        a.dtoh_ptr(host.host_ptr(), src, N * 4)?;
                        a.sync()?;
                        b.htod_ptr(dst, host.host_ptr(), N * 4)?;
                        b.sync()?;
                        staged[i] = start.elapsed().as_nanos();
                        let start = std::time::Instant::now();
                        self.peer_copy(peer, to_peer, dst, src, N * 4)?;
                        self.sync()?;
                        direct[i] = start.elapsed().as_nanos();
                    }
                    direct.sort_unstable();
                    staged.sort_unstable();
                    eprintln!("P2P GPU{} -> GPU{} 1 MiB median: direct={} ns host={} ns",
                              a.ordinal, b.ordinal, direct[2], staged[2]);
                    anyhow::ensure!(peer_auto_fast(direct[2], staged[2]), "less than 10% faster than host staging");
                }
            }
            Ok(())
        })();
        if result.is_err() {
            for (a,b) in enabled {
                a.bind();
                unsafe { cu::cuCtxDisablePeerAccess(b.ctx); }
            }
        }
        self.bind();
        result
    }

    /// Scatter packed rows into a contiguous column range on this GPU's stream.
    pub(crate) fn copy_rows(&self, dst: u64, pitch: usize, src: u64, width: usize, rows: usize) -> Result<()> {
        self.bind();
        let device = cu::CUmemorytype::CU_MEMORYTYPE_DEVICE;
        let copy = cu::CUDA_MEMCPY2D {
            srcXInBytes: 0, srcY: 0, srcMemoryType: device, srcHost: std::ptr::null(),
            srcDevice: src, srcArray: std::ptr::null_mut(), srcPitch: width,
            dstXInBytes: 0, dstY: 0, dstMemoryType: device, dstHost: std::ptr::null_mut(),
            dstDevice: dst, dstArray: std::ptr::null_mut(), dstPitch: pitch,
            WidthInBytes: width, Height: rows,
        };
        unsafe { check(cu::cuMemcpy2DAsync_v2(&copy, self.stream), "cuMemcpy2DAsync") }
    }

    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream), "cuMemcpyDtoDAsync") }
    }

    /// Record a device -> host copy on the stream (host destination may be CUDA-registered or pageable).
    pub fn dtoh_ptr(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, self.stream), "cuMemcpyDtoHAsync")?;
            Ok(())
        }
    }

    /// Record a host -> device copy on the stream (host source should be page-locked for real asynchrony).
    pub fn htod_ptr(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, self.stream), "cuMemcpyHtoDAsync")?;
            Ok(())
        }
    }

    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        let c = CString::new(name)?;
        let mut f = std::ptr::null_mut();
        unsafe { check(cu::cuModuleGetFunction(&mut f, self.module, c.as_ptr()), name)? };
        Ok(Kernel(f))
    }

    pub fn set_smem(&self, k: Kernel, bytes: usize) -> Result<()> {
        unsafe {
            check(
                cu::cuFuncSetAttribute(
                    k.0,
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                ),
                "cuFuncSetAttribute",
            )
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        self.bind();
        let mut p = 0;
        unsafe { check(cu::cuMemAlloc_v2(&mut p, bytes.max(1)), "cuMemAlloc")? };
        Ok(Buf { ptr: p, bytes, ctx: self.ctx })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<Buf> {
        let b = self.alloc(bytes)?;
        self.memset(b.ptr, bytes)?;
        Ok(b)
    }

    pub fn memset(&self, ptr: u64, bytes: usize) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuMemsetD8Async(ptr, 0, bytes, self.stream), "cuMemsetD8Async") }
    }

    /// New buffer holding `data`, in stream order (a NULL-stream cuMemcpyHtoD from pageable memory can return before
    /// its DMA lands, and our non-blocking stream does not wait for it: kernels read stale tails).
    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<Buf> {
        let b = self.alloc(std::mem::size_of_val(data))?;
        self.htod_sync(b.ptr, data)?;
        Ok(b)
    }

    /// synchronous copy host -> device (any host memory)
    /// Copy in stream order (after everything already queued) and wait: `src` may be reused on return.
    /// (A plain cuMemcpyHtoD runs on the NULL stream, which does not order against our non-blocking stream.)
    pub fn htod_sync<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.stream), "cuMemcpyHtoDAsync")?;
            check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize")
        }
    }

    /// async copy on the stream; `src` must be page-locked (registered) for real asynchrony
    pub fn htod<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.stream),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    pub fn dtoh<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst), self.stream),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    pub fn download<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        self.sync()?;
        unsafe { check(cu::cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, src, n * std::mem::size_of::<T>()), "cuMemcpyDtoH")? };
        Ok(v)
    }

    pub fn sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize") }
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.bind();
        let (mut free, mut total) = (0, 0);
        unsafe { check(cu::cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo")? };
        Ok((free, total))
    }

    pub fn event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32), "cuEventCreate")? };
        Ok(Event(e))
    }

    /// an event with timing enabled (for `elapsed_ms`)
    pub fn timed_event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, 0), "cuEventCreate")? };
        Ok(Event(e))
    }

    /// milliseconds between two completed timed events
    pub fn elapsed_ms(&self, a: Event, b: Event) -> Result<f32> {
        let mut ms = 0f32;
        unsafe { check(cu::cuEventElapsedTime_v2(&mut ms, a.0, b.0), "cuEventElapsedTime")? };
        Ok(ms)
    }

    /// record `e` on the main (side = false) or side stream
    pub fn record(&self, e: Event, side: bool) -> Result<()> {
        // the stream is this context's: another context current (a DSpark draft on an aux GPU) fails the record
        self.bind();
        unsafe { check(cu::cuEventRecord(e.0, if side { self.side } else { self.stream }), "cuEventRecord") }
    }

    /// make the main (side = false) or side stream wait for `e`
    pub fn wait(&self, e: Event, side: bool) -> Result<()> {
        unsafe { check(cu::cuStreamWaitEvent(if side { self.side } else { self.stream }, e.0, 0), "cuStreamWaitEvent") }
    }

    /// async host->device copy on the side stream (`src` should be page-locked to overlap)
    pub fn htod_side<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src), self.side),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    /// Stream waits until the u32 at `addr` (device-visible, e.g. mapped host memory) is >= `value`.
    pub fn wait_value(&self, addr: u64, value: u32) -> Result<()> {
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(self.stream, addr, value, cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32),
                "cuStreamWaitValue32",
            )
        }
    }

    /// Stream writes `value` to the u32 at `addr` once prior work on the stream is done.
    pub fn write_value(&self, addr: u64, value: u32) -> Result<()> {
        unsafe { check(cu::cuStreamWriteValue32_v2(self.stream, addr, value, 0), "cuStreamWriteValue32") }
    }

    pub fn launch(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.stream, k, grid, block, smem, args)
    }

    /// launch on the par stream (see `par`)
    pub fn launch_par(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.par, k, grid, block, smem, args)
    }

    /// fork: the par stream waits for everything enqueued on the main stream so far (`e` is recorded there)
    pub fn par_after_main(&self, e: Event) -> Result<()> {
        unsafe {
            check(cu::cuEventRecord(e.0, self.stream), "cuEventRecord")?;
            check(cu::cuStreamWaitEvent(self.par, e.0, 0), "cuStreamWaitEvent")
        }
    }

    /// join: record `e` on the par stream (the main stream waits for it with `wait(e, false)`)
    pub fn record_par(&self, e: Event) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuEventRecord(e.0, self.par), "cuEventRecord") }
    }

    /// launch on the side stream (background work that must not wait behind the main stream)
    pub fn launch_side(&self, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        self.launch_on(self.side, k, grid, block, smem, args)
    }

    /// true once all work recorded before `e` has finished (non-blocking)
    pub fn done(&self, e: Event) -> Result<bool> {
        self.bind();
        match unsafe { cu::cuEventQuery(e.0) } {
            cu::CUresult::CUDA_SUCCESS => Ok(true),
            cu::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            r => check(r, "cuEventQuery").map(|_| false),
        }
    }

    /// host waits for the work recorded before `e` (and nothing queued after it)
    pub fn event_sync(&self, e: Event) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuEventSynchronize(e.0), "cuEventSynchronize") }
    }

    pub fn side_sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.side), "cuStreamSynchronize") }
    }

    fn launch_on(&self, stream: cu::CUstream, k: Kernel, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        let mut vals = [0u64; 32];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); 32];
        for (i, a) in args.iter().enumerate() {
            vals[i] = match *a {
                Arg::P(p) => p,
                Arg::I(v) => v as u32 as u64,
                Arg::F(v) => v.to_bits() as u64,
            };
        }
        for i in 0..args.len() {
            ptrs[i] = (&mut vals[i] as *mut u64).cast();
        }
        self.bind();
        unsafe {
            check(
                cu::cuLaunchKernel(k.0, grid.0, grid.1, grid.2, block, 1, 1, smem, stream, ptrs.as_mut_ptr(), std::ptr::null_mut()),
                "cuLaunchKernel",
            )
        }
    }
}

/// Host memory registered with CUDA (page-locked, DMA-able). Allocated 2 MB-aligned with transparent huge pages:
/// on .102 the IOMMU halves DMA bandwidth from 4 KB-page memory (13 vs 24.7 GB/s measured).
pub struct HostBuf {
    ptr: *mut u8,
    pub bytes: usize,
    /// registered ranges (offset, len): one, or 2 GiB pieces for hugepage buffers over 4 GiB
    regs: Vec<(usize, usize)>,
}

unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    /// buffers over 4 GiB are registered in pieces of this size (from the start); a copy must not cross a piece
    /// boundary (cuMemcpyHtoDAsync: invalid argument), so callers lay their contents out within pieces
    pub const PIECE: usize = 2 << 30;

    pub fn new(bytes: usize) -> Result<HostBuf> {
        let align = 2 << 20;
        let size = bytes.div_ceil(align) * align;
        unsafe {
            let layout = std::alloc::Layout::from_size_align(size, align)?;
            let ptr = std::alloc::alloc(layout);
            if ptr.is_null() {
                bail!("host alloc of {size} bytes failed");
            }
            // hugepages, then zero on all cores: zeroing first (alloc_zeroed: posix_memalign + a one-thread memset,
            // 26 s for the 107.6 GB arena) faulted every page in as 4 KiB before the madvise, and 4 KiB pinned pages
            // copy to an RTX 3090 at 13.5 GB/s against 24.6 from hugepages (bench/pcie.cu)
            libc_madvise(ptr, size);
            fault_in_paced(ptr, size, align);
            // PORTABLE | DEVICEMAP: usable from every context, and addressable by kernels (zero-copy)
            // one cuMemHostRegister of ~100 GB of hugepages raised memory pressure past systemd-oomd's limit within
            // half a minute (a 4 KiB-page buffer of the same size registers in ~8 s without it), so big buffers are
            // registered in 2 GiB pieces, waiting between pieces while pressure is high; the pieces are contiguous and
            // only host pointers into them are used (dev_ptr is for small buffers)
            let piece = if size > 4 << 30 { HostBuf::PIECE } else { size };
            let mut regs = vec![];
            let mut off = 0;
            let mut waited = 0f64;
            while off < size {
                let n = piece.min(size - off);
                check(cu::cuMemHostRegister_v2(ptr.add(off) as *mut c_void, n, 1 | 2), "cuMemHostRegister")?;
                regs.push((off, n));
                off += n;
                while off < size && waited < 120.0 && mem_pressure() > 20.0 {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    waited += 0.5;
                }
            }
            if regs.len() > 1 && std::env::var_os("DSX_TIME_PIN").is_some() {
                eprintln!("host buffer: registered in {} pieces, {waited:.1} s waiting on memory pressure", regs.len());
            }
            Ok(HostBuf { ptr, bytes: size, regs })
        }
    }
    pub fn host_ptr(&self) -> *mut u8 {
        self.ptr
    }
    /// The device address of this memory in `gpu`'s context (zero-copy access from kernels).
    pub fn dev_ptr(&self, gpu: &Gpu) -> Result<u64> {
        gpu.bind();
        let mut d = 0;
        unsafe { check(cu::cuMemHostGetDevicePointer_v2(&mut d, self.ptr as *mut c_void, 0), "cuMemHostGetDevicePointer")? };
        Ok(d)
    }
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.bytes / std::mem::size_of::<T>()) }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.bytes / std::mem::size_of::<T>()) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        unsafe {
            for &(off, _) in &self.regs {
                cu::cuMemHostUnregister(self.ptr.add(off) as *mut c_void);
            }
            std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.bytes, 2 << 20).unwrap());
        }
    }
}

unsafe extern "C" {
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

/// /proc/pressure/memory's "some avg10" (percent of the last 10 s with a task stalled on memory)
fn mem_pressure() -> f64 {
    std::fs::read_to_string("/proc/pressure/memory")
        .ok()
        .and_then(|s| s.lines().next().and_then(|l| l.split_whitespace().find_map(|w| w.strip_prefix("avg10=")).and_then(|v| v.parse().ok())))
        .unwrap_or(0.0)
}

/// Zero (fault in) `size` bytes at `ptr` on all cores, 1 GiB at a time. Hugepage faults may compact memory, and 16
/// threads stalling in compaction drove memory pressure past systemd-oomd's limit (50% for 20 s) and got the process
/// killed; so between chunks this waits while /proc/pressure/memory's "some avg10" is above 20%, and after 60 s of
/// waiting in total it gives up on hugepages (MADV_NOHUGEPAGE) for the rest.
unsafe fn fault_in_paced(ptr: *mut u8, size: usize, align: usize) {
    use rayon::prelude::*;
    let pressure = mem_pressure;
    let (base, chunk) = (ptr as usize, 1usize << 30);
    let (mut waited, mut huge) = (0f64, true);
    let mut off = 0;
    while off < size {
        let n = chunk.min(size - off);
        (0..n / align).into_par_iter().for_each(|i| unsafe { std::ptr::write_bytes((base + off + i * align) as *mut u8, 0, align) });
        off += n;
        while huge && off < size && pressure() > 20.0 {
            if waited >= 60.0 {
                const MADV_NOHUGEPAGE: i32 = 15;
                unsafe { madvise((base + off) as *mut c_void, size - off, MADV_NOHUGEPAGE) };
                eprintln!("host buffer: memory pressure stayed high, 4 KiB pages for the last {:.1} GB", (size - off) as f64 / 1e9);
                huge = false;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
            waited += 0.5;
        }
    }
    if size > 1 << 30 && waited > 0.0 {
        eprintln!("host buffer: {:.1} GB faulted in, {waited:.1} s waiting on memory pressure", size as f64 / 1e9);
    }
}

unsafe fn libc_madvise(p: *mut u8, len: usize) {
    const MADV_HUGEPAGE: i32 = 14;
    unsafe { madvise(p as *mut c_void, len, MADV_HUGEPAGE) };
}
